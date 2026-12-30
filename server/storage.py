"""Durable per-lecture storage for WAV audio, transcript text, and sync state."""
from __future__ import annotations

import json
import os
import re
import struct
import tempfile
import threading
from pathlib import Path

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
WAV_HEADER_SIZE = 44
MAX_WAV_SAMPLES = (0xFFFFFFFF - (WAV_HEADER_SIZE - 8)) // BYTES_PER_SAMPLE
_SAFE_LECTURE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_lecture_id(lecture_id: str) -> str:
    """Validate lecture_id to prevent path traversal or invalid filenames."""
    if not isinstance(lecture_id, str) or not lecture_id:
        raise ValueError("lecture_id must be a non-empty string")
    if "/" in lecture_id or "\\" in lecture_id or ".." in lecture_id or "\x00" in lecture_id:
        raise ValueError(f"Invalid lecture_id (path traversal rejected): {lecture_id!r}")
    if not _SAFE_LECTURE_ID_RE.fullmatch(lecture_id):
        raise ValueError(f"Invalid lecture_id format: {lecture_id!r}")
    return lecture_id


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    atomic_write_text(path, text)


def _wav_header(data_bytes: int, sample_rate: int = SAMPLE_RATE) -> bytes:
    byte_rate = sample_rate * BYTES_PER_SAMPLE
    block_align = BYTES_PER_SAMPLE
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        byte_rate,
        block_align,
        16,  # bits per sample
        b"data",
        data_bytes,
    )


def _repair_and_measure_wav(wav_path: Path, sample_rate: int = SAMPLE_RATE) -> int:
    """Ensure WAV header exists and reflects actual PCM byte length; return sample count."""
    if not wav_path.exists():
        wav_path.write_bytes(_wav_header(0, sample_rate))
        return 0
    size = wav_path.stat().st_size
    if size < WAV_HEADER_SIZE:
        wav_path.write_bytes(_wav_header(0, sample_rate))
        return 0
    data_bytes = size - WAV_HEADER_SIZE
    # Truncate dangling odd byte if a crash hit mid-sample.
    if data_bytes % BYTES_PER_SAMPLE != 0:
        data_bytes -= 1
        with wav_path.open("r+b") as fh:
            fh.truncate(WAV_HEADER_SIZE + data_bytes)
    # Reopening a saved lecture is normally a read. Avoid changing its
    # modification time, which is also the date fallback for old recordings.
    with wav_path.open("rb") as fh:
        header = fh.read(WAV_HEADER_SIZE)
    if header[4:8] == struct.pack("<I", 36 + data_bytes) and header[40:44] == struct.pack("<I", data_bytes):
        return data_bytes // BYTES_PER_SAMPLE
    with wav_path.open("r+b") as fh:
        fh.seek(4)
        fh.write(struct.pack("<I", 36 + data_bytes))
        fh.seek(40)
        fh.write(struct.pack("<I", data_bytes))
    return data_bytes // BYTES_PER_SAMPLE


class LectureStorage:
    """Manages `<lecture_id>.wav`, `<lecture_id>.txt`, `<lecture_id>.state.json`."""

    def __init__(self, recordings_dir: Path, lecture_id: str, sample_rate: int = SAMPLE_RATE):
        self.lecture_id = validate_lecture_id(lecture_id)
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.wav_path = self.recordings_dir / f"{self.lecture_id}.wav"
        self.txt_path = self.recordings_dir / f"{self.lecture_id}.txt"
        self.state_path = self.recordings_dir / f"{self.lecture_id}.state.json"

        # Ensure resolved paths stay inside recordings_dir.
        base = self.recordings_dir.resolve()
        for candidate in (self.wav_path, self.txt_path, self.state_path):
            if base not in candidate.resolve().parents:
                raise ValueError(f"Path escaped recordings directory: {candidate}")

        self.acked_audio_samples: int = _repair_and_measure_wav(self.wav_path, self.sample_rate)
        self._last_header_samples: int = self.acked_audio_samples
        self._state_lock = threading.Lock()
        self._wav_fh = None
        self._closed = False

    def _ensure_open(self):
        if self._wav_fh is None or self._wav_fh.closed:
            self._wav_fh = self.wav_path.open("r+b")
            self._wav_fh.seek(WAV_HEADER_SIZE + self.acked_audio_samples * BYTES_PER_SAMPLE)
            self._closed = False

    def append_pcm(
        self, start_sample: int, pcm: bytes, *, allow_gap: bool = False
    ) -> tuple[str, int, bytes]:
        """Idempotently append PCM16 mono LE audio starting at `start_sample`.

        Returns `(status, acked_audio_samples, new_contiguous_pcm)` where status is:
        - `"appended"`: contiguous tail appended
        - `"duplicate"`: fully covered by already-acked samples (`end <= acked`)
        - `"trimmed"`: partial overlap trimmed, contiguous tail appended
        - `"out_of_order"`: `start_sample > acked` (rejected unless `allow_gap=True`)
        """
        if start_sample < 0:
            raise ValueError("start_sample must be non-negative")
        if len(pcm) % BYTES_PER_SAMPLE != 0:
            raise ValueError("PCM16 payload must have even byte length")

        num_samples = len(pcm) // BYTES_PER_SAMPLE
        end_sample = start_sample + num_samples
        if num_samples == 0:
            return "duplicate", self.acked_audio_samples, b""

        if end_sample <= self.acked_audio_samples:
            return "duplicate", self.acked_audio_samples, b""

        if start_sample > self.acked_audio_samples and not allow_gap:
            return "out_of_order", self.acked_audio_samples, b""
        if end_sample > MAX_WAV_SAMPLES:
            raise ValueError("PCM audio exceeds the RIFF/WAV size limit")
        if start_sample > self.acked_audio_samples:
            # A declared gap reads back as silence without allocating an
            # in-memory buffer proportional to the interruption length.
            self._ensure_open()
            self._wav_fh.seek(WAV_HEADER_SIZE + start_sample * BYTES_PER_SAMPLE)
            self._wav_fh.write(pcm)
            self.acked_audio_samples = end_sample
            self.flush_wav_header()
            return "appended", self.acked_audio_samples, pcm

        status = "appended"
        new_pcm = pcm
        if start_sample < self.acked_audio_samples:
            skip_bytes = (self.acked_audio_samples - start_sample) * BYTES_PER_SAMPLE
            new_pcm = pcm[skip_bytes:]
            status = "trimmed"

        self._ensure_open()
        self._wav_fh.write(new_pcm)
        self.acked_audio_samples += len(new_pcm) // BYTES_PER_SAMPLE
        self._wav_fh.flush()
        if self.acked_audio_samples - self._last_header_samples >= self.sample_rate:
            self._update_wav_header_inplace()
        return status, self.acked_audio_samples, new_pcm

    def _update_wav_header_inplace(self):
        if self._wav_fh is None or self._wav_fh.closed:
            return
        pos = self._wav_fh.tell()
        data_bytes = self.acked_audio_samples * BYTES_PER_SAMPLE
        self._wav_fh.seek(4)
        self._wav_fh.write(struct.pack("<I", 36 + data_bytes))
        self._wav_fh.seek(40)
        self._wav_fh.write(struct.pack("<I", data_bytes))
        self._wav_fh.seek(pos)
        self._last_header_samples = self.acked_audio_samples

    def flush_wav_header(self) -> None:
        """Flush buffered audio bytes and update RIFF/data sizes on disk."""
        if self._wav_fh is None or self._wav_fh.closed:
            self.acked_audio_samples = _repair_and_measure_wav(self.wav_path, self.sample_rate)
            self._last_header_samples = self.acked_audio_samples
            return
        self._update_wav_header_inplace()
        self._wav_fh.flush()
        try:
            os.fsync(self._wav_fh.fileno())
        except OSError:
            pass

    def read_pcm(self, sample_start: int, sample_end: int) -> bytes:
        """Read PCM16 bytes for `[sample_start, sample_end)` from disk."""
        s = max(0, int(sample_start))
        e = min(self.acked_audio_samples, int(sample_end))
        if e <= s:
            return b""
        # Ensure any buffered write is flushed before reading via a separate handle.
        if self._wav_fh is not None and not self._wav_fh.closed:
            self._wav_fh.flush()
        with self.wav_path.open("rb") as fh:
            fh.seek(WAV_HEADER_SIZE + s * BYTES_PER_SAMPLE)
            return fh.read((e - s) * BYTES_PER_SAMPLE)

    def save_state(self, state: dict, transcript: str | None = None) -> None:
        """Atomically persist `<lecture_id>.state.json` and optionally `<lecture_id>.txt`."""
        with self._state_lock:
            atomic_write_json(self.state_path, state)
            if transcript is not None:
                atomic_write_text(self.txt_path, transcript)

    def load_state(self) -> dict | None:
        if not self.state_path.is_file():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def close(self) -> None:
        if self._wav_fh is not None and not self._wav_fh.closed:
            try:
                self.flush_wav_header()
            finally:
                self._wav_fh.close()
                self._wav_fh = None
        self._closed = True

    @classmethod
    def load_if_exists(
        cls, recordings_dir: Path, lecture_id: str, sample_rate: int = SAMPLE_RATE
    ) -> tuple[LectureStorage, dict] | None:
        safe_id = validate_lecture_id(lecture_id)
        base = Path(recordings_dir)
        state_path = base / f"{safe_id}.state.json"
        wav_path = base / f"{safe_id}.wav"
        if not state_path.is_file() and not wav_path.is_file():
            return None
        storage = cls(base, safe_id, sample_rate=sample_rate)
        state = storage.load_state() or {}
        return storage, state
