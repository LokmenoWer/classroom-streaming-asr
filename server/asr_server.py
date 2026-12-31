import asyncio
import ctypes
import inspect
import json
import logging
import os
import platform
import secrets
import socket
import struct
import sys
import threading
import time
import wave
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import websockets
from websockets.asyncio.server import serve

if __package__:
    from .audio import AudioBuffer, DRAFT_WINDOWS, SAMPLE_RATE, SEGMENT_DEFAULTS, SegmentCutInfo, pcm_float, pcm_has_speech
    from .corrector_engine import CorrectorEngine
    from .document import LectureDocument
    from .history import HistoryStore, error_json
    from .mlx_corrector import MLX_MODEL, MLXQwenCorrector
    from .native_corrector import AntirezCorrector, NativeQwenCorrector, SpeechCppCorrector
    from .qwen_common import select_qwen_backend
    from .storage import LectureStorage, validate_lecture_id
    from .transcript_format import format_transcript, segment_delta
else:
    from audio import AudioBuffer, DRAFT_WINDOWS, SAMPLE_RATE, SEGMENT_DEFAULTS, SegmentCutInfo, pcm_float, pcm_has_speech
    from corrector_engine import CorrectorEngine
    from document import LectureDocument
    from history import HistoryStore, error_json
    from mlx_corrector import MLX_MODEL, MLXQwenCorrector
    from native_corrector import AntirezCorrector, NativeQwenCorrector, SpeechCppCorrector
    from qwen_common import select_qwen_backend
    from storage import LectureStorage, validate_lecture_id
    from transcript_format import format_transcript, segment_delta

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
if RECORDINGS.is_dir() and not os.access(RECORDINGS, os.W_OK):
    RECORDINGS = ROOT / "recordings-local"
CONFIG_PATH = ROOT.parent / "config.json"
DEFAULT_THREADS = 1 if select_qwen_backend({}) == "mlx" else 4
ASR2_MAGIC = b"ASR2"
ASR2_HEADER_SIZE = 12
DRAFT_BACKLOG_BYTES = 3 * SAMPLE_RATE * 2
os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / "models"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("classroom-asr")

_QOS_LOCAL = threading.local()
_SET_QOS = None
if sys.platform == "darwin":
    try:
        _libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _SET_QOS = _libc.pthread_set_qos_class_self_np
        _SET_QOS.argtypes = [ctypes.c_uint, ctypes.c_int]
        _SET_QOS.restype = ctypes.c_int
    except (OSError, AttributeError):
        _SET_QOS = None


def _promote_thread_qos():
    if _SET_QOS is None or sys.platform != "darwin" or getattr(_QOS_LOCAL, "promoted", False):
        return
    try:
        _SET_QOS(0x21, 0)  # QOS_CLASS_USER_INTERACTIVE
    except OSError:
        pass
    _QOS_LOCAL.promoted = True


class _HealthCheckFilter(logging.Filter):
    """websockets 13.1 raises InvalidStatus(200) when process_request returns HTTP 200."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not (
            record.msg == "opening handshake failed"
            and isinstance(exc, websockets.exceptions.InvalidStatus)
            and exc.response.status_code == HTTPStatus.OK
        )


def _install_health_filter(logger: logging.Logger | None = None):
    target = logger or logging.getLogger("websockets.server")
    if not any(isinstance(f, _HealthCheckFilter) for f in target.filters):
        target.addFilter(_HealthCheckFilter())


def load_config():
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = json.loads((ROOT.parent / "config.example.json").read_text(encoding="utf-8"))
    config.update(serverUrl="ws://127.0.0.1:14514/ws", token=secrets.token_urlsafe(24))
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def decode_asr2_frame(frame: bytes) -> tuple[int, bytes]:
    """Decode an ASR2 binary frame: `ASR2` (4B) + `start_sample` (uint64 LE, 8B) + PCM16 LE."""
    if len(frame) < ASR2_HEADER_SIZE:
        raise ValueError(f"ASR2 frame too short: {len(frame)} bytes")
    if frame[:4] != ASR2_MAGIC:
        raise ValueError("Invalid ASR2 magic header")
    start_sample = struct.unpack_from("<Q", frame, 4)[0]
    pcm = frame[ASR2_HEADER_SIZE:]
    if len(pcm) % 2 != 0:
        raise ValueError("ASR2 PCM16 payload must have even byte length")
    return start_sample, pcm


def _corrector_accepts_context_hint(correct_fn) -> bool:
    try:
        sig = inspect.signature(correct_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "context_hint":
            return True
    return False


class AppendWave:
    def __init__(self, path: Path):
        self.path = path
        self.file = path.open("ab")

    def writeframesraw(self, pcm: bytes):
        self.file.write(pcm)

    def close(self):
        self.file.close()
        size = self.path.stat().st_size
        with self.path.open("r+b") as file:
            file.seek(4)
            file.write(struct.pack("<I", size - 8))
            file.seek(40)
            file.write(struct.pack("<I", size - 44))


@dataclass
class Session:
    """Legacy Protocol v1 session (lifetime bound to a single WebSocket)."""

    cache: dict = field(default_factory=dict)
    wav: wave.Wave_write | AppendWave | None = None
    text_path: Path | None = None
    transcript: str = ""
    final_text: str = ""
    pending_text: str = ""
    draft_text: str = ""
    draft_failed: bool = False
    audio: AudioBuffer = field(default_factory=AudioBuffer)
    audio_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    audio_queued_bytes: int = 0
    audio_task: asyncio.Task | None = None
    correction_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=4))
    compact_text: bool = False
    report_progress: bool = False
    processed_samples: int = 0
    reported_samples: int = 0
    correction_task: asyncio.Task | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    samples: int = 0
    started: bool = False
    paused: bool = False
    finished: bool = False
    send_messages: bool = True

    def combined_text(self) -> str:
        return self.final_text + self.pending_text + self.draft_text


def _merge_intervals(intervals) -> list[list[int]]:
    cleaned = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not cleaned:
        return []
    merged: list[list[int]] = [[cleaned[0][0], cleaned[0][1]]]
    for s, e in cleaned[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def _recognized_ranges(lecture: "LectureSession"):
    """Audio actually accounted for by a successful cut or verified silence."""
    for seg in lecture.doc.segments:
        if seg.kind == "speech" and seg.state in ("provisional", "suspect", "finalized") and not seg.failed:
            yield seg.sample_start, seg.sample_end
    yield from lecture.handled_silence_ranges


def _recognition_positions(lecture: "LectureSession") -> tuple[int, int]:
    """Latest successful endpoint for live lag, and gap-free prefix for auditing.

    Neither position proves a complete save. That requires the union of the
    ranges below, even if the last segment ends exactly at the end of the WAV.
    """
    acked = lecture.storage.acked_audio_samples
    ranges = _merge_intervals((max(0, start), min(acked, end))
                              for start, end in _recognized_ranges(lecture))
    if not ranges:
        return 0, 0
    prefix = ranges[0][1] if ranges[0][0] == 0 else 0
    return ranges[-1][1], prefix


def _compute_uncovered_samples(lecture: "LectureSession") -> int:
    # Called after final flush. Even a partial last window may contain speech.
    acked = lecture.storage.acked_audio_samples
    intervals = list(_recognized_ranges(lecture))
    for g in lecture.doc.audio_gaps:
        dur_samples = max(0, int(g.duration_ms * SAMPLE_RATE / 1000))
        if dur_samples > 0:
            intervals.append((int(g.sample_offset), int(g.sample_offset) + dur_samples))
    covered = sum(
        max(0, min(acked, end) - max(0, start))
        for start, end in _merge_intervals(intervals)
    )
    return acked - covered


@dataclass
class LectureSession:
    """Protocol v2 lecture session (decoupled from WebSocket connection lifetime)."""

    lecture_id: str
    storage: LectureStorage
    doc: LectureDocument
    audio: AudioBuffer
    engine: CorrectorEngine | None = None
    state: str = "recording"  # "recording" | "paused" | "saved"
    recognized_samples: int = 0
    contiguous_recognized_samples: int = 0
    cache: dict = field(default_factory=dict)
    current_draft_seg_id: str | None = None
    current_draft_text: str = ""
    current_draft_start_sample: int = 0
    draft_failed: bool = False
    after_pause_marker: bool = False
    after_audio_gap: bool = False
    long_silence_fired: bool = False
    compact_text: bool = False
    report_progress: bool = False
    processed_samples: int = 0
    audio_fed_samples: int = 0
    queued_wav_end: int | None = None
    reported_samples: int = 0
    handled_silence_ranges: list[list[int]] = field(default_factory=list)
    audio_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    audio_queued_bytes: int = 0
    audio_task: asyncio.Task | None = None
    correction_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=0))
    correction_task: asyncio.Task | None = None
    websocket: object | None = None
    connection_gen: int = 0
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    doc_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    patch_drain_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    persist_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    op_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    patch_outbox: deque = field(default_factory=deque)
    suppress_patches: bool = False
    last_failed_segments: list[str] = field(default_factory=list)
    final_complete: bool | None = None
    final_issues: list[str] = field(default_factory=list)
    created_at_ms: int = field(default_factory=lambda: time.time_ns() // 1_000_000)

    @property
    def final_text(self) -> str:
        return self.doc.rendered_text()

    def recompute_recognized_samples(self) -> int:
        self.recognized_samples, self.contiguous_recognized_samples = _recognition_positions(self)
        return self.recognized_samples

    def progress(self) -> dict[str, int]:
        acked = self.storage.acked_audio_samples
        return {
            "acked_audio_samples": acked,
            "processed_samples": min(acked, max(0, self.processed_samples)),
            "recognized_samples": self.recognized_samples,
            "contiguous_recognized_samples": self.contiguous_recognized_samples,
        }

    def record_silence_range(self, sample_start: int, sample_end: int) -> None:
        if sample_end > sample_start:
            self.handled_silence_ranges = _merge_intervals(
                self.handled_silence_ranges + [[int(sample_start), int(sample_end)]]
            )

    def state_payload(self) -> dict:
        paused_pre_seg_id = None
        if self.engine is not None and hasattr(self.engine, "get_pause_state"):
            pause_state = self.engine.get_pause_state()
            if isinstance(pause_state, dict):
                paused_pre_seg_id = pause_state.get("paused_pre_seg_id")
        self.recompute_recognized_samples()
        return {
            "protocol_version": 2,
            "lecture_id": self.lecture_id,
            "created_at_ms": self.created_at_ms,
            "state": self.state,
            **self.progress(),
            "handled_silence_ranges": list(self.handled_silence_ranges),
            "paused_pre_seg_id": paused_pre_seg_id,
            "after_pause_marker": self.after_pause_marker,
            "after_audio_gap": self.after_audio_gap,
            "failed_segments": list(self.last_failed_segments),
            "final_complete": self.final_complete,
            "final_issues": list(self.final_issues),
            "document": self.doc.to_dict(),
        }

    def snapshot(self) -> dict:
        snap = self.doc.snapshot_dict(
            acked_audio_samples=self.storage.acked_audio_samples,
            recognized_samples=self.recognized_samples,
        )
        snap.update(self.progress())
        return snap

    def ready_payload(self) -> dict:
        snap = self.snapshot()
        return {
            "type": "ready",
            "recording": self.lecture_id,
            **self.progress(),
            "doc_version": self.doc.doc_version,
            "applied_edit_ids": list(self.doc.applied_edit_ids),
            "completed_event_ids": list(self.doc.completed_event_ids),
            "state": self.state,
            "snapshot": {key: snap[key] for key in ("doc_version", "segments", "transcript")},
        }

    def done_payload(self, issues: list[str]) -> dict:
        saved = self.state == "saved"
        return {
            "type": "done",
            "recording": self.lecture_id,
            **self.snapshot(),
            "saved": saved,
            "complete": saved and not issues and self.final_complete is not False,
            "issues": issues,
            "gaps": [g.to_dict() for g in self.doc.audio_gaps],
            "failed_segments": list(self.last_failed_segments),
        }

    async def persist_async(self) -> None:
        async with self.persist_lock:
            payload = self.state_payload()
            transcript = self.doc.rendered_text()
            await asyncio.to_thread(self.storage.save_state, payload, transcript=transcript)


def local_draft_model(name):
    path = Path(name)
    if not path.is_dir():
        path = Path(os.environ["MODELSCOPE_CACHE"]) / "models" / name
    if all((path / file).is_file() for file in ("configuration.json", "config.yaml", "model.pt")):
        return str(path.resolve())


class StreamingRecognizer:
    backend = "funasr"

    def __init__(self, model_name: str, device: str, threads: int = DEFAULT_THREADS):
        from funasr import AutoModel

        self.device = device
        self.lock = threading.Lock()
        log.info("正在加载快速草稿模型，device=%s，threads=%d", device, threads)
        self.model = AutoModel(
            ncpu=threads,
            model=local_draft_model(model_name) or model_name,
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
        self._inference_context = nullcontext
        if device == "cpu" and sys.platform == "darwin" and platform.machine() == "arm64":
            import torch

            if __package__:
                from . import paraformer_cpu, paraformer_decoder, paraformer_sanm
            else:
                import paraformer_cpu
                import paraformer_decoder
                import paraformer_sanm

            count = paraformer_cpu.optimize_streaming_filters(self.model.model)
            enc = paraformer_cpu.optimize_encoder_linears(self.model.model)
            dec = paraformer_cpu.optimize_decoder_linears(self.model.model)
            fast = paraformer_sanm.optimize_cached_encoder(self.model.model)
            cached = paraformer_decoder.optimize_cached_decoder(self.model.model)
            self._inference_context = torch.inference_mode
            log.info("Paraformer 批量短卷积 %d 层，优化布局编码器 %d 层、解码器 %d 层，缓存编码 %d 层、解码 %d 层",
                     count, enc, dec, fast, cached)
        log.info("快速草稿模型加载完成")

    def recognize(self, session, pcm: bytes, is_final: bool = False) -> str:
        _promote_thread_qos()
        audio = pcm_float(pcm)
        with self.lock, self._inference_context():
            result = self.model.generate(
                input=audio,
                cache=session.cache,
                is_final=is_final,
                chunk_size=session.audio.chunk_size,
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
        if not result:
            return ""
        return result[0].get("text", "").strip()


def _draft_threads(config):
    default = 1 if config.get("streaming_backend", "funasr").lower() == "sherpa-onnx" else DEFAULT_THREADS
    return config.get("draft_threads", default)


def create_recognizer(config):
    backend = config.get("streaming_backend", "funasr").lower()
    if backend == "sherpa-onnx":
        if __package__:
            from .sherpa_recognizer import SherpaRecognizer
        else:
            from sherpa_recognizer import SherpaRecognizer
        return SherpaRecognizer(config)
    if backend != "funasr":
        raise ValueError(f"未知 streaming_backend：{backend}，可选 funasr、sherpa-onnx")
    return StreamingRecognizer(config["model"], config.get("streaming_device", "cpu"), _draft_threads(config))


def _next_draft(recognizer, previous, text):
    # Sherpa revises the whole current segment, including retractions to empty.
    if getattr(recognizer, "returns_full_text", False) is True:
        return text
    return previous + segment_delta(previous, text)


def finalize_draft(doc, seg_id, draft_text, sample_end, *, failed=False):
    """Commit the recognizer's own text through the normal edit/conflict merge."""
    return doc.apply_asr_update([seg_id], [{
        "text": format_transcript(draft_text),
        "sample_end": sample_end,
        "state": "finalized",
        "failed": failed,
        "uncertain": failed,
        "valid_passes": int(not failed),
    }])


class QwenCorrector:
    backend = "pytorch"

    def __init__(self, model_path: str, context: str, device: str | None = None):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.context = context
        self.lock = threading.Lock()
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if not device and sys.platform == "darwin" and torch.backends.mps.is_available():
            self.device = "mps"
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        if self.device == "mps":
            dtype = torch.float16
        log.info("正在加载 Qwen3-ASR 高精度校正模型，device=%s", self.device)
        self.model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=self.device,
            max_inference_batch_size=1,
            max_new_tokens=256,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        log.info("Qwen3-ASR 高精度校正模型加载完成")

    def correct(self, session, pcm: bytes, context_hint: str | None = None) -> str:
        audio = pcm_float(pcm)
        if audio.size < SAMPLE_RATE // 4:
            return ""
        context = self.context
        if context_hint and context_hint.strip():
            context += "\n" + context_hint.strip()
        # Only V1 final_text is a committed prefix. In V2 it also contains
        # the current draft and potentially later speech queued for correction.
        if isinstance(session, Session) and session.final_text:
            context += "\n前一段课堂内容：" + session.final_text[-120:]
        with self.lock:
            result = self.model.transcribe(
                audio=(audio, SAMPLE_RATE),
                language=None,
                context=context,
            )
        return result[0].text.strip()


def create_corrector(config):
    context = config.get("context", "中文课堂，准确记录老师原话。")
    backend = select_qwen_backend(config)
    if backend == "none":
        return None
    if backend == "antirez":
        return AntirezCorrector(config, context)
    if backend == "speech.cpp":
        return SpeechCppCorrector(config, context)
    if backend == "mlx":
        model = config.get("mlx_model", MLX_MODEL)
        path = ROOT.parent / model
        if model.startswith((".", "server/")) or path.exists():
            model = str(path.resolve())
        corrector = MLXQwenCorrector(model, context, int8=config.get("mlx_int8", True))
        if config.get("acoustic_coverage", True) and config.get("mlx_speculative", True):
            corrector.enable_coverage()
        if (model == MLX_MODEL and config.get("mlx_speculative", True)
                and config.get("mlx_prefill", True)):
            corrector.enable_prefill()
        return corrector
    path = ROOT.parent / config.get("qwen_model", "server/models/Qwen3-ASR-1.7B")
    return QwenCorrector(str(path.resolve()), context, config.get("qwen_device"))


def close_corrector(corrector, *, wait=True):
    """Release the owned recognition workers, including the optional CPU reader."""
    close = getattr(corrector, "close", None)
    if callable(close):
        close(wait=wait)
    elif getattr(corrector, "executor", None) is not None:
        corrector.executor.shutdown(wait=wait)


class AsrServer:
    def __init__(self, config):
        self.config = config
        self.corrector = create_corrector(config)
        try:
            self.recognizer = create_recognizer(config)
        except BaseException:
            close_corrector(self.corrector)
            raise
        self.clients = 0
        self.reload_lock = asyncio.Lock()
        self.lectures: dict[str, LectureSession] = {}
        self.history: HistoryStore | None = None
        self.history_clients = 0
        # A paused V1 capture has both a TXT and a WAV, just like a saved one.
        self._active_legacy: set[str] = set()
        self._history_lock = asyncio.Lock()
        self._editing_saved: str | None = None

    async def reload_tuning(self):
        # Never change shared models or cut parameters during a capture.
        if self.clients or not CONFIG_PATH.is_file():
            return
        # A temporarily disconnected V2 lecture can still hold a live Sherpa
        # decoder stream. Replacing its owner would drop the current prefix.
        if (getattr(self.recognizer, "returns_full_text", False) is True
                and any(lecture.state == "recording" for lecture in self.lectures.values())):
            return
        try:
            current = load_config()
            tuning = {k: current.get(k, v) for k, v in SEGMENT_DEFAULTS.items()}
            ms = current.get("draft_ms", 300)
            threads = _draft_threads(current)
            if ms not in DRAFT_WINDOWS or type(threads) is not int or not 1 <= threads <= 64:
                raise ValueError("无效的草稿参数")
            if threads != _draft_threads(self.config):
                self.recognizer = await asyncio.to_thread(create_recognizer, dict(self.config, draft_threads=threads))
            self.config.update(tuning, draft_ms=ms, draft_threads=threads)
        except Exception:
            log.exception("读取调优配置失败，保留原配置")

    # ==================================================================
    # Legacy Protocol v1 (unchanged for backward compatibility)
    # ==================================================================

    async def _send_locked(self, websocket, session: Session, text: str = "",
                           final: bool = False, stage: str = "draft", send: bool = True):
        if not send or not session.send_messages:
            return
        payload = {
            "type": "text",
            "text": text,
            "pending_text": session.pending_text,
            "draft_text": session.draft_text,
            "final": final,
            "stage": stage,
        }
        if stage == "progress":
            payload = {"type": "progress"}
        elif not session.compact_text:
            payload["transcript"] = session.combined_text()
        if session.report_progress:
            payload["processed_samples"] = session.processed_samples
            session.reported_samples = session.processed_samples
        try:
            await websocket.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        except websockets.ConnectionClosed:
            # Keep draining the bounded queue so disconnects can finish saving.
            session.send_messages = False

    async def send_snapshot(self, websocket, session: Session, text: str = "",
                            final: bool = False, stage: str = "draft", send: bool = True):
        if not send or not session.send_messages:
            return
        async with session.send_lock:
            await self._send_locked(websocket, session, text, final, stage, send)

    async def audio_worker(self, websocket, session: Session):
        while True:
            pcm = await session.audio_queue.get()
            try:
                session.audio_queued_bytes -= len(pcm)
                await self.process_audio(websocket, session, pcm)
            except Exception:
                log.exception("音频处理失败")
            finally:
                session.audio_queue.task_done()

    async def process_audio(self, websocket, session, pcm, final=False, send=True):
        for block, segment in session.audio.feed(pcm, final):
            if (self.corrector is not None and not final and segment is None
                    and session.audio_queued_bytes > DRAFT_BACKLOG_BYTES):
                # Shed stale non-final drafts when falling behind real time;
                # keep audio.feed() and queue_correction() lossless for Qwen/WAV.
                session.cache.clear()
                session.processed_samples = session.audio.emitted_samples
                if session.report_progress and session.processed_samples - session.reported_samples >= SAMPLE_RATE:
                    await self.send_snapshot(websocket, session, stage="progress", send=send)
                continue
            try:
                text = await asyncio.to_thread(
                    self.recognizer.recognize, session, block, segment is not None)
                draft = _next_draft(self.recognizer, session.draft_text, text)
            except Exception:
                if self.corrector is not None:
                    raise
                log.exception("流式识别失败，保留已识别文字")
                draft = session.draft_text
                first_failure = not session.draft_failed
                session.draft_failed = True
                if first_failure and send and session.send_messages:
                    async with session.send_lock:
                        try:
                            await websocket.send(json.dumps({
                                "type": "error", "code": "draft_failed", "message": "部分音频识别失败，请核对录音",
                            }, ensure_ascii=False))
                        except websockets.ConnectionClosed:
                            session.send_messages = False
            # Count actual recognizer input, excluding lookahead padding and
            # audio received in the same packet but not yet processed.
            session.processed_samples = session.audio.emitted_samples
            if self.corrector is None and segment is not None:
                session.cache.clear()
                async with session.send_lock:
                    delta = segment_delta(session.final_text, format_transcript(draft))
                    session.final_text += delta
                    session.draft_text = ""
                    await self._send_locked(websocket, session, delta, True, "corrected", send)
                continue
            if draft != session.draft_text:
                async with session.send_lock:
                    delta = draft.removeprefix(session.draft_text)
                    session.draft_text = draft
                    await self._send_locked(websocket, session, delta, send=send)
            elif session.report_progress and session.processed_samples - session.reported_samples >= SAMPLE_RATE:
                # Silence should not look like a growing queue on the phone.
                await self.send_snapshot(websocket, session, stage="progress", send=send)
            if segment is not None:
                session.cache.clear()
                await self.queue_correction(session, segment)

    async def queue_correction(self, session: Session, pcm: bytes):
        async with session.send_lock:
            draft = session.draft_text
            session.pending_text += draft
            session.draft_text = ""
        await session.correction_queue.put((pcm, draft))

    async def correction_worker(self, websocket, session: Session):
        while True:
            pcm, draft = await session.correction_queue.get()
            try:
                send = session.send_messages
                failed = False
                is_echo = False
                try:
                    if isinstance(self.corrector, (MLXQwenCorrector, NativeQwenCorrector)):
                        corrected, is_echo = await self.corrector.correct_with_status_async(pcm)
                    else:
                        corrected = await asyncio.to_thread(self.corrector.correct, session, pcm)
                except Exception:
                    log.exception("Qwen 校正失败，本段保留快速草稿")
                    corrected = ""
                    failed = True
                if failed or is_echo or not corrected or not any(c.isalnum() for c in corrected):
                    corrected = draft
                sliced = False
                try:
                    formatted = format_transcript(corrected)
                    async with session.send_lock:
                        corrected = segment_delta(session.final_text, formatted)
                        session.final_text += corrected
                        session.pending_text = session.pending_text[len(draft):]
                        sliced = True
                        await self._send_locked(
                            websocket, session, corrected, True, "corrected", send)
                    log.info("完成一段高精度校正，本段字数=%d", len(corrected))
                except Exception:
                    log.exception("校正结果提交或发送失败")
                    if not sliced:
                        async with session.send_lock:
                            session.pending_text = session.pending_text[len(draft):]
            finally:
                session.correction_queue.task_done()

    async def complete_capture(self, websocket, session: Session, send: bool):
        if session.audio_task is None and session.correction_task is None and session.wav is None:
            return
        try:
            if session.audio_task:
                await session.audio_queue.join()
                session.audio_task.cancel()
                try:
                    await session.audio_task
                except asyncio.CancelledError:
                    pass
                session.audio_task = None
            if session.started and session.samples:
                await self.process_audio(websocket, session, b"", final=True, send=send)
                if session.correction_task:
                    await session.correction_queue.join()
        finally:
            if session.audio_task:
                session.audio_task.cancel()
                try:
                    await session.audio_task
                except asyncio.CancelledError:
                    pass
                session.audio_task = None
            if session.correction_task:
                session.correction_task.cancel()
                try:
                    await session.correction_task
                except asyncio.CancelledError:
                    pass
                session.correction_task = None
            if session.wav:
                session.wav.close()
                session.wav = None

    async def pause(self, websocket, session: Session):
        if not session.started or session.finished or session.paused:
            return
        session.paused = True
        await self.complete_capture(websocket, session, True)
        session.transcript = session.combined_text()
        if session.text_path:
            session.text_path.write_text(session.transcript, encoding="utf-8")
        await websocket.send(json.dumps({
            "type": "paused",
            "transcript": session.transcript,
            "recording": session.text_path.stem if session.text_path else "",
        }, ensure_ascii=False))
        log.info("会话已暂停：%s", session.text_path)

    async def resume(self, websocket, session: Session, edited_text: str):
        if not session.paused or session.finished or not session.text_path:
            return
        session.final_text = edited_text
        session.pending_text = ""
        session.draft_text = ""
        session.transcript = edited_text
        session.cache = {}
        session.wav = AppendWave(session.text_path.with_suffix(".wav"))
        session.paused = False
        session.send_messages = True
        if self.corrector is not None:
            session.correction_task = asyncio.create_task(
                self.correction_worker(websocket, session))
        session.audio_task = asyncio.create_task(
            self.audio_worker(websocket, session))
        await websocket.send(json.dumps({"type": "ready"}))
        log.info("会话继续：%s", session.text_path.stem)

    async def save(self, websocket, session: Session, edited_text: str):
        if not session.started or session.finished:
            return
        if not session.paused:
            before = session.final_text
            session.paused = True
            await self.complete_capture(websocket, session, True)
            tail = session.final_text[len(before):]
            session.final_text = edited_text + tail
        else:
            session.final_text = edited_text
        session.pending_text = ""
        session.draft_text = ""
        session.transcript = session.final_text
        await self.finish(websocket, session)

    async def finish(self, websocket, session: Session, send_done: bool = True):
        if session.finished:
            return
        session.finished = True
        session.send_messages = send_done
        try:
            await self.complete_capture(websocket, session, send_done)
        except Exception:
            log.exception("结束识别失败")
        finally:
            session.transcript = session.combined_text()
            if session.text_path:
                session.text_path.write_text(session.transcript, encoding="utf-8")
                self._active_legacy.discard(session.text_path.stem)
            if send_done:
                await websocket.send(json.dumps({
                    "type": "done",
                    "transcript": session.transcript,
                    "recording": session.text_path.stem if session.text_path else "",
                    **({"complete": False, "issues": ["draft_failed"]} if session.draft_failed else {}),
                }, ensure_ascii=False))
            log.info("会话结束，字数=%d，录音=%s", len(session.transcript), session.text_path)

    # ==================================================================
    # Protocol v2 (versioned document merge, durable storage, resume)
    # ==================================================================

    async def _send_v2(self, lecture: LectureSession, payload: dict, *, target_ws=None, expected_gen: int | None = None):
        ws = target_ws if target_ws is not None else lecture.websocket
        if ws is None:
            return
        if expected_gen is not None and lecture.connection_gen != expected_gen:
            return
        envelope = {"protocol_version": 2, "lecture_id": lecture.lecture_id, **payload}
        encoded = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
        async with lecture.send_lock:
            if expected_gen is not None and lecture.connection_gen != expected_gen:
                return
            if target_ws is None and lecture.websocket is not ws:
                return
            try:
                await ws.send(encoded)
            except websockets.ConnectionClosed:
                if lecture.websocket is ws:
                    lecture.websocket = None

    async def _send_v2_error(self, websocket, lecture_id: str, code: str, message: str):
        payload = {
            "type": "error",
            "protocol_version": 2,
            "lecture_id": lecture_id,
            "code": code,
            "message": message,
        }
        try:
            await websocket.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        except websockets.ConnectionClosed:
            pass

    def _enqueue_v2_patch(self, lecture: LectureSession, patch: dict | None) -> None:
        """Synchronously enqueue a doc_patch immediately after doc mutation (zero awaits)."""
        if patch is None or lecture.suppress_patches:
            return
        lecture.patch_outbox.append(patch)

    async def _drain_v2_patch_outbox(self, lecture: LectureSession) -> None:
        """Drain queued doc_patch frames strictly FIFO so clients see contiguous versions."""
        async with lecture.patch_drain_lock:
            while lecture.patch_outbox:
                patch = lecture.patch_outbox.popleft()
                await self._send_v2(
                    lecture,
                    {
                        "type": "doc_patch",
                        **lecture.progress(),
                        **patch,
                    },
                )

    async def _send_v2_patch(
        self, lecture: LectureSession, patch: dict | None, *, persist: bool = True
    ):
        if patch is None:
            return
        if patch.get("acked_edit_ids"):
            await lecture.persist_async()
            self._enqueue_v2_patch(lecture, patch)
            await self._drain_v2_patch_outbox(lecture)
            return
        self._enqueue_v2_patch(lecture, patch)
        await self._drain_v2_patch_outbox(lecture)
        if persist:
            await lecture.persist_async()

    def _make_correct_fn(self, lecture: LectureSession):
        async def _correct_fn(pcm: bytes, context_hint: str | None = None) -> tuple[str, bool, bool]:
            try:
                if isinstance(self.corrector, (MLXQwenCorrector, NativeQwenCorrector)):
                    text, is_echo = await self.corrector.correct_with_status_async(
                        pcm, context_hint=context_hint
                    )
                    return text, bool(is_echo), False
                if _corrector_accepts_context_hint(self.corrector.correct):
                    text = await asyncio.to_thread(
                        self.corrector.correct, lecture, pcm, context_hint=context_hint
                    )
                else:
                    text = await asyncio.to_thread(self.corrector.correct, lecture, pcm)
                return str(text or ""), False, False
            except Exception as exc:
                log.warning("Qwen correction error (lecture=%s): %s", lecture.lecture_id, exc)
                return "", False, True

        return _correct_fn

    def _build_engine(self, lecture: LectureSession) -> CorrectorEngine | None:
        if self.corrector is None:
            return None

        async def _on_patch(patch: dict):
            # Report the result of this cut in its patch, even when no
            # subsequent audio arrives to elicit another acknowledgement.
            lecture.recompute_recognized_samples()
            await self._send_v2_patch(lecture, patch, persist=True)

        mlx = self.corrector if isinstance(self.corrector, MLXQwenCorrector) else None
        verifier = self.corrector if isinstance(self.corrector, SpeechCppCorrector) else mlx
        return CorrectorEngine(
            document=lecture.doc,
            correct_fn=self._make_correct_fn(lecture),
            read_audio_fn=lecture.storage.read_pcm,
            config=self.config,
            on_patch=_on_patch,
            review_empty_fn=mlx.acoustic.review if mlx and mlx.acoustic else None,
            verify_draft_fn=verifier.verify_draft_async if verifier else None,
            read_context_fn=mlx.read_context_async if mlx else None,
            verify_boundary_fn=verifier.verify_boundary_async if verifier else None,
        )

    def _get_or_restore_lecture(self, lecture_id: str) -> LectureSession:
        existing = self.lectures.get(lecture_id)
        if existing is not None:
            return existing

        loaded = LectureStorage.load_if_exists(RECORDINGS, lecture_id, sample_rate=SAMPLE_RATE)
        paused_pre_seg_id = None
        if loaded is not None:
            storage, state = loaded
            doc_data = state.get("document")
            doc = LectureDocument.from_dict(doc_data) if doc_data else LectureDocument(lecture_id)
            rec_samples = int(state.get("recognized_samples", 0))
            proc_samples = int(state.get("processed_samples", rec_samples))
            paused_pre_seg_id = state.get("paused_pre_seg_id")
            raw_final_complete = state.get("final_complete")
            created = state.get("created_at_ms")
            if type(created) is not int or not 0 < created <= 253402300799000:
                info = storage.wav_path.stat()
                created = int(getattr(info, "st_birthtime", info.st_mtime) * 1000)
            lecture = LectureSession(
                lecture_id=lecture_id,
                created_at_ms=created,
                storage=storage,
                doc=doc,
                audio=AudioBuffer(self.config, start_sample=proc_samples),
                state=str(state.get("state", "paused")),
                recognized_samples=rec_samples,
                processed_samples=proc_samples,
                audio_fed_samples=proc_samples,
                handled_silence_ranges=_merge_intervals(state.get("handled_silence_ranges", [])),
                after_pause_marker=bool(state.get("after_pause_marker", False)),
                after_audio_gap=bool(state.get("after_audio_gap", False)),
                last_failed_segments=list(state.get("failed_segments", [])),
                final_complete=(bool(raw_final_complete) if raw_final_complete is not None else None),
                final_issues=list(state.get("final_issues", [])),
            )
            lecture.recompute_recognized_samples()
        else:
            storage = LectureStorage(RECORDINGS, lecture_id, sample_rate=SAMPLE_RATE)
            doc = LectureDocument(lecture_id)
            lecture = LectureSession(
                lecture_id=lecture_id,
                storage=storage,
                doc=doc,
                audio=AudioBuffer(self.config, start_sample=0),
                state="recording",
                recognized_samples=0,
                processed_samples=0,
                audio_fed_samples=0,
            )
        lecture.engine = self._build_engine(lecture)
        if paused_pre_seg_id is not None and hasattr(lecture.engine, "restore_pause_state"):
            lecture.engine.restore_pause_state({"paused_pre_seg_id": paused_pre_seg_id})
        self.lectures[lecture_id] = lecture
        return lecture

    def _ensure_v2_workers(self, lecture: LectureSession):
        if lecture.engine is not None and (lecture.correction_task is None or lecture.correction_task.done()):
            lecture.correction_task = asyncio.create_task(self._v2_correction_worker(lecture))
        if lecture.audio_task is None or lecture.audio_task.done():
            lecture.audio_task = asyncio.create_task(self._v2_audio_worker(lecture))

    async def _v2_stop_workers(self, lecture: LectureSession):
        if lecture.audio_task is not None:
            lecture.audio_task.cancel()
            try:
                await lecture.audio_task
            except asyncio.CancelledError:
                pass
            lecture.audio_task = None
        if lecture.correction_task is not None:
            lecture.correction_task.cancel()
            try:
                await lecture.correction_task
            except asyncio.CancelledError:
                pass
            lecture.correction_task = None

    async def _replay_pending_correction_segments(self, lecture: LectureSession) -> None:
        """Replay persisted pending cuts in sample order."""
        if lecture.engine is None:
            # An unfinished recording may have been made with Qwen enabled.
            # Keep its closed cuts and user edits, and replay only active drafts.
            closed = [s.id for s in lecture.doc.segments
                      if s.kind == "speech" and s.state in ("pending_correction", "provisional", "suspect")]
            if closed:
                patch = lecture.doc.finalize_segments(closed)
                lecture.recompute_recognized_samples()
                await self._send_v2_patch(lecture, patch)
            return
        pending = sorted(
            (s for s in lecture.doc.segments if s.kind == "speech" and s.state == "pending_correction"),
            key=lambda s: (s.sample_start, s.sample_end),
        )
        for seg in pending:
            pcm = lecture.storage.read_pcm(seg.sample_start, seg.sample_end)
            draft_text = seg.last_asr_text
            has_speech = bool(draft_text.strip()) or pcm_has_speech(pcm, lecture.audio.threshold)
            cut_info = SegmentCutInfo(
                sample_start=int(seg.sample_start),
                sample_end=int(seg.sample_end),
                cut_reason="replay_pending_correction",
                trailing_silence_sec=0.0,
                had_speech=has_speech,
                speech_ratio=1.0 if has_speech else 0.0,
            )
            after_pause = lecture.after_pause_marker or (
                hasattr(lecture.engine, "has_pending_pause_continuation")
                and bool(lecture.engine.has_pending_pause_continuation())
            )
            after_gap = lecture.after_audio_gap
            await lecture.engine.on_segment_cut(
                seg.id,
                pcm,
                draft_text,
                cut_info,
                after_pause_marker=after_pause,
                after_audio_gap=after_gap,
            )
            seg_now = lecture.doc.get_segment(seg.id)
            is_pure_silence = (
                not has_speech
                and not draft_text.strip()
                and (seg_now is None or (not seg_now.text.strip() and not seg_now.failed))
            )
            if is_pure_silence:
                lecture.record_silence_range(seg.sample_start, seg.sample_end)
            else:
                if hasattr(lecture.engine, "has_pending_pause_continuation"):
                    lecture.after_pause_marker = bool(lecture.engine.has_pending_pause_continuation())
                else:
                    lecture.after_pause_marker = False
                lecture.after_audio_gap = False
        if pending:
            await lecture.engine.drain()
            lecture.recompute_recognized_samples()

    async def _catch_up_wav(self, lecture: LectureSession):
        """Recover pending_correction/draft segments and catch up durable WAV audio."""
        acked = lecture.storage.acked_audio_samples
        if lecture.state == "saved":
            return

        # Live reconnections retain the model cache and even sub-frame tails.
        # Replaying a pending cut here would race its in-flight correction.
        if lecture.audio_task is not None and not lecture.audio_task.done():
            await lecture.audio_queue.join()
            if lecture.audio_fed_samples == acked:
                return
            await self._v2_drain_corrections(lecture)

        prev_suppress = lecture.suppress_patches
        lecture.suppress_patches = True
        try:
            await self._replay_pending_correction_segments(lecture)

            # processed_samples includes transient model windows which may
            # have produced no text. After a restart only closed cuts survive.
            # Failed cuts are retried separately by on_save_finalize().
            completed_end = max(
                (s.sample_end for s in lecture.doc.segments
                 if s.kind == "speech" and s.state != "draft"),
                default=0,
            )
            silence_end = max((end for _, end in lecture.handled_silence_ranges), default=0)
            start = min(acked, max(0, completed_end, silence_end))
            lecture.processed_samples = start
            lecture.audio_fed_samples = start
            lecture.audio.reset_for_pause(start)
            lecture.cache.clear()
            lecture.current_draft_seg_id = None
            lecture.current_draft_text = ""
            lecture.draft_failed = False
            drafts = {
                s.sample_start: s.id for s in lecture.doc.segments
                if s.kind == "speech" and s.state == "draft"
            }

            # Replay uncached audio in bounded chunks, honoring recorded barriers.
            if start < acked:
                barriers: list[tuple[int, str, str]] = []
                for m in lecture.doc.pause_markers:
                    if start < m.sample_offset <= acked:
                        barriers.append((m.sample_offset, "pause", m.reason))
                for g in lecture.doc.audio_gaps:
                    if start < g.sample_offset <= acked:
                        barriers.append((g.sample_offset, "gap", g.reason))
                barriers.sort(key=lambda item: item[0])

                cursor = start
                ranges: list[tuple[int, int, tuple[str, str] | None]] = []
                for offset, kind, reason in barriers:
                    if offset > cursor:
                        ranges.append((cursor, offset, (kind, reason)))
                    cursor = offset
                if cursor < acked:
                    ranges.append((cursor, acked, None))

                for seg_start, seg_end, barrier in ranges:
                    lecture.audio.reset_for_pause(seg_start)
                    lecture.cache.clear()
                    lecture.current_draft_seg_id = drafts.get(seg_start)
                    lecture.current_draft_start_sample = seg_start
                    lecture.current_draft_text = ""
                    await self._feed_wav_to(lecture, seg_end, replay=True)
                    should_finalize = barrier is not None or lecture.state == "paused"
                    if should_finalize:
                        reason = barrier[0] if barrier else "catchup"
                        await self._v2_process_audio(lecture, b"", final=True, final_reason=reason, send=False)
                        await self._v2_drain_corrections(lecture)
                        if barrier is not None:
                            if barrier[0] == "pause" and lecture.engine is not None:
                                await lecture.engine.on_pause_boundary(seg_end, barrier[1])
                                lecture.after_pause_marker = True
                            elif barrier[0] == "gap" and lecture.engine is not None:
                                await lecture.engine.on_audio_gap(seg_end, 0, barrier[1])
                                lecture.after_audio_gap = True
                    lecture.processed_samples = max(lecture.processed_samples, seg_end)

            await self._v2_drain_corrections(lecture)
            lecture.audio_fed_samples = max(lecture.audio_fed_samples, acked)
            lecture.recompute_recognized_samples()
        finally:
            lecture.suppress_patches = prev_suppress

    async def _v2_process_correction_item(self, lecture: LectureSession, item: tuple, *, persist: bool = False) -> None:
        if lecture.engine is None:
            return
        kind = item[0]
        if kind == "cut":
            _, seg_id, sample_start, sample_end, draft_text, cut_info, after_pause, after_gap = item
            pcm = lecture.storage.read_pcm(sample_start, sample_end)
            await lecture.engine.on_segment_cut(
                seg_id,
                pcm,
                draft_text,
                cut_info,
                after_pause_marker=after_pause,
                after_audio_gap=after_gap,
            )
            await lecture.engine.drain()
            seg_now = lecture.doc.get_segment(seg_id)
            is_pure_silence = (
                cut_info is not None
                and not cut_info.had_speech
                and not (draft_text or "").strip()
                and (seg_now is None or (not seg_now.text.strip() and not seg_now.failed))
            )
            if is_pure_silence:
                lecture.record_silence_range(sample_start, sample_end)
            else:
                if hasattr(lecture.engine, "has_pending_pause_continuation"):
                    lecture.after_pause_marker = bool(lecture.engine.has_pending_pause_continuation())
                else:
                    lecture.after_pause_marker = False
                lecture.after_audio_gap = False
            lecture.recompute_recognized_samples()
            if persist:
                await lecture.persist_async()
        elif kind == "long_silence":
            if len(item) >= 3:
                _, quiet_sec, cutoff_sample = item[0], item[1], item[2]
            else:
                _, quiet_sec = item[0], item[1]
                cutoff_sample = None
            await lecture.engine.on_long_silence(quiet_sec, cutoff_sample=cutoff_sample)
            if persist:
                await lecture.persist_async()

    async def _v2_drain_corrections(self, lecture: LectureSession):
        if lecture.correction_task is not None and not lecture.correction_task.done():
            await lecture.correction_queue.join()
        else:
            while not lecture.correction_queue.empty():
                item = lecture.correction_queue.get_nowait()
                try:
                    await self._v2_process_correction_item(lecture, item, persist=False)
                finally:
                    lecture.correction_queue.task_done()
        if lecture.engine is not None:
            await lecture.engine.drain()

    async def _feed_wav_to(self, lecture: LectureSession, target: int, *, replay: bool = False):
        """Stream a durable range in bounded blocks during recovery or a burst upload."""
        while lecture.audio_fed_samples < target:
            start = lecture.audio_fed_samples
            end = min(start + SAMPLE_RATE, target)
            chunk = lecture.storage.read_pcm(start, end)
            if len(chunk) != (end - start) * 2:
                raise OSError("Incomplete WAV read during recovery")
            if not replay:
                lecture.audio_queued_bytes = max(0, lecture.audio_queued_bytes - len(chunk))
            await self._v2_process_audio(lecture, chunk, send=not replay)
            lecture.audio_fed_samples = end
            if replay and not lecture.correction_queue.empty():
                await self._v2_drain_corrections(lecture)

    async def _v2_audio_worker(self, lecture: LectureSession):
        while True:
            item = await lecture.audio_queue.get()
            try:
                if item is None:
                    # One queued marker covers the whole overflow so even
                    # thousands of tiny packets retain no extra PCM or tuples.
                    target = lecture.queued_wav_end
                    lecture.queued_wav_end = None
                    if target is not None:
                        await self._feed_wav_to(lecture, target)
                    continue
                chunk_start, chunk_end, chunk_pcm = item
                lecture.audio_queued_bytes = max(0, lecture.audio_queued_bytes - len(chunk_pcm))
                if chunk_end <= lecture.audio_fed_samples:
                    continue
                if chunk_start > lecture.audio_fed_samples:
                    await self._feed_wav_to(lecture, chunk_start)
                skip_bytes = (lecture.audio_fed_samples - chunk_start) * 2
                await self._v2_process_audio(lecture, chunk_pcm[skip_bytes:])
                lecture.audio_fed_samples = chunk_end
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("v2 音频处理失败 lecture=%s", lecture.lecture_id)
            finally:
                lecture.audio_queue.task_done()

    async def _v2_process_audio(
        self,
        lecture: LectureSession,
        pcm: bytes,
        *,
        final: bool = False,
        final_reason: str = "finalize",
        send: bool = True,
    ):
        for block, segment in lecture.audio.feed(pcm, final=final, final_reason=final_reason):
            # Capture cut_info immediately before any await so concurrent resets never clear it.
            cut_info = lecture.audio.last_cut_info if segment is not None else None
            if (self.corrector is not None and not final and segment is None
                    and lecture.audio_queued_bytes > DRAFT_BACKLOG_BYTES):
                # Shed stale non-final drafts when falling behind >3s; WAV and Qwen stay lossless.
                lecture.cache.clear()
                lecture.processed_samples = lecture.audio.emitted_samples
                if send and lecture.report_progress and lecture.processed_samples - lecture.reported_samples >= SAMPLE_RATE:
                    lecture.reported_samples = lecture.processed_samples
                    await self._send_v2(
                        lecture,
                        {
                            "type": "progress",
                            **lecture.progress(),
                        },
                    )
                continue

            try:
                text = await asyncio.to_thread(
                    self.recognizer.recognize, lecture, block, segment is not None
                )
                draft = _next_draft(self.recognizer, lecture.current_draft_text, text)
            except Exception as exc:
                log.warning(
                    "Draft recognizer failed (lecture=%s, final=%s): %s",
                    lecture.lecture_id, segment is not None, exc,
                )
                draft = lecture.current_draft_text
                if self.corrector is None:
                    lecture.draft_failed = True
            lecture.processed_samples = lecture.audio.emitted_samples

            if draft != lecture.current_draft_text:
                patch = None
                async with lecture.doc_lock:
                    rollback = lecture.doc.snapshot_for_rollback() if lecture.doc.pending_edits else None
                    if lecture.current_draft_seg_id is None:
                        lecture.current_draft_seg_id = lecture.doc.next_seg_id()
                        lecture.current_draft_start_sample = (
                            cut_info.sample_start
                            if cut_info is not None
                            else lecture.audio.segment_start_sample
                        )
                    lecture.current_draft_text = draft
                    seg_end = (
                        cut_info.sample_end
                        if cut_info is not None
                        else lecture.audio.total_samples
                    )
                    patch = lecture.doc.update_draft(
                        lecture.current_draft_seg_id,
                        lecture.current_draft_start_sample,
                        seg_end,
                        lecture.current_draft_text,
                    )
                    if send and patch is not None and patch.get("acked_edit_ids"):
                        try:
                            await lecture.persist_async()
                        except Exception as exc:
                            log.warning("Failed to persist deferred edit ack on draft (lecture=%s): %s", lecture.lecture_id, exc)
                            if rollback is not None:
                                lecture.doc.restore_from_rollback(rollback)
                            patch = None
                    if send and patch is not None:
                        self._enqueue_v2_patch(lecture, patch)
                if send and patch is not None:
                    await self._drain_v2_patch_outbox(lecture)
            elif send and lecture.report_progress and lecture.processed_samples - lecture.reported_samples >= SAMPLE_RATE:
                lecture.reported_samples = lecture.processed_samples
                await self._send_v2(
                    lecture,
                    {
                        "type": "progress",
                        **lecture.progress(),
                    },
                )

            # Publish this draft before spending spare GPU time. Skip
            # recovery, bulk uploads, backlogs and silent windows.
            if (segment is None and send and not final and lecture.current_draft_text
                    and not lecture.audio_queued_bytes and len(pcm) <= lecture.audio.stride
                    and lecture.correction_queue.empty()
                    and isinstance(self.corrector, MLXQwenCorrector)):
                self.corrector.prefill(lecture.audio)

            if segment is not None:
                lecture.cache.clear()
                seg_id = lecture.current_draft_seg_id
                draft_text = lecture.current_draft_text
                seg_start = (
                    int(cut_info.sample_start)
                    if cut_info is not None
                    else int(lecture.current_draft_start_sample)
                )
                seg_end = (
                    int(cut_info.sample_end)
                    if cut_info is not None
                    else int(lecture.audio.total_samples)
                )
                after_pause = lecture.after_pause_marker
                after_gap = lecture.after_audio_gap
                is_silent_empty_cut = (
                    cut_info is not None
                    and not cut_info.had_speech
                    and not (draft_text or "").strip()
                )
                pending_patch = None
                async with lecture.doc_lock:
                    if seg_id is None:
                        seg_id = lecture.doc.next_seg_id()
                        lecture.current_draft_start_sample = seg_start
                        init_patch = lecture.doc.update_draft(seg_id, seg_start, seg_end, draft_text)
                        if send and init_patch is not None:
                            self._enqueue_v2_patch(lecture, init_patch)
                    if self.corrector is None:
                        pending_patch = finalize_draft(
                            lecture.doc, seg_id, draft_text, seg_end, failed=lecture.draft_failed,
                        )
                        if is_silent_empty_cut and not lecture.draft_failed:
                            lecture.record_silence_range(seg_start, seg_end)
                        lecture.draft_failed = False
                        lecture.recompute_recognized_samples()
                    else:
                        pending_patch = lecture.doc.mark_pending_correction(seg_id, seg_end)
                    if send and pending_patch is not None:
                        self._enqueue_v2_patch(lecture, pending_patch)
                if send:
                    await self._drain_v2_patch_outbox(lecture)

                lecture.current_draft_seg_id = None
                lecture.current_draft_text = ""
                # Preserve after_pause_marker and after_audio_gap across pure-silence/empty cuts!
                if not is_silent_empty_cut:
                    lecture.after_pause_marker = False
                    lecture.after_audio_gap = False
                if self.corrector is not None:
                    lecture.correction_queue.put_nowait((
                        "cut",
                        seg_id,
                        seg_start,
                        seg_end,
                        draft_text,
                        cut_info,
                        after_pause,
                        after_gap,
                    ))
                await lecture.persist_async()

            # Long silence detection driven ONLY by real audio frames (never wall-clock network delay).
            if lecture.engine is None:
                continue
            quiet_sec = lecture.audio.continuous_quiet_seconds
            long_thresh = lecture.engine.long_silence_seconds
            if quiet_sec >= long_thresh:
                if not lecture.long_silence_fired:
                    lecture.long_silence_fired = True
                    cutoff_sample = int(lecture.audio.total_samples)
                    lecture.correction_queue.put_nowait(("long_silence", quiet_sec, cutoff_sample))
            else:
                lecture.long_silence_fired = False

    async def _v2_correction_worker(self, lecture: LectureSession):
        while True:
            item = await lecture.correction_queue.get()
            try:
                await self._v2_process_correction_item(lecture, item, persist=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("v2 校正任务失败 lecture=%s", lecture.lecture_id)
            finally:
                lecture.correction_queue.task_done()

    async def _v2_drain_pipeline(
        self,
        lecture: LectureSession,
        *,
        final_flush: bool = False,
        final_reason: str = "finalize",
    ):
        if lecture.audio_task is not None and not lecture.audio_task.done():
            await lecture.audio_queue.join()
        if final_flush:
            await self._v2_process_audio(lecture, b"", final=True, final_reason=final_reason, send=True)
        await self._v2_drain_corrections(lecture)
        await self._drain_v2_patch_outbox(lecture)

    async def _v2_handle_start(self, websocket, data: dict) -> tuple[LectureSession | None, int]:
        raw_lecture_id = data.get("lecture_id", "")
        try:
            lecture_id = validate_lecture_id(raw_lecture_id)
        except ValueError as exc:
            await self._send_v2_error(websocket, str(raw_lecture_id), "invalid_lecture_id", str(exc))
            return None, 0

        if data.get("sample_rate") != SAMPLE_RATE or data.get("channels") != 1:
            await self._send_v2_error(websocket, lecture_id, "unsupported_audio", "仅支持 16kHz 单声道 PCM16")
            return None, 0

        sync_only = data.get("sync_only") is True
        if self._editing_saved == lecture_id:
            await self._send_v2_error(websocket, lecture_id, "history_busy", "文稿正在校订，请稍后重试")
            return None, 0
        lecture = self._get_or_restore_lecture(lecture_id)
        async with lecture.op_lock:
            lecture.connection_gen += 1
            conn_gen = lecture.connection_gen
            # Discard patches until the new client has a matching ready snapshot.
            lecture.websocket = None
            lecture.compact_text = data.get("compact_text") is True
            lecture.report_progress = data.get("report_progress") is True

            await self._catch_up_wav(lecture)
            if lecture.state != "saved" and not sync_only:
                self._ensure_v2_workers(lecture)
            await self._drain_v2_patch_outbox(lecture)
            await lecture.persist_async()
            lecture.websocket = websocket
            await self._send_v2(
                lecture, lecture.ready_payload(), target_ws=websocket, expected_gen=conn_gen,
            )
        log.info("v2 会话就绪：%s (state=%s, acked=%d, recognized=%d, sync_only=%s)",
                 lecture_id, lecture.state, lecture.storage.acked_audio_samples,
                 lecture.recognized_samples, sync_only)
        return lecture, conn_gen

    async def _v2_handle_binary(self, lecture: LectureSession, conn_gen: int, frame: bytes):
        if conn_gen != lecture.connection_gen:
            return
        try:
            start_sample, pcm = decode_asr2_frame(frame)
        except ValueError as exc:
            await self._send_v2(lecture, {"type": "error", "code": "invalid_frame", "message": str(exc)})
            return

        if lecture.state == "saved":
            await self._send_v2(
                lecture,
                {
                    "type": "audio_ack",
                    **lecture.progress(),
                },
            )
            return

        acked = lecture.storage.acked_audio_samples
        allow_gap = start_sample > acked and any(
            g.sample_offset == acked and start_sample - acked <= g.duration_ms * SAMPLE_RATE // 1000
            for g in lecture.doc.audio_gaps
        )
        status, acked, new_pcm = lecture.storage.append_pcm(start_sample, pcm, allow_gap=allow_gap)
        if status in ("appended", "trimmed") and new_pcm:
            new_start = acked - len(new_pcm) // 2
            self._ensure_v2_workers(lecture)
            lecture.audio_queued_bytes += len(new_pcm)
            if lecture.queued_wav_end is not None:
                lecture.queued_wav_end = acked
            elif lecture.audio_queued_bytes > DRAFT_BACKLOG_BYTES:
                lecture.queued_wav_end = acked
                lecture.audio_queue.put_nowait(None)
            else:
                lecture.audio_queue.put_nowait((new_start, acked, new_pcm))
        await self._send_v2(
            lecture,
            {
                "type": "audio_ack",
                **lecture.progress(),
            },
            expected_gen=conn_gen,
        )

    async def _v2_handle_json(self, lecture: LectureSession, conn_gen: int, data: dict):
        if conn_gen != lecture.connection_gen:
            return
        action = data.get("type")

        if action == "edit":
            edit_id = str(data.get("edit_id", ""))
            base_version = int(data.get("base_version", lecture.doc.doc_version))
            ops = list(data.get("ops", []))
            async with lecture.op_lock:
                async with lecture.doc_lock:
                    rollback = lecture.doc.snapshot_for_rollback()
                    status, patch = lecture.doc.apply_client_edit(edit_id, base_version, ops)
                    if status != "duplicate":
                        try:
                            await lecture.persist_async()
                        except Exception as exc:
                            log.warning(
                                "Persist failed before edit_ack (lecture=%s, edit_id=%s): %s",
                                lecture.lecture_id, edit_id, exc,
                            )
                            lecture.doc.restore_from_rollback(rollback)
                            await self._send_v2(
                                lecture,
                                {
                                    "type": "edit_ack",
                                    "edit_id": edit_id,
                                    "status": "persist_failed",
                                    "doc_version": lecture.doc.doc_version,
                                },
                            )
                            return
                        if patch is not None:
                            self._enqueue_v2_patch(lecture, patch)
                if patch is not None and status != "duplicate":
                    await self._drain_v2_patch_outbox(lecture)
                await self._send_v2(
                    lecture,
                    {
                        "type": "edit_ack",
                        "edit_id": edit_id,
                        "status": status,
                        "doc_version": lecture.doc.doc_version,
                    },
                )
            return

        if action == "pause":
            event_id = str(data.get("event_id", ""))
            sample_offset = int(data.get("sample_offset", lecture.storage.acked_audio_samples))
            reason = str(data.get("reason", "manual"))
            replay = bool(data.get("replay", False))
            async with lecture.op_lock:
                is_dup = bool(event_id and event_id in lecture.doc.completed_event_ids)
                if not is_dup and lecture.state != "saved":
                    await self._v2_drain_pipeline(lecture, final_flush=True, final_reason="pause")
                    async with lecture.doc_lock:
                        lecture.doc.record_pause_marker(event_id, sample_offset, reason)
                    if lecture.engine is not None:
                        await lecture.engine.on_pause_boundary(sample_offset, reason)
                    lecture.audio.reset_for_pause(sample_offset)
                    lecture.cache.clear()
                    lecture.current_draft_seg_id = None
                    lecture.current_draft_text = ""
                    lecture.after_pause_marker = True
                    lecture.long_silence_fired = False
                    lecture.audio_fed_samples = max(lecture.audio_fed_samples, min(sample_offset, lecture.storage.acked_audio_samples))
                    lecture.recompute_recognized_samples()
                    lecture.state = "paused"
                    lecture.storage.flush_wav_header()
                    await self._drain_v2_patch_outbox(lecture)
                    await lecture.persist_async()
                elif not is_dup and replay:
                    async with lecture.doc_lock:
                        lecture.doc.record_pause_marker(event_id, sample_offset, reason)
                    await lecture.persist_async()

                await self._send_v2(
                    lecture,
                    {
                        "type": "event_ack",
                        "event_id": event_id,
                        "event_type": "pause",
                        "status": "duplicate" if is_dup else "applied",
                    },
                )
                snap = lecture.snapshot()
                await self._send_v2(
                    lecture,
                    {
                        "type": "paused",
                        "recording": lecture.lecture_id,
                        "event_id": event_id,
                        **snap,
                    },
                )
            return

        if action == "resume":
            event_id = str(data.get("event_id", ""))
            sample_offset = int(data.get("sample_offset", lecture.storage.acked_audio_samples))
            async with lecture.op_lock:
                async with lecture.doc_lock:
                    is_dup = not lecture.doc.record_event_id(event_id)
                if not is_dup and lecture.state != "saved":
                    lecture.audio.reset_for_pause(sample_offset)
                    lecture.cache.clear()
                    lecture.current_draft_seg_id = None
                    lecture.current_draft_text = ""
                    lecture.long_silence_fired = False
                    lecture.audio_fed_samples = max(lecture.audio_fed_samples, min(sample_offset, lecture.storage.acked_audio_samples))
                    lecture.state = "recording"
                    self._ensure_v2_workers(lecture)
                    await lecture.persist_async()
                await self._drain_v2_patch_outbox(lecture)
                await self._send_v2(
                    lecture,
                    {
                        "type": "event_ack",
                        "event_id": event_id,
                        "event_type": "resume",
                        "status": "duplicate" if is_dup else "applied",
                    },
                )
                await self._send_v2(lecture, lecture.ready_payload())
            return

        if action == "audio_gap":
            event_id = str(data.get("event_id", ""))
            sample_offset = int(data.get("sample_offset", lecture.storage.acked_audio_samples))
            duration_ms = int(data.get("duration_ms", 0))
            reason = str(data.get("reason", "interrupted"))
            async with lecture.op_lock:
                is_dup = bool(event_id and event_id in lecture.doc.completed_event_ids)
                if not is_dup:
                    if lecture.state != "saved":
                        await self._v2_drain_pipeline(lecture, final_flush=True, final_reason="gap")
                        lecture.audio.reset_for_pause(lecture.audio_fed_samples)
                        lecture.cache.clear()
                        lecture.long_silence_fired = False
                    async with lecture.doc_lock:
                        lecture.doc.record_audio_gap(event_id, sample_offset, duration_ms, reason)
                    if lecture.engine is not None:
                        await lecture.engine.on_audio_gap(sample_offset, duration_ms, reason)
                    lecture.after_audio_gap = True
                    await self._drain_v2_patch_outbox(lecture)
                    await lecture.persist_async()
                await self._send_v2(
                    lecture,
                    {
                        "type": "event_ack",
                        "event_id": event_id,
                        "event_type": "audio_gap",
                        "status": "duplicate" if is_dup else "applied",
                    },
                )
            return

        if action == "sync_request":
            await self._drain_v2_patch_outbox(lecture)
            snap = lecture.snapshot()
            await self._send_v2(lecture, {"type": "doc_snapshot", **snap})
            return

        if action in ("save", "stop"):
            final_audio_samples = int(data.get("final_audio_samples", lecture.storage.acked_audio_samples))
            force = bool(data.get("force", False))
            async with lecture.op_lock:
                await self._v2_save(lecture, final_audio_samples, force=force)

    async def _v2_save(self, lecture: LectureSession, final_audio_samples: int, *, force: bool):
        if lecture.state == "saved":
            issues = list(lecture.final_issues)
            if lecture.final_complete is None:
                issues = self._compute_save_issues(lecture, final_audio_samples, lecture.last_failed_segments)
            elif lecture.storage.acked_audio_samples < final_audio_samples and not any(
                issue.startswith("missing_audio:") for issue in issues
            ):
                issues.append(f"missing_audio:{lecture.storage.acked_audio_samples}<{final_audio_samples}")
            await self._send_v2(lecture, lecture.done_payload(issues))
            return

        if lecture.storage.acked_audio_samples < final_audio_samples and not force:
            await self._drain_v2_patch_outbox(lecture)
            issues = self._compute_save_issues(lecture, final_audio_samples, lecture.last_failed_segments)
            await self._send_v2(lecture, lecture.done_payload(issues))
            log.info("v2 保存暂缓（音频缺失）：%s (acked=%d < final=%d)",
                     lecture.lecture_id, lecture.storage.acked_audio_samples, final_audio_samples)
            return

        await self._v2_drain_pipeline(lecture, final_flush=True, final_reason="save")
        await self._replay_pending_correction_segments(lecture)
        failed = await lecture.engine.on_save_finalize() if lecture.engine is not None else []
        for start, end in getattr(lecture.engine, "verified_background", ()):
            lecture.record_silence_range(start, end)
        failed_ids = dict.fromkeys(failed)
        for seg in lecture.doc.segments:
            if seg.kind == "speech" and seg.failed:
                failed_ids[seg.id] = None
        lecture.last_failed_segments = list(failed_ids)
        lecture.recompute_recognized_samples()
        issues = self._compute_save_issues(lecture, final_audio_samples, lecture.last_failed_segments)
        await self._v2_stop_workers(lecture)
        await self._drain_v2_patch_outbox(lecture)
        lecture.storage.close()
        lecture.final_complete = not issues
        lecture.final_issues = issues
        prior_state = lecture.state
        lecture.state = "saved"
        try:
            await lecture.persist_async()
        except Exception:
            # A failed write must never produce a successful retry receipt
            # from memory. The old engine was closed by on_save_finalize.
            lecture.state = prior_state
            lecture.final_complete = None
            lecture.final_issues = []
            lecture.engine = self._build_engine(lecture)
            raise
        await self._send_v2(lecture, lecture.done_payload(issues))
        log.info("v2 会话已保存：%s (complete=%s, issues=%s)", lecture.lecture_id, not issues, issues)

    def _compute_save_issues(
        self, lecture: LectureSession, final_audio_samples: int, failed_segments: list[str]
    ) -> list[str]:
        issues: list[str] = []
        if lecture.storage.acked_audio_samples < final_audio_samples:
            issues.append(
                f"missing_audio:{lecture.storage.acked_audio_samples}<{final_audio_samples}"
            )
        if lecture.doc.audio_gaps:
            issues.append(f"audio_gaps:{len(lecture.doc.audio_gaps)}")
        if failed_segments:
            issues.append(f"failed_segments:{len(failed_segments)}")
        unprocessed = [
            s.id for s in lecture.doc.segments
            if s.kind == "speech" and s.state in ("draft", "pending_correction")
        ]
        if unprocessed:
            issues.append(f"unprocessed_segments:{len(unprocessed)}")
        conflicts = [
            s.id for s in lecture.doc.segments
            if s.kind == "speech" and s.edit_conflict
        ]
        if conflicts:
            issues.append(f"edit_conflicts:{len(conflicts)}")
        if lecture.doc.pending_edits:
            issues.append(f"pending_edits:{len(lecture.doc.pending_edits)}")
        uncovered = _compute_uncovered_samples(lecture)
        if uncovered > 0:
            issues.append(f"uncovered_audio:{uncovered}")
        return issues

    async def _v2_on_disconnect(self, lecture: LectureSession, conn_gen: int):
        """Detach the current socket. A resumed upload reopens the same WAV at its end."""
        if lecture.connection_gen != conn_gen:
            # Superseded by a newer connection — never touch active state or WAV!
            return
        lecture.websocket = None
        if lecture.state == "saved":
            # Saved state is durable and idempotent on reload. Release history,
            # engine caches and per-lecture queues once the socket is gone.
            if self.lectures.get(lecture.lecture_id) is lecture:
                del self.lectures[lecture.lecture_id]
            return
        lecture.storage.close()
        await lecture.persist_async()
        log.info("v2 客户端断开，保留可恢复状态：%s (acked=%d, recognized=%d)",
                 lecture.lecture_id, lecture.storage.acked_audio_samples, lecture.recognized_samples)

    # ==================================================================
    # Connection entry point
    # ==================================================================

    async def _history_reply(self, request: dict, paired: bool) -> str | bytes:
        # Serialize the bounded disk index, but never occupy an ASR worker or
        # the event loop while reading a class. The recording path only needs
        # to exclude a simultaneous reopen of the *same* saved document.
        async with self._history_lock:
            if self.history is None:
                fallback = None
                if RECORDINGS == ROOT / "recordings-local":
                    fallback = ROOT / "recordings"
                elif RECORDINGS == ROOT / "recordings":
                    fallback = ROOT / "recordings-local"
                self.history = HistoryStore(
                    RECORDINGS, fallback=fallback,
                    share_saved=self.config.get("paired_history_scope") == "all_saved",
                )
            scope = dict(paired=paired, active_legacy=frozenset(self._active_legacy))
            ident = request.get("lecture_id")
            if request.get("op") != "edit" or not isinstance(ident, str):
                return await asyncio.to_thread(self.history.reply, request, **scope)
            busy = ident in self.lectures
            self._editing_saved = ident
            try:
                write = asyncio.create_task(asyncio.to_thread(self.history.reply, request, busy=busy, **scope))
                try:
                    return await asyncio.shield(write)
                except asyncio.CancelledError:
                    # The worker cannot be cancelled once it has started.
                    # Keep the reopen guard until both files are committed.
                    await write
                    raise
            finally:
                self._editing_saved = None

    async def handle(self, websocket):
        query = parse_qs(urlparse(websocket.request.path).query)
        token = query.get("token", [""])[0]
        if not secrets.compare_digest(token.encode(), self.config["token"].encode()):
            await websocket.close(code=4401, reason="访问令牌错误")
            return

        try:
            sock = websocket.transport.get_extra_info("socket") if websocket.transport else None
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

        # Library sockets must not allocate audio queues, trigger model
        # reloads or prevent tuning changes for the next recording.
        session: Session | None = None
        lecture: LectureSession | None = None
        lecture_gen: int = 0
        browsing = False
        paired = query.get("scope") == ["paired"]
        remote = websocket.remote_address
        log.info("客户端已连接：%s", remote)
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    if browsing:
                        await websocket.close(code=1008, reason="历史会话连接不能上传录音")
                        return
                    if lecture is not None:
                        await self._v2_handle_binary(lecture, lecture_gen, message)
                        continue
                    if session is None or not session.started or session.finished or session.paused:
                        continue
                    session.wav.writeframesraw(message)
                    session.samples += len(message) // 2
                    session.audio_queued_bytes += len(message)
                    session.audio_queue.put_nowait(message)
                    continue

                try:
                    data = json.loads(message)
                except (ValueError, RecursionError):
                    data = None
                if not isinstance(data, dict):
                    await websocket.send(error_json("invalid", "请求格式不正确"))
                    continue
                action = data.get("type")

                if browsing or action == "history":
                    if session is not None or action != "history":
                        await websocket.send(error_json("wrong_mode", "请另开连接浏览历史会话"))
                        continue
                    if not browsing:
                        browsing = True
                        self.history_clients += 1
                    if self.config.get("history_enabled", True) is False:
                        await websocket.send(error_json("disabled", "电脑已关闭历史会话访问"))
                        continue
                    await websocket.send(await self._history_reply(data, paired))
                    continue

                if session is None:
                    if action != "start":
                        await websocket.send(error_json("not_started", "请先开始录音"))
                        continue
                    async with self.reload_lock:
                        await self.reload_tuning()
                        session = Session(audio=AudioBuffer(self.config))
                        self.clients += 1

                if lecture is not None:
                    if action == "start":
                        # Re-start on same socket (ignore if superseded).
                        if lecture_gen == lecture.connection_gen:
                            lecture, lecture_gen = await self._v2_handle_start(websocket, data)
                        continue
                    await self._v2_handle_json(lecture, lecture_gen, data)
                    continue

                if action == "start" and not session.started:
                    if data.get("protocol_version") == 2 and data.get("lecture_id"):
                        lecture, lecture_gen = await self._v2_handle_start(websocket, data)
                        continue
                    if data.get("sample_rate") != SAMPLE_RATE or data.get("channels") != 1:
                        await websocket.send(json.dumps({"type": "error", "message": "仅支持 16kHz 单声道 PCM16"}))
                        continue
                    RECORDINGS.mkdir(exist_ok=True)
                    name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
                    session.text_path = RECORDINGS / f"{name}.txt"
                    self._active_legacy.add(name)
                    session.wav = wave.open(str(RECORDINGS / f"{name}.wav"), "wb")
                    session.wav.setnchannels(1)
                    session.wav.setsampwidth(2)
                    session.wav.setframerate(SAMPLE_RATE)
                    session.compact_text = data.get("compact_text") is True
                    session.report_progress = data.get("report_progress") is True
                    session.started = True
                    if self.corrector is not None:
                        session.correction_task = asyncio.create_task(
                            self.correction_worker(websocket, session))
                    session.audio_task = asyncio.create_task(
                        self.audio_worker(websocket, session))
                    await websocket.send(json.dumps({"type": "ready"}))
                    log.info("开始录音：%s", session.text_path.stem)
                elif action == "pause":
                    await self.pause(websocket, session)
                elif action == "resume":
                    await self.resume(websocket, session, data.get("text", session.transcript))
                elif action == "save" and "text" in data:
                    await self.save(websocket, session, data["text"])
                elif action in ("stop", "save"):
                    await self.finish(websocket, session)
        except websockets.ConnectionClosed:
            pass
        except Exception as exc:
            log.exception("会话异常")
            try:
                if lecture is not None:
                    await self._send_v2_error(websocket, lecture.lecture_id, "server_error", str(exc))
                elif browsing:
                    await websocket.send(error_json("history_error", "暂时无法读取历史记录"))
                else:
                    await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
            except websockets.ConnectionClosed:
                pass
        finally:
            try:
                if lecture is not None:
                    await self._v2_on_disconnect(lecture, lecture_gen)
                elif session is not None:
                    await self.finish(websocket, session, send_done=False)
            finally:
                if session is not None:
                    if session.text_path:
                        self._active_legacy.discard(session.text_path.stem)
                    self.clients -= 1
                if browsing:
                    self.history_clients -= 1
            log.info("客户端已断开：%s", remote)

    async def health_request(self, connection, request):
        if request.path == "/health":
            model = self.corrector.model_name if isinstance(self.corrector, NativeQwenCorrector) else "Qwen3-ASR-1.7B"
            backend = self.config.get("streaming_backend", "funasr").lower()
            draft = "Sherpa-ONNX" if backend == "sherpa-onnx" else "Paraformer"
            body = json.dumps({
                "status": "ok",
                "draft": f"{draft} {self.config.get('draft_ms', 300)}ms {self.recognizer.device}",
                "streaming_backend": backend,
                "draft_threads": _draft_threads(self.config),
                "clients": self.clients,
                "history_clients": self.history_clients,
                "history_version": 1 if self.config.get("history_enabled", True) else 0,
                "corrector": "none" if self.corrector is None else f"{model} {self.corrector.device}",
                "corrector_backend": "none" if self.corrector is None else self.corrector.backend,
                "acoustic_coverage": bool(getattr(self.corrector, "acoustic", None)
                                          and getattr(self.corrector, "_verify_enabled", False)),
            }, ensure_ascii=False)
            response = connection.respond(HTTPStatus.OK, body + "\n")
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json; charset=utf-8"
            return response
        return None

    async def run(self):
        try:
            RECORDINGS.mkdir(exist_ok=True, mode=0o700)
            _install_health_filter()

            async with serve(
                self.handle,
                self.config["host"],
                self.config["port"],
                process_request=self.health_request,
                compression=None,
                max_size=1024 * 1024,
                max_queue=64,
                ping_interval=20,
                ping_timeout=30,
            ):
                log.info("服务已启动：ws://%s:%d/ws", self.config["host"], self.config["port"])
                log.info("录音与文字保存目录：%s", RECORDINGS)
                await asyncio.Future()
        finally:
            close_corrector(self.corrector)


if __name__ == "__main__":
    try:
        asyncio.run(AsrServer(load_config()).run())
    except KeyboardInterrupt:
        pass
