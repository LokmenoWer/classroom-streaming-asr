"""Split mono PCM16 once for both streaming drafts and sentence correction."""
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
FRAME_BYTES = SAMPLE_RATE * 2 // 100  # 10 ms
DRAFT_WINDOWS = {300: [0, 5, 3], 360: [0, 6, 3], 480: [0, 8, 4]}
SEGMENT_DEFAULTS = {
    "min_segment_seconds": 10.0,
    "max_segment_seconds": 20.0,
    "silence_seconds": 0.65,
    "silence_threshold": 0.006,
}


@dataclass(frozen=True)
class SegmentCutInfo:
    sample_start: int
    sample_end: int
    cut_reason: str
    trailing_silence_sec: float
    had_speech: bool
    speech_ratio: float


@dataclass(frozen=True)
class AudioReview:
    """Independent evidence, never a replacement transcript on its own."""
    non_speech: bool = False
    words: str = ""


def quiet_split(pcm: bytes) -> int | None:
    """Byte offset inside a quiet 100 ms valley in the middle third."""
    if len(pcm) < 6 * SAMPLE_RATE * 2:
        return None
    frames = pcm_float(pcm[:len(pcm) // FRAME_BYTES * FRAME_BYTES]).reshape(-1, FRAME_BYTES // 2)
    energy = np.mean(frames * frames, axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(energy, 10)
    lo, hi = len(energy) // 3, 2 * len(energy) // 3
    peaks = windows[lo:hi].max(axis=1)
    index = int(peaks.argmin())
    if peaks[index] >= np.percentile(energy, 85) * .1:
        return None
    return (lo + index + 5) * FRAME_BYTES


def pcm_float(pcm):
    return np.multiply(np.frombuffer(pcm, dtype="<i2"), 1 / 32768, dtype=np.float32)


def pcm_has_speech(pcm: bytes, threshold_squared: float) -> bool:
    """Recover speech evidence in 10 ms frames when a cut lost its VAD state."""
    end = len(pcm) // FRAME_BYTES * FRAME_BYTES
    if end:
        frames = pcm_float(memoryview(pcm)[:end]).reshape(-1, FRAME_BYTES // 2)
        if np.any(np.mean(frames * frames, axis=1) >= threshold_squared):
            return True
    tail = pcm_float(memoryview(pcm)[end:])
    return bool(tail.size and np.mean(tail * tail) >= threshold_squared)


class AudioBuffer:
    def __init__(self, config=None, start_sample: int = 0):
        settings = SEGMENT_DEFAULTS | (config or {})
        ms = settings.get("draft_ms", 300)
        self.chunk_size = DRAFT_WINDOWS[ms]
        self.stride = ms * SAMPLE_RATE * 2 // 1000
        self.minimum = settings["min_segment_seconds"]
        self.maximum = settings["max_segment_seconds"]
        self.silence = settings["silence_seconds"]
        self.long_silence_seconds = float(settings.get("long_silence_seconds", 15.0))
        self.threshold = settings["silence_threshold"] ** 2
        self.pcm = bytearray()
        self.quiet_frames = 0
        self.continuous_quiet_frames = 0
        self.noise_floor = self.threshold
        self.speech_level = self.threshold
        self.emitted_samples = int(start_sample)
        self.segment_start_sample = int(start_sample)
        self.total_samples = int(start_sample)
        self.last_cut_info: SegmentCutInfo | None = None
        self._segment_frames = 0
        self._segment_speech_frames = 0

    @property
    def continuous_quiet_seconds(self) -> float:
        return self.continuous_quiet_frames / 100.0

    def reset_for_pause(self, sample_offset: int | None = None):
        self.pcm.clear()
        self.quiet_frames = 0
        self.continuous_quiet_frames = 0
        self._segment_frames = 0
        self._segment_speech_frames = 0
        self.last_cut_info = None
        cursor = int(sample_offset) if sample_offset is not None else max(
            self.total_samples, self.segment_start_sample
        )
        self.segment_start_sample = cursor
        self.total_samples = cursor
        self.emitted_samples = cursor

    def feed(self, packet, final=False, final_reason="finalize"):
        """Yield (draft input, optional complete segment), independent of packet size."""
        end = len(self.pcm) // FRAME_BYTES * FRAME_BYTES
        self.pcm.extend(packet)
        stop = len(self.pcm) // FRAME_BYTES * FRAME_BYTES
        frames = pcm_float(memoryview(self.pcm)[end:stop]).reshape(-1, FRAME_BYTES // 2)
        base_rms = self.threshold ** 0.5
        max_floor_rms = max(base_rms, 0.020)
        noise_rms = self.noise_floor ** 0.5
        speech_rms = self.speech_level ** 0.5
        for energy in np.mean(frames * frames, axis=1):
            value = float(energy)
            rms = value ** 0.5
            # Track running noise floor and speech level in RMS domain per 10 ms
            # frame so loud peaks cannot dominate the floor and cuts remain
            # strictly independent of WebSocket packet size.
            if rms > speech_rms:
                speech_rms += (rms - speech_rms) * 0.10
            else:
                speech_rms += (rms - speech_rms) * 0.002
            if rms < noise_rms:
                noise_rms += (rms - noise_rms) * 0.05
            elif rms < speech_rms * 0.80:
                noise_rms = min(max_floor_rms, noise_rms + (min(rms, max_floor_rms) - noise_rms) * 0.001)
            if noise_rms <= base_rms * 1.2:
                effective_threshold = self.threshold
            else:
                eff_rms = max(base_rms, min(noise_rms * 2.0, speech_rms * 0.70, max_floor_rms))
                effective_threshold = eff_rms * eff_rms
            self.noise_floor = noise_rms * noise_rms
            self.speech_level = speech_rms * speech_rms
            quiet = value < effective_threshold
            end += FRAME_BYTES
            self.total_samples += FRAME_BYTES // 2
            self._segment_frames += 1
            if quiet:
                self.quiet_frames += 1
                self.continuous_quiet_frames += 1
            else:
                self.quiet_frames = 0
                self.continuous_quiet_frames = 0
                self._segment_speech_frames += 1
            if end % self.stride == 0:
                self.emitted_samples += self.stride // 2
                yield bytes(memoryview(self.pcm)[end - self.stride:end]), None

            seconds = end / (2 * SAMPLE_RATE)
            at_pause = self._at_pause(seconds)
            if seconds >= self.maximum or at_pause:
                reason = "silence" if at_pause else "max_duration"
                yield self._cut(end, reason)
                end = 0
        if final and self.pcm:
            yield self._cut(len(self.pcm), final_reason)

    def _at_pause(self, seconds):
        if seconds < self.minimum:
            return False
        # Prefer long pauses early, then accept shorter gaps near the hard cut.
        span = self.maximum - self.minimum
        if span <= 0:
            required = min(self.silence, 0.125)
        else:
            remaining = (self.maximum - seconds) / span
            required = min(self.silence, max(0.125, self.silence * remaining))
        return self.quiet_frames / 100 >= required

    def _cut(self, end, reason="silence"):
        segment = bytes(memoryview(self.pcm)[:end])
        del self.pcm[:end]
        trailing_silence_sec = self.quiet_frames / 100.0
        had_speech = self._segment_speech_frames > 0
        speech_ratio = (
            self._segment_speech_frames / self._segment_frames
            if self._segment_frames > 0
            else 0.0
        )
        sample_start = self.segment_start_sample
        sample_end = sample_start + len(segment) // 2
        self.segment_start_sample = sample_end
        if sample_end > self.total_samples:
            self.total_samples = sample_end
        self.last_cut_info = SegmentCutInfo(
            sample_start=sample_start,
            sample_end=sample_end,
            cut_reason=reason,
            trailing_silence_sec=trailing_silence_sec,
            had_speech=had_speech,
            speech_ratio=speech_ratio,
        )
        self.quiet_frames = 0
        self._segment_frames = 0
        self._segment_speech_frames = 0
        # NOTE: Do NOT reset self.continuous_quiet_frames in _cut().
        # Flush only the unsent tail and Paraformer's lookahead. Never pad the WAV or Qwen.
        tail = segment[end - end % self.stride:]
        self.emitted_samples += len(tail) // 2
        return tail + bytes(SAMPLE_RATE), segment
