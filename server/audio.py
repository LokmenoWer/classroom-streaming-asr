"""Split mono PCM16 once for both streaming drafts and sentence correction."""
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


def pcm_float(pcm):
    return np.multiply(np.frombuffer(pcm, dtype="<i2"), 1 / 32768, dtype=np.float32)


class AudioBuffer:
    def __init__(self, config=None):
        settings = SEGMENT_DEFAULTS | (config or {})
        ms = settings.get("draft_ms", 300)
        self.chunk_size = DRAFT_WINDOWS[ms]
        self.stride = ms * SAMPLE_RATE * 2 // 1000
        self.minimum = settings["min_segment_seconds"]
        self.maximum = settings["max_segment_seconds"]
        self.silence = settings["silence_seconds"]
        self.threshold = settings["silence_threshold"] ** 2
        self.pcm = bytearray()
        self.quiet_frames = 0

    def feed(self, packet, final=False):
        """Yield (draft input, optional complete segment), independent of packet size."""
        end = len(self.pcm) // FRAME_BYTES * FRAME_BYTES
        self.pcm.extend(packet)
        stop = len(self.pcm) // FRAME_BYTES * FRAME_BYTES
        frames = pcm_float(memoryview(self.pcm)[end:stop]).reshape(-1, FRAME_BYTES // 2)
        for quiet in np.mean(frames * frames, axis=1) < self.threshold:
            end += FRAME_BYTES
            self.quiet_frames = self.quiet_frames + 1 if quiet else 0
            if end % self.stride == 0:
                yield bytes(memoryview(self.pcm)[end - self.stride:end]), None

            seconds = end / (2 * SAMPLE_RATE)
            if seconds >= self.maximum or self._at_pause(seconds):
                yield self._cut(end)
                end = 0
        if final and self.pcm:
            yield self._cut(len(self.pcm))

    def _at_pause(self, seconds):
        if seconds < self.minimum:
            return False
        # Prefer long pauses early, then accept shorter gaps near the hard cut.
        remaining = (self.maximum - seconds) / (self.maximum - self.minimum)
        required = min(self.silence, max(0.125, self.silence * remaining))
        return self.quiet_frames / 100 >= required

    def _cut(self, end):
        segment = bytes(memoryview(self.pcm)[:end])
        del self.pcm[:end]
        self.quiet_frames = 0
        # Flush only the unsent tail and Paraformer's lookahead. Never pad the WAV or Qwen.
        tail = segment[end - end % self.stride:]
        return tail + bytes(SAMPLE_RATE), segment
