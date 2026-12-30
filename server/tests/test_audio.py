import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio import AudioBuffer, SAMPLE_RATE


def _noise_pcm(rms, seconds, seed):
    rng = np.random.default_rng(seed)
    samples = rng.normal(0.0, rms, int(SAMPLE_RATE * seconds))
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


class AudioBufferTests(unittest.TestCase):
    def test_adaptive_pause_cut_under_elevated_background_noise(self):
        # Continuous BGM (~0.012 RMS, well above 0.006 base threshold) with
        # louder speech bursts (~0.035 RMS) and 1s pauses between bursts.
        parts = []
        for i in range(6):
            parts.append(_noise_pcm(0.035, 3.0, seed=100 + i))
            parts.append(_noise_pcm(0.012, 1.0, seed=200 + i))
        audio = b"".join(parts)

        buf = AudioBuffer()
        segments = [seg for _, seg in buf.feed(audio) if seg]
        self.assertGreaterEqual(len(segments), 1)
        first_seconds = len(segments[0]) / (2 * SAMPLE_RATE)
        self.assertGreaterEqual(first_seconds, 10.0)
        self.assertLess(first_seconds, 20.0)

    def test_constant_steady_speech_does_not_false_cut(self):
        # Constant amplitude ~0.09155 RMS (3000/32768): zero contrast between
        # noise floor and speech level, so adaptive threshold must stay below it.
        speech = np.full(SAMPLE_RATE * 25, 3000, dtype="<i2").tobytes()
        segments = [seg for _, seg in AudioBuffer().feed(speech) if seg]
        self.assertEqual(len(segments), 1)
        self.assertEqual(len(segments[0]), SAMPLE_RATE * 20 * 2)

    def test_constant_elevated_noise_does_not_false_cut(self):
        # Constant steady tone at ~0.012 RMS (2x base floor) without speech.
        t = np.arange(SAMPLE_RATE * 25) / SAMPLE_RATE
        tone = (np.sin(2 * np.pi * 440 * t) * (0.012 * np.sqrt(2)) * 32768).astype("<i2").tobytes()
        segments = [seg for _, seg in AudioBuffer().feed(tone) if seg]
        self.assertEqual(len(segments), 1)
        self.assertEqual(len(segments[0]), SAMPLE_RATE * 20 * 2)

    def test_packet_size_independence_under_adaptive_noise_floor(self):
        parts = []
        for i in range(6):
            parts.append(_noise_pcm(0.035, 3.0, seed=300 + i))
            parts.append(_noise_pcm(0.012, 1.0, seed=400 + i))
        audio = b"".join(parts) + bytes(500)

        results = []
        for size in (274, 2730, len(audio)):
            buf = AudioBuffer()
            blocks = [
                pair
                for i in range(0, len(audio), size)
                for pair in buf.feed(audio[i:i + size])
            ]
            blocks.extend(buf.feed(b"", final=True))
            segments = [seg for _, seg in blocks if seg]
            streamed = b"".join(b[:-SAMPLE_RATE] if seg else b for b, seg in blocks)
            results.append((segments, streamed, buf.emitted_samples))

        baseline_segments, baseline_streamed, baseline_emitted = results[0]
        # Verify at least one adaptive cut occurred before max_segment_seconds.
        self.assertLess(len(baseline_segments[0]) / (2 * SAMPLE_RATE), 20.0)
        for segments, streamed, emitted in results:
            self.assertEqual(segments, baseline_segments)
            self.assertEqual(streamed, audio)
            self.assertEqual(emitted, len(audio) // 2)

    def test_clean_silence_cuts_after_elevated_noise_without_drift(self):
        # After elevated noise adapts floor upward, returning to clean silence
        # must decay noise_floor back down to the configured minimum threshold.
        loud = _noise_pcm(0.035, 9.0, seed=500)
        quiet = np.full(SAMPLE_RATE, 100, dtype="<i2").tobytes()
        audio = loud + quiet

        buf = AudioBuffer()
        segments = [seg for _, seg in buf.feed(audio) if seg]
        self.assertEqual(len(segments), 1)
        self.assertEqual(len(segments[0]), len(audio))
        self.assertLessEqual(buf.noise_floor, buf.threshold)

    def test_equal_and_inverted_min_max_segment_seconds_no_zero_division(self):
        audio = np.full(SAMPLE_RATE * 2, 100, dtype="<i2").tobytes()
        for minimum, maximum in ((0.5, 0.5), (1.0, 0.5)):
            buf = AudioBuffer(
                {"min_segment_seconds": minimum, "max_segment_seconds": maximum, "silence_seconds": 0.1}
            )
            buf.quiet_frames = 20
            # Direct call must never raise ZeroDivisionError.
            self.assertTrue(buf._at_pause(minimum))
            buf.quiet_frames = 0
            self.assertFalse(buf._at_pause(minimum))

            # Full feed must also succeed cleanly.
            segments = [seg for _, seg in buf.feed(audio, final=True) if seg]
            self.assertGreaterEqual(len(segments), 1)
            self.assertEqual(b"".join(segments), audio)

    def test_loud_speech_followed_by_moderate_speech_does_not_overshoot_or_cut(self):
        # 12s loud continuous speech (-18 dBFS ~= 0.126 RMS) followed by
        # 6s moderate speech (-34 dBFS ~= 0.020 RMS).
        loud = _noise_pcm(10 ** (-18 / 20), 12.0, seed=600)
        moderate = _noise_pcm(10 ** (-34 / 20), 6.0, seed=601)

        buf = AudioBuffer()
        loud_segments = [seg for _, seg in buf.feed(loud) if seg]
        self.assertEqual(loud_segments, [])
        self.assertLess(buf.noise_floor ** 0.5, 0.008)

        mod_segments = [seg for _, seg in buf.feed(moderate) if seg]
        self.assertEqual(mod_segments, [])
        self.assertLessEqual(buf.noise_floor ** 0.5, 0.020)

        final_segments = [seg for _, seg in buf.feed(b"", final=True) if seg]
        self.assertEqual(len(final_segments), 1)
        self.assertEqual(len(final_segments[0]), len(loud) + len(moderate))

    def test_continuous_quiet_persists_across_cuts_and_resets_on_speech_or_pause(self):
        # 20s pure silence triggers a cut at 10s (and 20s), yet continuous_quiet_frames
        # must NEVER reset inside _cut().
        silence_12s = bytes(SAMPLE_RATE * 12 * 2)
        buf = AudioBuffer({"long_silence_seconds": 15.0})
        cuts = []
        for _, seg in buf.feed(silence_12s):
            if seg is not None:
                cuts.append(buf.last_cut_info)

        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].sample_start, 0)
        self.assertEqual(cuts[0].sample_end, SAMPLE_RATE * 10)
        self.assertEqual(cuts[0].cut_reason, "silence")
        self.assertFalse(cuts[0].had_speech)
        self.assertEqual(cuts[0].speech_ratio, 0.0)
        self.assertGreaterEqual(cuts[0].trailing_silence_sec, 0.65)
        self.assertAlmostEqual(buf.continuous_quiet_seconds, 12.0, places=2)
        self.assertEqual(buf.long_silence_seconds, 15.0)

        # Feed 4 more seconds of silence -> crosses 15s threshold continuously.
        for _, seg in buf.feed(bytes(SAMPLE_RATE * 4 * 2)):
            if seg is not None:
                cuts.append(buf.last_cut_info)
        self.assertAlmostEqual(buf.continuous_quiet_seconds, 16.0, places=2)

        # Real speech frame resets continuous_quiet_frames.
        speech = _noise_pcm(0.05, 0.5, seed=700)
        list(buf.feed(speech))
        self.assertEqual(buf.continuous_quiet_frames, 0)
        self.assertEqual(buf.continuous_quiet_seconds, 0.0)

        # Feed silence then reset_for_pause aligns cursors and clears quiet counters.
        list(buf.feed(bytes(SAMPLE_RATE * 2 * 2)))
        self.assertGreater(buf.continuous_quiet_frames, 0)
        target_offset = SAMPLE_RATE * 25
        buf.reset_for_pause(sample_offset=target_offset)
        self.assertEqual(buf.continuous_quiet_frames, 0)
        self.assertEqual(buf.quiet_frames, 0)
        self.assertEqual(buf.segment_start_sample, target_offset)
        self.assertEqual(buf.total_samples, target_offset)
        self.assertEqual(buf.emitted_samples, target_offset)
        self.assertEqual(len(buf.pcm), 0)

    def test_cut_info_reasons_start_sample_and_speech_ratio(self):
        start_offset = SAMPLE_RATE * 5
        # Constant loud speech for 21s -> hard max_duration cut at 20s.
        speech_21s = _noise_pcm(0.08, 21.0, seed=701)
        buf = AudioBuffer(start_sample=start_offset)
        cuts = []
        for _, seg in buf.feed(speech_21s):
            if seg is not None:
                cuts.append(buf.last_cut_info)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].cut_reason, "max_duration")
        self.assertEqual(cuts[0].sample_start, start_offset)
        self.assertEqual(cuts[0].sample_end, start_offset + SAMPLE_RATE * 20)
        self.assertTrue(cuts[0].had_speech)
        self.assertGreater(cuts[0].speech_ratio, 0.9)

        # Final flush with custom final_reason="pause".
        tail_cuts = []
        for _, seg in buf.feed(b"", final=True, final_reason="pause"):
            if seg is not None:
                tail_cuts.append(buf.last_cut_info)
        self.assertEqual(len(tail_cuts), 1)
        self.assertEqual(tail_cuts[0].cut_reason, "pause")
        self.assertEqual(tail_cuts[0].sample_start, start_offset + SAMPLE_RATE * 20)
        self.assertEqual(tail_cuts[0].sample_end, start_offset + SAMPLE_RATE * 21)

    def test_start_sample_default_zero_and_segment_defaults_unchanged(self):
        from audio import SEGMENT_DEFAULTS
        self.assertEqual(
            set(SEGMENT_DEFAULTS.keys()),
            {"min_segment_seconds", "max_segment_seconds", "silence_seconds", "silence_threshold"},
        )
        buf = AudioBuffer()
        self.assertEqual(buf.segment_start_sample, 0)
        self.assertEqual(buf.total_samples, 0)
        self.assertEqual(buf.emitted_samples, 0)


if __name__ == "__main__":
    unittest.main()
