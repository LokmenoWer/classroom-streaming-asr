"""Do not infer a question solely from the words that follow a cut."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_onset as onset
from acoustic_timeline import Peak, Reading
from audio import SAMPLE_RATE


class OnsetTests(unittest.TestCase):
    def setUp(self):
        self.original = "不是化学课啊，我们看看。"
        self.question = "是" + self.original
        self.controls = ["是不是化学课啊？我们", "不是化学课啊，我们"] * 4
        self.tokens = ["不是", "化学", "课", "啊", "，", "大家"]
        self.choices = [(t, t, .25) for t in self.tokens]
        self.choices[0] = ("不是", "是不是", 1.5)
        self.track = Reading(229, tuple(
            Peak(c, 3 * j, -1 if j == 0 else -.1, 2.) for j, c in enumerate(self.original[:6])
        ))
        times = np.arange(4 * SAMPLE_RATE) / SAMPLE_RATE
        audio = np.where(times < .05, .025 * np.sin(times * 3200 * np.pi * 2),
                         .16 * np.sin(times * 300 * np.pi * 2)).astype("f")
        self.window = SimpleNamespace(audio=audio, tokenizer=SimpleNamespace(decode="".join),
                                      context="术语")

    def read(self, *, controls=None, track=None, draft=None, text=None):
        with patch.object(onset, "read_clips", return_value=self.controls if controls is None else controls):
            return onset.restore_onset(
                self.window, text or self.original, self.tokens, self.choices,
                draft or self.original, track or self.track,
            )

    def test_audio_support_across_all_views_and_changes_elsewhere(self):
        before = self.window.audio.copy()
        self.assertEqual(self.read(), self.question)
        np.testing.assert_array_equal(before, self.window.audio)
        self.assertEqual(self.read(controls=[]), self.original)
        for j in range(8):
            with self.subTest(index=j):
                controls = self.controls.copy()
                controls[j] = controls[j ^ 1]
                self.assertEqual(self.read(controls=controls), self.original)
        self.assertEqual(self.read(controls=[s.replace("？", "，") for s in self.controls]), self.original)

    def test_no_promotion_from_echo_resegmentation_or_unsupported_rival(self):
        self.assertEqual(self.read(draft="不是原来的课"), self.original)
        self.assertEqual(self.read(text="不，是化学课。"), "不，是化学课。")
        self.window.context = "是不是"
        self.assertEqual(self.read(), self.original)
        self.window.context = ""
        for alt in (("是", "是不是", .5), ("不是", "就是", .5),
                    ("不是", "是不是", 6), ("不是", "是不是", float("nan"))):
            self.choices[0] = alt
            self.assertEqual(self.read(), self.original)

    def test_peak_must_be_at_first_frame_and_uncertain(self):
        peak = self.track.peaks[0]
        for first in (peak._replace(frame=1), peak._replace(logp=-.1),
                      peak._replace(margin=float("nan")), peak._replace(logp=-3)):
            track = self.track._replace(peaks=(first,) + self.track.peaks[1:])
            self.assertEqual(self.read(track=track), self.original)

    def test_missing_fricative_and_constant_high_sound_are_rejected(self):
        self.assertTrue(onset._friction(self.window.audio))
        self.assertFalse(onset._friction(np.ones(4 * SAMPLE_RATE)))
        self.assertFalse(onset._friction(self.window.audio[:30]))
        self.assertFalse(onset._friction(np.tile(self.window.audio[:640], 4)))
        self.window.audio[:800] = 0.
        self.assertEqual(self.read(), self.original)
