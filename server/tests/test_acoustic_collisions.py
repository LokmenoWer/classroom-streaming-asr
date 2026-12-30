"""Guard a draft that heard a vowel instead of the next syllable."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_pauses as pauses
from acoustic_timeline import Peak, Reading, Rival
from audio import SAMPLE_RATE
from semantic import normalize_words_with_offsets


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.text = "实验啊结果啊数据啊包括物理、化学检测"
        self.words, self.pos = normalize_words_with_offsets(self.text)
        self.draft = self.words.replace("理化", "理啊")
        self.at = self.words.index("化")
        self.rivals = [(self.at, 0, "啊", 3.5)]
        self.track = self.frame_track(5)
        self.audio = np.zeros(12 * SAMPLE_RATE, dtype="f")
        self.expected = self.text.replace("理、", "理啊、")

    def frame_track(self, gap):
        i = self.at
        peaks = tuple(Peak(c, 3 * j + (gap - 3 if j >= i else 0) + 18, -.1, 3.)
                      for j, c in enumerate(self.words))
        rival = Rival("啊", peaks[i - 1].frame + gap // 2, -.3)
        return Reading(200, peaks, (rival,))

    def recover(self, *, draft=None, other=None, lines=None, context="", voiced=True):
        confirm = Mock(return_value=other or self.track)
        window = SimpleNamespace(audio=self.audio)
        with (patch.object(pauses, "_brief_vowel", return_value=voiced),
              patch.object(pauses, "read_clips", return_value=lines) as self.read):
            return pauses.restore_collision(
                window, self.text, self.words, self.pos, self.rivals, draft or self.draft,
                self.track, confirm, context,
            )

    def test_compact_must_be_the_direct_alternative(self):
        self.assertEqual(self.recover(), self.expected)
        self.read.assert_not_called()
        self.assertEqual(self.recover(voiced=False), self.text)
        for alt in ([], [(self.at, 0, "呀", .5)], [(self.at, 0, "啊", 5)],
                    [(self.at - 1, 1, "啊", .5)], [(self.at, 0, "啊", float("nan"))]):
            self.rivals = alt
            self.assertEqual(self.recover(), self.text)

    def test_only_a_unique_one_character_draft_collision(self):
        for value in (self.draft * 2, self.words, self.words.replace("理化", "理啊化"),
                      self.draft.replace("啊学", "啊教"), self.draft.replace("物理", "物品")):
            self.assertEqual(self.recover(draft=value), self.text)
        self.assertEqual(self.recover(context="物理化学"), self.text)

    def test_both_times_and_repeated_vowels_are_required(self):
        t = self.track
        candidate = t.rivals[0]
        self.assertEqual(self.recover(other=t._replace(rivals=())), self.text)
        for bad in (candidate._replace(symbol="嗯"), candidate._replace(margin=-2),
                    candidate._replace(margin=float("nan")), candidate._replace(frame=100)):
            self.assertEqual(self.recover(other=t._replace(rivals=(bad,))), self.text)
        self.track = t._replace(rivals=(candidate, candidate._replace(symbol="嗯")))
        self.assertEqual(self.recover(), self.text)
        p = t.peaks
        self.track = t._replace(peaks=p[:2] + (p[2]._replace(logp=-1.),) + p[3:])
        self.assertEqual(self.recover(), self.text)

    def test_longer_intervals_need_the_whole_phrase_and_negative_controls(self):
        self.track = self.frame_track(10)
        self.rivals = []
        good, plain = "物理啊化学", "物理化学"
        lines = [good, plain, plain, plain] * 2
        self.assertEqual(self.recover(lines=lines), self.expected)
        for i in (0, 1, 3, 4, 5, 7):
            wrong = lines.copy()
            wrong[i] = good if i % 2 else "理啊化"
            self.assertEqual(self.recover(lines=wrong), self.text)
        self.assertEqual(self.recover(lines=[]), self.text)

    def test_short_tones_and_transients_cannot_pass(self):
        t = np.arange(2400) / SAMPLE_RATE
        rng = np.random.default_rng(42)
        for freq in (100., 149., 192., 260., 312.25, 700.1):
            x = .02 * np.sin(2 * np.pi * t * freq)
            self.assertFalse(pauses._brief_vowel(x, compact=True))
        for y in (t * 0, rng.standard_normal(len(t)), np.full_like(t, np.nan), np.eye(1, len(t))[0]):
            self.assertFalse(pauses._brief_vowel(y, compact=True))
