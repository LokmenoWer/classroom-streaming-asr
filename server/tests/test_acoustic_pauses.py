"""Nonverbal controls and synthetic text-only examples for quiet spoken fillers."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_disputes as review
from acoustic_timeline import Peak, Reading, Rival
from audio import SAMPLE_RATE
from semantic import normalize_words_with_offsets


def pulse(seconds=.3):
    t = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    voice = np.sin(2 * np.pi * (150 * t + 40 * t * t))
    return (voice * .012 * np.hanning(t.size)).astype('f')


class PauseTests(unittest.TestCase):
    def test_quiet_periodic_event_must_also_change_in_time(self):
        t = np.arange(4800) / SAMPLE_RATE
        periodic = np.sin(2 * np.pi * 125 * t)
        noise = np.random.default_rng(331).standard_normal(len(t))
        self.assertTrue(review._brief_vowel(pulse()))
        for audio in (t * 0, periodic, noise * .08, noise * np.hanning(t.size),
                      pulse(.12), pulse(.7), pulse() * .001):
            self.assertFalse(review._brief_vowel(audio))

    def test_an_isolated_periodic_edge_is_too_short(self):
        voice = pulse(.06)
        blank = np.zeros(4000, dtype='f')
        for pieces in ((voice, blank), (blank, voice)):
            self.assertFalse(review._brief_vowel(np.concatenate(pieces)))

    def test_require_finite_samples_and_leave_them_unchanged(self):
        for bad in (np.nan, np.inf, -np.inf):
            signal = pulse()
            signal[700] = bad
            signal.flags.writeable = False
            self.assertFalse(review._brief_vowel(signal))
        valid = pulse()
        valid.flags.writeable = False
        self.assertTrue(review._brief_vowel(valid))

    def setUp(self):
        self.left = "同学们都看清楚了吗"
        self.right = "现在我们开始计算"
        self.words = self.left + self.right
        i = self.i = len(self.left)
        events = tuple(Peak(c, 3 * j + (7 if j >= i else 0), -.1, 2.)
                       for j, c in enumerate(self.words))
        self.mid = events[i - 1].frame + 5
        self.rival = Rival("啊", self.mid, -1.)
        self.track = Reading(events[-1].frame + 4, events, (self.rival,))
        self.audio = np.zeros(self.track.frames * 960, dtype='f')
        left = (self.mid * 2 - 5 + 2) * 480
        self.audio[left:left + 4800] = pulse()
        self.yes = self.left[-2:] + "啊" + self.right[:2]
        self.no = self.left[-2:] + self.right[:2]

    def assess(self, separator="？", result=None, *, bypass=None, second=None, gap=4.):
        text = self.left + separator + self.right
        words, pos = normalize_words_with_offsets(text)
        self.confirm = Mock(return_value=second or self.track)
        offers = [(self.i, 2, "啊", gap)]
        with patch.object(review, "read_clips", return_value=(
            [self.yes, self.no] * 4 if result is None else result
        )) as reader:
            final = review._restore_syllable(
                SimpleNamespace(audio=self.audio), text, words, pos,
                offers, bypass or self.track, self.confirm, "",
            )
        self.read = reader
        return final

    def test_preserve_punctuation_and_only_insert_once(self):
        for p in ("？", "。", "，", ""):
            self.assertEqual(self.assess(p), self.left + p + "啊" + ("，" if p else "") + self.right)
            self.read.assert_called_once()
            self.confirm.assert_called_once()

    def test_no_filler_across_spaces_quotes_or_two_punctuation_marks(self):
        for p in ('”', '？“', ' ', '\n', '……'):
            self.assertEqual(self.assess(p), self.left + p + self.right)
            self.confirm.assert_not_called()
            self.read.assert_not_called()

    def test_needs_each_intact_and_ablated_read(self):
        for bad in ([self.yes, self.no] * 3, [self.yes, self.no] * 3 + [self.no, self.no],
                    [self.yes, self.no] * 3 + [self.yes, self.yes],
                    [self.yes, self.no] * 3 + [self.yes, "旁白"],
                    ["吗啊现", self.no] * 4):
            self.assertEqual(self.assess(result=bad), self.left + "？" + self.right)
            self.read.assert_called_once()

    def test_never_treat_a_blank_near_an_anchor_as_a_separate_pause(self):
        for offset in (-4, 4):
            changed = self.track._replace(rivals=(self.rival._replace(frame=self.mid + offset),))
            self.assertEqual(self.assess(bypass=changed), self.left + "？" + self.right)
            self.confirm.assert_not_called()
        self.assertEqual(self.assess(gap=5.1), self.left + "？" + self.right)
        self.confirm.assert_not_called()

    def test_must_also_match_the_other_recording_speed_and_actual_audio(self):
        missing = self.track._replace(rivals=())
        self.assertEqual(self.assess(second=missing), self.left + "？" + self.right)
        self.read.assert_not_called()
        self.audio.fill(0.)
        self.assertEqual(self.assess(), self.left + "？" + self.right)
        self.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
