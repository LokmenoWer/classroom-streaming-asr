"""A CTC alternative can request a check. Only independent audio can authorize a word."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_disputes as disputes
from acoustic_reader import _rivals, _read_peaks
from acoustic_timeline import Peak, Reading, Rival, _weak_syllables
from audio import SAMPLE_RATE

try:
    import torch
except ImportError:
    torch = None


class BlankRivalTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_keep_only_close_single_characters_on_blank_frames(self):
        scores = torch.tensor([
            [0., 7., 4., 0., 1.], [8., 0., 6.5, 1., 1.], [8., 0., 6., 1., 1.],
            [8., 0., 7., 7.8, 1.], [8., 0., 7., 1., 7.5], [2., 8., 0., 0., 0.],
        ])
        source = scores.clone()

        def decode(row):
            return ["", "音", "节", "<|event|>", "ap"][row[0]]

        track = _read_peaks(scores, 0, decode)
        self.assertEqual(track.words, "音音")
        self.assertEqual(_rivals(scores, 0, decode), (Rival("节", 1, -1.5),))
        self.assertEqual(_rivals(scores, 1, decode), ())
        self.assertEqual(_rivals(scores[:, :1], 0, decode), ())
        self.assertEqual(_rivals(scores[:0], 0, decode), ())
        self.assertTrue(torch.equal(scores, source))

    def setUp(self):
        self.words = "我们今天讨论的问题需要仔细分析"
        self.i = self.words.index("仔")
        self.offsets = list(range(len(self.words)))
        self.rivals = [(self.i, 1, "再", 1.5)]
        n = len(self.words)
        peaks = tuple(Peak(c, 4 * i + 2, -.2, 2.) for i, c in enumerate(self.words))
        self.soft = Rival("再", self.i * 4, -.75)
        self.track = Reading(4 * n, peaks, (self.soft,))
        spoken = Peak("再", self.soft.frame, -.1, 2.5)
        self.alternate = Reading(4 * n, peaks[:self.i] + (spoken,) + peaks[self.i:])
        t = np.arange(4 * n * 960, dtype="f") / SAMPLE_RATE
        self.window = SimpleNamespace(audio=np.sin(t * 952) / 5)
        self.yes, self.no = "问题需要再仔细分析", "问题需要仔细分析"

    def apply(self, voices, track=None, second=None, choices=None):
        self.check = Mock(return_value=self.alternate if second is None else second)
        with patch.object(disputes, "read_clips", return_value=voices) as call:
            result = disputes._restore_syllable(
                self.window, self.words, self.words, self.offsets,
                self.rivals if choices is None else choices, track or self.track, self.check, "",
            )
        self.read = call
        return result

    def test_requires_the_position_to_disappear_not_every_occurrence_of_the_character(self):
        pairs = [self.yes, self.no + "再讨论"] * 3 + [self.no, self.no]
        self.assertEqual(self.apply(pairs), self.words.replace("需要", "需要再"))
        self.read.assert_called_once()
        self.assertEqual(self.apply(pairs, second=self.track,
                                    choices=[(self.i - 2, 2, "需要再", 1.0)]),
                         self.words.replace("需要", "需要再"))
        self.assertEqual(self.track.words, self.words)

    def test_unstable_read_competing_syllable_and_failed_controls_abstain(self):
        for answers in (
            [self.yes, self.no] * 2 + [self.no, self.no] * 2,
            [self.yes, self.no] * 3 + [self.yes, self.yes],
            [self.yes, "听不清"] * 4,
            ["要再仔", self.no] * 4,
        ):
            with self.subTest(answers=answers):
                self.assertEqual(self.apply(answers), self.words)
                self.read.assert_called_once()
        nearby = self.track._replace(rivals=(self.soft, self.soft._replace(symbol="来")))
        self.assertEqual(self.apply([], track=nearby), self.words)
        self.check.assert_not_called()
        self.assertEqual(self.apply([], choices=[]), self.words)
        self.check.assert_not_called()

    def test_both_anchors_and_timestamps_required_on_a_second_clock(self):
        shifted = tuple(p._replace(frame=p.frame + 4) for p in self.alternate.peaks)
        changed = list(self.alternate.peaks)
        changed[self.i + 1] = changed[self.i + 1]._replace(symbol="清")
        for second in (Reading(0, ()), self.alternate._replace(peaks=shifted),
                       self.alternate._replace(peaks=tuple(changed)),
                       self.track._replace(rivals=())):
            self.assertEqual(self.apply([], second=second), self.words)
            self.read.assert_not_called()

    def test_silence_separators_protected_words_and_unsupported_extensions(self):
        self.window.audio.fill(0)
        self.assertEqual(self.apply([]), self.words)
        self.read.assert_not_called()
        self.offsets[self.i] += 1
        self.assertEqual(self.apply([]), self.words)
        self.check.assert_not_called()
        for word in ("不", "两", "第", "啊", "不必", "A"):
            tr = self.track._replace(rivals=(self.soft._replace(symbol=word),))
            self.assertEqual(list(_weak_syllables(
                self.words, tr, [(self.i, 1, word, 0.)], "",
            )), [])
        for choices, protected in ((self.rivals, "再分析"), ([(self.i, 1, "再", 4.)], "")):
            self.assertEqual(list(_weak_syllables(self.words, self.track, choices, protected)), [])


if __name__ == "__main__":
    unittest.main()
