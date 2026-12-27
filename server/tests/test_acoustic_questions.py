"""Two independent time axes and paired waveforms for an interrogative ending."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_questions as questions
from acoustic_timeline import Peak, Reading
from audio import SAMPLE_RATE


def timeline(words="作业看清楚没有下面", start=86):
    peaks = tuple(Peak(c, start + i * 3 + (10 if i >= 2 else 0), -.1, 3.)
                  for i, c in enumerate(words))
    return Reading(234, peaks)


class QuestionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(245)
        self.window = SimpleNamespace(audio=rng.standard_normal(14 * SAMPLE_RATE).astype("f"),
                                      tokenizer=SimpleNamespace(decode="".join), context="")
        self.explicit = "再看作业。看清了吗？下面开始。"
        self.goal = "再看作业。看清楚没有？下面开始。"
        self.original = self.explicit
        self.positive = [
            "作业。看清楚没有？", "作业。看清楚。", "作业，看清楚没有？", "作业。看清楚。",
            "作业，看清楚没有？下面开始。", "作业，看清楚，下面开始。", "看清楚没有？下面", "看清楚？下面",
        ]
        self.first = timeline()
        self.second = timeline(start=87)

    def recover(self, text=None, delta=.25, alt="清楚", lines=None, tag=b"v"):
        tokens = list(self.original)
        choices = [(x, alt, delta) if x == "清" else (x, x, 2.) for x in tokens]
        self.confirm = Mock(return_value=self.second)
        with (patch.object(questions, "read_clips", return_value=self.positive if lines is None else lines)
              as self.read, patch.object(questions, "_tag", return_value=tag)):
            return questions.restore_question(
                self.window, text or self.original, tokens, choices, self.first, self.confirm,
            )

    def test_full_phrase_from_original_audio_only(self):
        x = self.window.audio.copy()
        self.assertEqual(self.recover(), self.goal)
        self.confirm.assert_called_once()
        clips, count = self.read.call_args.args[1:]
        self.assertEqual(count, 16)
        self.assertTrue(self.read.call_args.kwargs["punctuated"])
        self.assertEqual(len(clips), 8)
        self.assertTrue(all(y.shape == (76800,) for y in clips))
        for original, masked in zip(clips[::2], clips[1::2]):
            self.assertFalse(np.array_equal(original, masked))
        np.testing.assert_array_equal(self.window.audio, x)

    def test_strong_direct_runner_is_required_for_word_change(self):
        for kwargs in ({"delta": .75}, {"delta": float("nan")}, {"alt": "没有"}, {"alt": "清零"},
                       {"tag": b"n"}, {"alt": "清负"}, {"alt": "清空"}):
            self.assertEqual(self.recover(**kwargs), self.original)
            self.read.assert_not_called()

    def test_contracting_a_bare_predicate_is_not_enough(self):
        self.original = "再看作业。看清楚，下面开始。"
        self.first = self.second = timeline("作业看清没有下面")
        self.assertEqual(self.recover(), self.goal)
        for index in (4, 6, 7):
            lines = self.positive.copy()
            lines[index] = lines[index].replace("？", "，")
            self.assertEqual(self.recover(lines=lines), self.original)

    def test_no_cropped_only_question_or_copy_from_masked_speech(self):
        for index in (0, 2, 1, 3, 5, 7):
            lines = self.positive.copy()
            lines[index] = self.positive[index ^ 1]
            self.assertEqual(self.recover(lines=lines), self.original)
        self.assertEqual(self.recover(lines=self.positive[:4] * 2), self.original)
        self.assertEqual(self.recover(lines=[]), self.original)

    def test_misaligned_weak_repeated_and_missing_peaks(self):
        t = self.first
        for alternate in (None, t._replace(frames=0), timeline(start=92), timeline("作业看清楚没有现在"),
                          timeline("作业看清楚没有下面没有下面"), timeline("作业看清楚了吧下面")):
            self.second = alternate
            self.assertEqual(self.recover(), self.original)
            self.read.assert_not_called()
        self.second = t
        for invalid in ({"frame": -1}, {"frame": 0}, {"margin": float("nan")}, {"logp": -3}):
            peaks = list(t.peaks)
            peaks[-4] = peaks[-4]._replace(**invalid)
            self.first = t._replace(peaks=tuple(peaks))
            self.assertEqual(self.recover(), self.original)
            self.confirm.assert_not_called()

    def test_no_insertions_into_modified_or_protected_spans(self):
        for text in (self.explicit.replace("清", "不"), self.explicit.replace("。看", "，看"),
                     self.explicit.replace("作业", "试卷"), self.explicit * 2):
            self.assertEqual(self.recover(text=text), text)
            self.read.assert_not_called()
        self.window.context = "课前看清楚任务"
        self.assertEqual(self.recover(), self.original)
        self.read.assert_not_called()

    def test_no_late_or_missing_audio(self):
        for size in (100, 7 * SAMPLE_RATE):
            self.window.audio = np.zeros(size, dtype=np.float32)
            self.assertEqual(self.recover(), self.original)
            self.read.assert_not_called()
