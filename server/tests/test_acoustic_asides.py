"""A late spoken aside must be audible, aligned and independently predictable."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_asides as aside
from acoustic_timeline import Peak, Reading
from audio import SAMPLE_RATE
from semantic import normalize_words_with_offsets


class AsideTests(unittest.TestCase):
    def setUp(self):
        self.lead = "我们这次讲完了"
        self.after = "下面换一个话题。"
        self.phrase = "理所当然"
        self.text = self.lead + "。" + self.after
        self.preferred = self.lead + "，" + self.phrase + "。" + self.after
        signal = np.random.default_rng(36).standard_normal(14 * SAMPLE_RATE).astype("f")
        signal *= .03 + .019 * np.sin(np.arange(signal.size) * .004)
        self.window = SimpleNamespace(
            audio=signal, header=["LANG"], context="",
            tokenizer=SimpleNamespace(encode=lambda s: [s] if s == self.phrase else list(s),
                                      decode="".join),
        )
        self.words, self.pos = normalize_words_with_offsets(self.text)
        self.track = self.reading()
        self.confirm = Mock(return_value=self.reading(1))

    def reading(self, delta=0, prob=-.1, particle=False):
        lead = self.lead if particle else self.lead[:-1]
        chars = lead + self.phrase + self.after[:-1]
        return Reading(234, tuple(Peak(c, 75 + i * 3 + delta, prob, 2.)
                                  for i, c in enumerate(chars)))

    def restore(self, results=(True,) * 4, *, raw=None, tag=b"i", context=""):
        with (patch.object(aside, "_tag", return_value=tag),
              patch.object(aside, "_predicts", side_effect=results) as self.predict):
            return aside.restore_aside(
                self.window, self.text, self.words, self.pos, list(raw or self.text),
                self.track, self.confirm, context,
            )

    def test_preserves_existing_particle_and_successors(self):
        original = self.window.audio.copy()
        self.assertEqual(self.restore(), self.preferred)
        self.assertEqual(self.confirm.call_count, 1)
        calls = self.predict.call_args_list
        self.assertEqual([c.kwargs["removed"] for c in calls], [False, False, True, True])
        for c in calls:
            self.assertEqual(c.args[2], ["LANG", *self.lead, "，"])
            expected = list(self.after[:3])
            if not c.kwargs["removed"]:
                expected = [self.phrase, "。"] + expected
            self.assertEqual(c.args[3], expected)
        self.assertGreater(np.count_nonzero(calls[2].args[1] == 0), SAMPLE_RATE // 4)
        self.assertLess(calls[3].args[1].size, calls[1].args[1].size)
        np.testing.assert_array_equal(original, self.window.audio)

    def test_insertion_also_requires_identical_boundaries(self):
        self.track = self.reading(particle=True)
        self.assertEqual(self.restore(), self.text)
        self.predict.assert_not_called()
        self.confirm.return_value = self.reading(1, particle=True)
        self.assertEqual(self.restore(), self.preferred)
        self.confirm.return_value = self.reading(6, particle=True)
        self.assertEqual(self.restore(), self.text)
        self.predict.assert_not_called()

    def test_no_partial_credit(self):
        for i in range(4):
            results = [True] * 4
            results[i] = False
            self.assertEqual(self.restore(results), self.text)
            self.assertEqual(self.predict.call_count, i + 1)

    def test_unprotected_or_unsupported_locations_never_call_decoder(self):
        for args in (dict(context=self.phrase), dict(raw=self.text + "。"), dict(tag=b"v")):
            self.assertEqual(self.restore(**args), self.text)
            self.predict.assert_not_called()
        self.track = self.reading(prob=-.8)
        self.assertEqual(self.restore(), self.text)
        self.predict.assert_not_called()
        self.track = self.reading()
        self.window.audio.fill(0.)
        self.assertEqual(self.restore(), self.text)
        self.predict.assert_not_called()

    def test_lexical_gate(self):
        with patch.object(aside, "_tag", return_value=b"a"):
            for fragment in ("不能这样", "无解问题", "第三部分", "不对", "毫无价值", "至少应该", "允许这样"):
                self.assertFalse(aside._standalone(fragment), fragment)
            self.assertTrue(aside._standalone("不亦乐乎"))
        with patch.object(aside, "_tag", return_value=b"v"):
            self.assertFalse(aside._standalone("不亦乐乎"))


if __name__ == "__main__":
    unittest.main()
