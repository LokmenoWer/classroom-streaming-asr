"""Synthetic controls for resolving a fragmented quotation and ending."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio import SAMPLE_RATE
from mlx_phrases import verify_phrase
from mlx_rescore import _kind


class PhraseTests(unittest.TestCase):
    def review(self, old, rivals, new, *, draft="这部分听不清楚", seconds=12, context="", reject=0):
        words = list(dict.fromkeys([*old, *rivals.values(), *new]))
        original = [words.index(w) for w in old]
        check = tuple(words.index(w) for w in new)
        def encode(text):
            return [words.index(char) for char in text]
        tk = SimpleNamespace(decode=lambda ids: "".join(words[i] for i in ids), encode=encode)
        levels = [(k, words.index(rivals[j]), .5) if j in rivals else (k, k, 12.)
                  for j, k in enumerate(original)]
        verified = []
        def listen(signal, prefix, complete, ids, **kwargs):
            verified.append(ids)
            self.assertEqual(ids, () if len(verified) == 1 else check)
            if len(verified) == reject or not complete(tk.decode(check)):
                return "", ()
            return "语境" + tk.decode(check), check
        window = SimpleNamespace(audio=np.zeros(seconds * SAMPLE_RATE), tokenizer=tk,
                                 context=context, read_until=Mock(side_effect=listen))
        result = verify_phrase(window, original, levels, draft)
        return tk.decode(result), len(verified)

    def test_quoted_phrase_requires_two_consistent_reads_and_old_support(self):
        old = list("介绍“背斗道航”，重点")
        rivals = {3: "北", 4: "豆", 5: "导", 6: "杭"}
        new = list("“北斗导航”")
        text, probes = self.review(old, rivals, new)
        self.assertEqual((text, probes), ("介绍“北斗导航”，重点", 2))
        for change in (dict(reject=1), dict(reject=2), dict(seconds=8), dict(context="北斗导航"),
                       dict(draft="介绍背斗道航重点")):
            self.assertEqual(self.review(old, rivals, new, **change)[0], "".join(old))
        for candidate in ("“北行导航”", "“北行成功”", "“北斗导三”", "“北斗导不”", "“南斗导航”"):
            self.assertEqual(self.review(old, rivals, list(candidate))[0], "".join(old))

    def test_colloquial_ending_requires_both_anchors_and_the_particle(self):
        old = list("温度高一截马，后面讲水。")
        rivals = {3: "一马", 5: "嘛"}
        new = list("一点嘛，后面讲")
        draft = "温度高一点嘛后面讲水"
        text, n = self.review(old, rivals, new, draft=draft)
        self.assertEqual((text, n), ("温度高一点嘛，后面讲水。", 2))
        for other in ("温度低一点嘛后面讲水", "温度高一百嘛后面讲水", "温度高一米嘛后面讲水",
                      "温度高一点哦后面讲水", "温度高一点嘛明天讲水", draft * 2):
            self.assertEqual(self.review(old, rivals, new, draft=other)[0], "".join(old))
        self.assertEqual(self.review(old, rivals, new, reject=2, draft=draft)[0], "".join(old))

    def test_duplicate_at_an_unambiguous_onset_still_needs_phonetic_alignment(self):
        if find_spec("pypinyin") is None:
            self.skipTest("Pronunciations are optional")
        def kind(draft):
            return _kind("保", "保持", 1., "务必", "良好习惯", draft)
        self.assertEqual(kind("务必保保持良好习惯"), "repeated")
        for draft in ("务必保保持良", "他必保保持良好习惯", "务必保保持良城课堂", "务必保保持良好习惯" * 2):
            self.assertIsNone(kind(draft))


if __name__ == "__main__":
    unittest.main()
