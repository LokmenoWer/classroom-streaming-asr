"""Check neighboring token boundaries and independent acoustic votes."""
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio import SAMPLE_RATE
from asr_evidence import _recover_relisten_omission
from mlx_phrases import verify_phrase


def review(parts, rivals, draft, *, veto=False, context="", margin=.25):
    choices = [(piece, rivals.get(i, piece), margin if i in rivals else 10.)
               for i, piece in enumerate(parts)]
    tk = SimpleNamespace(decode="".join)
    def hear(signal, prefix, complete, expected, **opts):
        if (veto and listener.call_count == 2) or not complete("".join(expected)):
            return "", ()
        return "".join(expected), expected
    listener = Mock(side_effect=hear)
    w = SimpleNamespace(audio=np.zeros(12 * SAMPLE_RATE, dtype="f"),
                        context=context, tokenizer=tk, read_until=listener)
    return verify_phrase(w, parts, choices, draft), listener


class LinkedWordsTests(unittest.TestCase):
    def test_adjacent_alternatives_must_describe_the_same_longer_word(self):
        old = ["接下来", "尤其", "对", "难点", "部分", "要", "注意"]
        rivals = {1: "尤其对于", 2: "对于"}
        draft = "接下来尤其对于难点部分要注意"
        result, listener = review(old, rivals, draft)
        self.assertEqual("".join(result), draft)
        self.assertEqual(listener.call_count, 2)
        for alt in ({1: "尤其对于"}, {2: "对于"}, {1: "尤其关于", 2: "对于"}):
            self.assertIs(review(old, alt, draft)[0], old)
        self.assertIs(review(old, rivals, draft, veto=True)[0], old)
        self.assertIs(review(old, rivals, draft, margin=2.125)[0], old)
        self.assertIs(review(old, rivals, draft.replace("难点", "教材"))[0], old)

    def test_other_token_boundary_does_not_delete_a_neighbor(self):
        old = ["再复习", "标准", "方法", "相关", "要求", "。"]
        draft = "请再次复习标准化法相关要求"
        rivals = {1: "标准化", 2: "法"}
        result, probe = review(old, rivals, draft)
        self.assertEqual("".join(result), "再复习标准化法相关要求。")
        self.assertEqual(probe.call_count, 2)
        self.assertIs(review(old, rivals, draft + draft)[0], old)
        self.assertIs(review(old, {1: "标准化", 2: "规"}, draft)[0], old)
        self.assertIs(review(old, rivals, draft, veto=True)[0], old)
        self.assertIs(review(old, rivals, draft, context="标准化")[0], old)

    def test_word_expansion_requires_a_phonetic_match_and_the_draft(self):
        if find_spec("pypinyin") is None:
            self.skipTest("Pronunciation dictionary is optional")
        old = ["大家", "出示", "通正", "原件", "以后", "入场"]
        draft = "大家出示通行证原件以后入场"
        result, probe = review(old, {2: "通行证"}, draft)
        self.assertEqual("".join(result), draft)
        self.assertEqual(probe.call_count, 2)
        self.assertIs(review(old, {2: "通行证"}, "大家出示通行证复印件")[0], old)
        self.assertIs(review(old, {2: "通行卡"}, draft.replace("证", "卡"))[0], old)

    def test_cut_can_move_across_one_of_two_identical_syllables(self):
        left = "现在我们使用刚才的办法观察这张图片请大家好"
        right = "看清楚图片里面展示的光学现象然后做笔记。"
        draft = "这张图片请大加好看清楚图片里面展示"
        heard = left + "好" + right
        self.assertEqual(_recover_relisten_omission(left, right, heard, draft), (left + "好", right))
        self.assertEqual(_recover_relisten_omission(left, right, heard, "不相干的话"), (left, right))


if __name__ == "__main__":
    unittest.main()
