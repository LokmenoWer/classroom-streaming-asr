"""An acoustic reread can agree near a cut but disagree elsewhere."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_evidence import _recover_relisten_omission as recover


LEFT = "接下来我们大家一起根据上次课给出的实验记录分析高温"
RIGHT = "材料在实验过程中出现的这些有趣现象，然后再讨论。"
DRAFT = "实验记录分析高翁耐磨材在试验过程中出现的这些现象"


class FragmentTests(unittest.TestCase):
    def test_accept_only_the_missing_part(self):
        heard = LEFT + "耐磨" + RIGHT.replace("在", "于")
        result = recover(LEFT, RIGHT, heard, DRAFT)
        self.assertEqual(result, (LEFT + "耐磨", RIGHT))
        self.assertEqual(recover(*result, heard, DRAFT), result)
        self.assertEqual(recover(LEFT, RIGHT, heard, DRAFT, fragments=False), (LEFT, RIGHT))
        # A second disagreement weakens the short right anchor.
        self.assertEqual(recover(LEFT, RIGHT, heard.replace("过程", "环节"), DRAFT), (LEFT, RIGHT))

    def test_no_edit_with_competing_evidence(self):
        heard = LEFT + "耐磨" + RIGHT
        for draft in ("", "物理课的作业明天交", "材料在高温", LEFT + RIGHT, "请看高温材料在课本里的位置", "高" * 513):
            with self.subTest(draft=draft):
                self.assertEqual(recover(LEFT, RIGHT, heard, draft), (LEFT, RIGHT))
        self.assertEqual(recover(LEFT, RIGHT, heard, DRAFT, protected={"高温材料"}), (LEFT, RIGHT))
        self.assertEqual(recover(LEFT, RIGHT, heard * 2, DRAFT), (LEFT, RIGHT))

    def test_no_new_quantities_negations_or_sentence_breaks(self):
        for term in ("不应", "禁止", "没有", "负", "二十", "三", "a", "？耐磨", "耐磨。", "耐磨的", "意义？"):
            with self.subTest(term=term):
                self.assertEqual(recover(LEFT, RIGHT, LEFT + term + RIGHT, DRAFT), (LEFT, RIGHT))
        for left, right in ((LEFT + "？", RIGHT), (LEFT + "二十", RIGHT), (LEFT, "五" + RIGHT)):
            self.assertEqual(recover(left, right, left + "大约" + right, DRAFT), (left, right))

    def test_only_an_isolated_particle_at_the_cut(self):
        left = "接着看这个图"
        for insert in ("啊", "啊，", "，啊", "，嗯，", "，啊哦，"):
            self.assertEqual(recover(left, RIGHT, left + insert + RIGHT, "接着看这图戴材料在实验"), (left, RIGHT))
        heard = left + "，啊，" + RIGHT
        self.assertEqual(recover(left, RIGHT, heard, "接着看这图戴材料在实验"), (left + "，啊，", RIGHT))

    def test_repetition_requires_both_the_exact_cut_and_a_draft_anchor(self):
        left, right = "请你们慢", "读这段话然后给同学们复述文章的大意最后再看看下一段。"
        heard = left + "慢" + right
        self.assertEqual(recover(left, right, heard, "请你们们慢读这段话然后给我"), (left + "慢", right))
        self.assertEqual(recover(left, right, heard, "你们们慢读这故事"), (left, right))
        self.assertEqual(recover(left[:-1], "慢" + right, heard, "们慢读这段话然后"), (left[:-1], "慢" + right))

    def test_split_replacement_requires_prior_agreement_in_both_readings(self):
        left = "我们刚才提到环境保护这个概念，接着研究环静，"
        right = "保护工作中需要注意的事项，然后再提问。"
        clean = left[:-3]
        # The split first two syllables are both wrong.
        heard = clean + "环境" + right
        draft = "研究还进保护工作中需要注意的事项"
        self.assertEqual(recover(left, right, heard, draft), (left, right))
        left = clean + "还，"
        right = "进" + right
        self.assertEqual(recover(left, right, heard, "研究海景保护工作"),
                         (clean + "环", "境" + right[1:]))
        self.assertEqual(recover(left, right, heard, draft), (left, right))
        shorter = left.replace("环境", "生态")
        self.assertEqual(recover(shorter, right, heard, "看看保护工作"), (shorter, right))


if __name__ == "__main__":
    unittest.main()
