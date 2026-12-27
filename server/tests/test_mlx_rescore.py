"""Acoustic confirmation rules can be tested without an MLX device."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx_rescore
from mlx_rescore import _kind, confirm_one


class Tokenizer:
    pieces = {
        0: "", 1: "我们", 2: "今天", 3: "到", 4: "教室", 5: "赶",
        6: "成了", 7: "形成了", 8: "共识", 9: "要求", 10: "要点", 11: "。",
        12: "显", 13: "镜", 14: "显微镜", 15: "观察", 16: "境",
        17: "？", 18: "啊", 19: "这个词", 20: "这些", 21: "语", 22: "词语",
        23: "，", 24: "看", 25: "请看", 26: "课本上的", 27: "图表", 28: "到达",
        29: "再", 30: "来", 31: "公式", 32: "演示",
    }

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


def probe(tokens, other, gap, replies, draft=""):
    choices = [(t, 0, 9) for t in tokens]
    choices[3] = (tokens[3], other, gap)
    score = Mock(side_effect=replies)
    result = confirm_one(Tokenizer(), tokens, 1, draft, choices, score)
    return result, score


class RescoreTests(unittest.TestCase):
    def test_only_multicharacter_anchored_candidates_use_the_local_reader(self):
        for before, alt, tail, gap, draft, cropped in (
            (24, 25, 26, .5, "我们今天请看课本上的", True),
            (29, 30, 31, 1.875, "我们今天来公式演示", False),
        ):
            tokens = [0, 1, 2, before, tail, 32, 0]
            choices = [(x, 0, 9.) for x in tokens]
            choices[3] = (before, alt, gap)
            full = Mock(return_value=(alt, tail, 4.))
            short = Mock(return_value=(alt, tail, 4.))
            result = confirm_one(Tokenizer(), tokens, 1, draft, choices, full, local_score=short)
            self.assertEqual(result[3], alt)
            self.assertEqual(short.call_count, 2 if cropped else 0)
            self.assertEqual(full.call_count, 0 if cropped else 2)

    def test_rejected_successor_can_skip_audio_but_never_authorizes_an_insert(self):
        tokens = [0, 1, 2, 3, 4, 0]
        choices = [(t, 0, 9.) for t in tokens]
        choices[3] = (3, 5, .25)
        for draft, allow, calls in (("", False, 0), ("", True, 1), ("今天赶到教室", False, 1)):
            score = Mock(return_value=(3, 4, 5))
            branch = Mock(return_value=allow)
            result = confirm_one(Tokenizer(), tokens, 1, draft, choices, score,
                                 supports_insertion=branch)
            self.assertIs(result, tokens)
            if draft:
                branch.assert_not_called()
            else:
                branch.assert_called_once_with(3, 5, 3)
            self.assertEqual(score.call_count, calls)

    def test_addition_preserves_the_winner_and_uses_the_same_prefix(self):
        original = [0, 1, 2, 3, 4, 0]
        result, score = probe(original, 5, 0.5, [(5, 3, 2), (5, 3, 6)])
        self.assertEqual(result, [0, 1, 2, 5, 3, 4, 0])
        self.assertEqual(original, [0, 1, 2, 3, 4, 0])
        self.assertEqual([call.args for call in score.call_args_list], [
            (0.95, [0, 1, 2], 3, 5), (1.08, [0, 1, 2], 3, 5),
        ])

    def test_disagreement_weak_evidence_or_changed_successor_keeps_original(self):
        original = [0, 1, 2, 3, 4, 0]
        for replies in (
            [(3, 4, 5)], [(5, 3, 1.9)], [(5, 3, float("nan"))],
            [(5, 3, 3), (3, 3, 4)], [(5, 4, 3), (5, 3, 4)],
            [(5, 4, 4), (5, 4, 5)],
        ):
            with self.subTest(replies=replies):
                result, score = probe(original, 5, 0.25, replies)
                self.assertIs(result, original)
                self.assertEqual(score.call_count, len(replies))

    def test_extension_keeps_the_next_word(self):
        original = [0, 1, 2, 6, 8, 0]
        result, _ = probe(original, 7, 2, [(7, 8, 3), (7, 8, 5)])
        self.assertEqual(result, [0, 1, 2, 7, 8, 0])
        result, _ = probe(original, 7, 2, [(7, 4, 3), (7, 4, 5)])
        self.assertIs(result, original)

    def test_trailing_syllable_requires_both_draft_anchors_and_acoustic_support(self):
        tokens = [0, 1, 2, 12, 15, 4, 0]
        draft = "今天显微观察"
        with patch.dict(Tokenizer.pieces, {16: "显微"}):
            votes = [(16, 15, 2.0), (16, 15, 3.0)]
            for unsupported in ("", draft * 2, "明天显微观察", draft + "今天显观察"):
                result, score = probe(tokens, 16, 2.0, votes, unsupported)
                self.assertIs(result, tokens)
                score.assert_not_called()
            result, _ = probe(tokens, 16, 2.0, votes, draft)
            self.assertEqual(result, [0, 1, 2, 16, 15, 4, 0])
            result, _ = probe(tokens, 16, 2.0, [(16, 4, 2)] * 2, draft)
            self.assertIs(result, tokens)

    def test_short_word_prefix_needs_a_close_alternative_and_following_draft_phrase(self):
        tokens = [0, 1, 2, 24, 26, 27, 0]
        draft = "我们今天请看课本上的图表"
        replies = [(25, 26, 1.75), (25, 26, 2.0)]
        result, score = probe(tokens, 25, 0.5, replies, draft)
        self.assertEqual(result, [0, 1, 2, 25, 26, 27, 0])
        self.assertEqual(score.call_count, 2)
        for alternative, gap in (("", 0.25), (draft * 2, 0.25), (draft + "天看课本上", 0.25),
                                 ("今天请看课本", 0.25), (draft, 0.75)):
            result, score = probe(tokens, 25, gap, replies, alternative)
            self.assertIs(result, tokens)
            score.assert_not_called()

    def test_two_syllable_substitution_needs_matching_final_sound_and_both_anchors(self):
        tokens = [0, 1, 2, 31, 26, 27, 0]
        replies = [(32, 26, 1.5), (32, 26, 2)]
        draft = "我们今天演示课本上的图表"
        with patch.object(mlx_rescore, "_same_syllable", return_value=True) as same:
            result, _ = probe(tokens, 32, 0.5, replies, draft)
            self.assertEqual(result[3], 32)
            same.assert_called_once_with("式", "示")
            for source in ("今天演示课本上的", draft * 2, draft + "今天公式课本"):
                result, score = probe(tokens, 32, 0.5, replies, source)
                self.assertIs(result, tokens)
                score.assert_not_called()
        with patch.object(mlx_rescore, "_same_syllable", return_value=False):
            result, score = probe(tokens, 32, 0.5, replies, draft)
            self.assertIs(result, tokens)
            score.assert_not_called()

    def test_anchored_word_can_keep_a_comma_but_cannot_skip_lexical_content(self):
        draft = "我们今天来课本上的图表"
        replies = [(30, 26, 2), (30, 26, 1.25)]
        tokens = [0, 1, 2, 29, 23, 26, 27, 0]
        for gap in (1.625, 1.75, 1.875, 2.0):
            result, _ = probe(tokens, 30, gap, replies, draft)
            self.assertEqual(result, [0, 1, 2, 30, 23, 26, 27, 0])
        for following in (27, 0):
            result, _ = probe(tokens, 30, 1.875, [(30, following, 2)] * 2, draft)
            self.assertIs(result, tokens)
        tokens[4] = 24
        result, _ = probe(tokens, 30, 1.875, replies, "我们今天来看课本上的图表")
        self.assertIs(result, tokens)

    def test_missing_middle_syllable_needs_both_endpoints_and_the_same_successor(self):
        original = [0, 1, 2, 12, 13, 15, 4, 0]
        # The initial tying score cannot supply the whole margin.
        votes = [(12, 15, 0), (14, 15, 0.75)]
        result, _ = probe(original, 14, 0.25, votes)
        self.assertEqual(result, [0, 1, 2, 14, 15, 4, 0])
        for weak in (
            [(12, 15, 0)] * 2, [(12, 15, -0.1), (14, 15, 5)],
            [(1, 15, 0), (14, 15, 5)], [(14, 4, 5)] * 2,
        ):
            result, _ = probe(original, 14, 0.25, weak)
            self.assertIs(result, original)
        for end in (4, 11, 15):
            result, score = probe([0, 1, 2, 12, end, 15, 4, 0], 14, 0.25, votes)
            score.assert_not_called()

    def test_tone_match_is_optional_and_never_guessed(self):
        same = mlx_rescore._same_syllable
        self.assertTrue(same("镜", "镜"))
        with patch.dict(sys.modules, {"pypinyin": None}):
            self.assertFalse(same("镜", "境"))
        if find_spec("pypinyin") is None:
            self.skipTest("The pronunciation dictionary is only required on Apple Silicon")
        self.assertTrue(same("镜", "境"))
        self.assertFalse(same("镜", "经"))
        original = [0, 1, 2, 12, 16, 15, 4, 0]
        result, _ = probe(original, 14, 0.25, [(14, 15, 2)] * 2)
        self.assertEqual(result, [0, 1, 2, 14, 15, 4, 0])

    def test_particle_is_checked_before_retaining_the_original_question_mark(self):
        original = [0, 1, 2, 17, 1, 2, 0]
        votes = [(17, 17, 0), (18, 17, 1.5)]
        anchor = "天啊我们今天"
        result, _ = probe(original, 18, 1.5, votes, anchor)
        self.assertEqual(result, [0, 1, 2, 18, 17, 1, 2, 0])
        for draft in ("", anchor * 2, anchor[:-1], anchor + "天我们今天"):
            result, score = probe(original, 18, 1.5, votes, draft)
            self.assertIs(result, original)
            score.assert_not_called()
        result, _ = probe(original, 18, 1.5, [(18, 11, 2)] * 2, anchor)
        self.assertIs(result, original)

    def test_changed_token_boundary_cannot_drop_the_untouched_suffix(self):
        original = [0, 1, 2, 19, 21, 9, 0]
        anchor = "这些词语要求"
        votes = [(20, 22, 2), (20, 22, 3.25)]
        result, _ = probe(original, 20, 3.5, votes, anchor)
        self.assertEqual(result, [0, 1, 2, 20, 22, 9, 0])
        for draft in ("", anchor * 2, anchor + "这个词语要求"):
            result, score = probe(original, 20, 3.5, votes, draft)
            self.assertIs(result, original)
            score.assert_not_called()
        for weak in ([(20, 21, 4)] * 2, [(20, 22, 2)] * 2, [(20, 22, 1), (20, 22, 6)]):
            result, _ = probe(original, 20, 3.5, weak, anchor)
            self.assertIs(result, original)

    def test_substitution_requires_unique_draft_agreement_and_two_confident_views(self):
        original = [0, 1, 2, 9, 8, 0]
        anchor = "今天要点共识"
        votes = [(10, 8, 2.25), (10, 8, 1)]
        for draft in ("", anchor * 2, anchor + "今天要求共识", "明天要点共识"):
            result, score = probe(original, 10, 1.25, votes, draft)
            self.assertIs(result, original)
            score.assert_not_called()
        result, _ = probe(original, 10, 1.25, votes, anchor)
        self.assertEqual(result, [0, 1, 2, 10, 8, 0])
        for rejected in ([(10, 8, 1)] * 2, [(10, 4, 3)] * 2):
            result, _ = probe(original, 10, 1.25, rejected, anchor)
            self.assertIs(result, original)

    def test_numbers_negations_fillers_duplicates_and_foreign_text_are_protected(self):
        for old, other, left, right in (
            ("是", "不", "答案", "正确"), ("到", "没", "今天", "课堂"),
            ("页", "三", "翻到", "继续"), ("到", "啊", "今天", "教室"),
            ("项", "第", "翻到", "公式"), ("米", "百", "这三", "左右"),
            ("米", "公", "这三", "左右"), ("项", "几", "其中", "不变"),
            ("到", "天", "今天", "教室"), ("到", "教", "今天", "教室"),
            ("到", "赶", "今", "教室"), ("do", "去", "我们", "继续"),
            ("到", "赶", "变量x", "教室"), ("到", "赶", "今天", "A组"),
        ):
            with self.subTest(old=old, other=other):
                self.assertIsNone(_kind(old, other, 0.125, left, right, ""))

    def test_question_particles_are_not_interchangeable_even_if_the_draft_agrees(self):
        for a, b in (("了吗", "了吧"), ("吧", "吗"), ("嘛", "呢"), ("呀", "呢")):
            with self.subTest(a=a, b=b):
                self.assertIsNone(_kind(a, b, 0.25, "听懂", "接着", "听懂" + b + "接着"))

    def test_already_corrected_token_and_header_are_never_candidates(self):
        tokens = [0, 1, 2, 3, 4, 0]
        choices = [(t, 0, 3) for t in tokens]
        choices[3] = (4, 5, 0.25)
        score = Mock()
        self.assertIs(confirm_one(Tokenizer(), tokens, 1, "", choices, score), tokens)
        score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
