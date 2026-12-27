import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantic import (
    BoundaryDecision,
    CompletenessResult,
    PauseContinuationDecision,
    TermRiskInfo,
    assess_completeness,
    boundaries_equivalent,
    check_term_risk,
    decide_boundary,
    decide_pause_continuation,
    extract_configured_domain_terms,
    extract_domain_terms,
    patch_boundary_from_relisten,
    retract_internal_false_periods,
    split_complete_prefix_and_open_tail,
    split_sentences_preserve_open_tail,
    strip_provisional_period,
    words_equivalent,
    has_high_risk_word_diff,
)


class SemanticTests(unittest.TestCase):
    def test_incomplete_clauses_and_dangling_tokens(self):
        cases = [
            "第一个条件是",
            "第一个条件是。",
            "如果这个函数",
            "如果这个函数。",
            "这个函数的",
            "慢慢地",
            "做得",
            "把它",
            "被",
            "函数在",
            "对于",
            "从",
            "因为",
            "虽然",
            "不仅",
            "只要",
            "只有",
            "以及",
            "或者",
            "比如",
            "等于",
            "叫做",
            "称为",
            "然后，",
            "包括、",
            "结论是：",
            "这是一个关于函数的",
            "the value of",
            "",
            "。。。",
        ]
        for text in cases:
            with self.subTest(text=text):
                res = assess_completeness(text)
                self.assertIsInstance(res, CompletenessResult)
                self.assertEqual(res.status, "incomplete")
                self.assertTrue(res.should_withhold_period)

    def test_complete_cleft_de_predicates(self):
        cases = [
            "这是对的",
            "这是正确的",
            "它是连续的",
            "这是成立的",
            "这个函数是单调递增的",
            "这个结论不是唯一的",
            "方法是可行的",
            "结果是错误的。",
        ]
        for text in cases:
            with self.subTest(text=text):
                res = assess_completeness(text)
                self.assertEqual(res.status, "complete")
                self.assertFalse(res.should_withhold_period)

    def test_single_char_exceptions_not_falsely_incomplete(self):
        for text in ("极限存在", "这个解存在。", "这是一个平方和", "它们成正比", "答案不对"):
            with self.subTest(text=text):
                self.assertEqual(assess_completeness(text).status, "complete")

    def test_ambiguous_open_predicate_at_brief_pause(self):
        res = assess_completeness("我们先看这个函数")
        self.assertEqual(res.status, "ambiguous")
        self.assertTrue(res.should_withhold_period)

        res2 = assess_completeness("我们先看这个函数。")
        self.assertEqual(res2.status, "ambiguous")
        self.assertTrue(res2.should_withhold_period)

    def test_strip_provisional_period(self):
        self.assertEqual(strip_provisional_period("我们先看这个函数。"), "我们先看这个函数")
        self.assertEqual(strip_provisional_period("第一个条件是."), "第一个条件是")
        self.assertEqual(strip_provisional_period("版本是3.14."), "版本是3.14")
        self.assertEqual(strip_provisional_period("真的吗？"), "真的吗？")
        self.assertEqual(strip_provisional_period("注意！"), "注意！")
        self.assertEqual(strip_provisional_period("For example, e.g."), "For example, e.g.")

    def test_boundary_same_opening_two_continuations(self):
        cont = decide_boundary("我们先看这个函数。", "的图像")
        self.assertIsInstance(cont, BoundaryDecision)
        self.assertEqual(cont.action, "continue_join")
        self.assertTrue(cont.retract_period)
        self.assertEqual(cont.merged_text, "我们先看这个函数的图像")

        split = decide_boundary("我们先看这个函数", "它有两个零点")
        self.assertEqual(split.action, "new_sentence")
        self.assertTrue(split.insert_period)

    def test_boundary_with_relisten_evidence(self):
        joined = decide_boundary(
            "我们先看这个函数。",
            "的图像。",
            relisten_joined_text="我们先看这个函数的图像。",
        )
        self.assertEqual(joined.action, "continue_join")
        self.assertTrue(joined.retract_period)

        split = decide_boundary(
            "我们先看这个函数",
            "它有两个零点。",
            relisten_joined_text="我们先看这个函数。它有两个零点。",
        )
        self.assertEqual(split.action, "new_sentence")
        self.assertTrue(split.insert_period)

    def test_pause_continuation_rules(self):
        merge_ok = decide_pause_continuation("如果这个函数", "在零点连续，那么它有界。")
        self.assertIsInstance(merge_ok, PauseContinuationDecision)
        self.assertTrue(merge_ok.merge)

        topic_shift = decide_pause_continuation("如果这个函数", "接下来我们看第二题")
        self.assertFalse(topic_shift.merge)

        topic_shift2 = decide_pause_continuation("如果这个函数", "下面我们讨论性质")
        self.assertFalse(topic_shift2.merge)

        topic_shift3 = decide_pause_continuation("如果这个函数", "下一题。")
        self.assertFalse(topic_shift3.merge)

        user_closed = decide_pause_continuation(
            "如果这个函数", "在零点连续，那么它有界。", user_closed_boundary=True
        )
        self.assertFalse(user_closed.merge)

        ambiguous_pre = decide_pause_continuation("我们先看这个函数", "在零点连续")
        self.assertFalse(ambiguous_pre.merge)

    def test_relisten_respects_classroom_questions_and_transitions(self):
        for left, right in (
            ("为什么要这样计算？", "请看黑板。"),
            ("老师问：“这个结论成立吗？”", "有同学举手了。"),
            ("推导到这里结束。", "能听明白了吗？"),
            ("这样就得到了通项。", "好，这就是今天的重点。"),
        ):
            with self.subTest(left=left, right=right):
                joined = left.rstrip("。？”") + "，" + right
                decision = decide_boundary(left, right, relisten_joined_text=joined)
                self.assertEqual(decision.action, "new_sentence")
                self.assertFalse(decision.retract_period)
        split_question = decide_boundary(
            "为什么这个矩阵？", "被称为单位矩阵。",
            relisten_joined_text="为什么这个矩阵被称为单位矩阵？",
        )
        self.assertEqual(split_question.action, "continue_join")

    def test_adjacent_mixed_language_identifiers(self):
        text = "我们用Python写HTTP服务端，用C++编译。"
        for term in ("Python", "HTTP", "C++"):
            self.assertIn(term, extract_domain_terms(text))
            self.assertEqual(check_term_risk(text, [term.lower()]).domain_terms, (term.lower(),))
        self.assertFalse(check_term_risk("比较HTTPS和CPython", ["HTTP", "Python"]).has_risk)

    def test_extract_domain_terms_and_term_risk(self):
        terms = extract_domain_terms("中文课堂，主要讲解导数、积分、切线的斜率和 Taylor 展开。")
        self.assertIn("导数", terms)
        self.assertIn("积分", terms)
        self.assertIn("Taylor", terms)
        self.assertTrue(any("斜率" in t for t in terms))

        r_num = check_term_risk("版本是3.14，准确率98.5%。", terms)
        self.assertIsInstance(r_num, TermRiskInfo)
        self.assertTrue(r_num.has_risk)
        self.assertTrue(r_num.has_number)

        for neg_text in ("不是", "没有", "并非如此", "非零", "无解", "未定义", "别忘了", "不连续", "没问题"):
            with self.subTest(neg_text=neg_text):
                self.assertTrue(check_term_risk(neg_text).has_negation)

        # Adverb 非常 should not trigger negation risk.
        self.assertFalse(check_term_risk("这个方法非常重要").has_negation)

        r_term = check_term_risk("这里需要计算切线的斜率", terms)
        self.assertTrue(r_term.has_risk)
        self.assertIn("domain_term", r_term.reasons)

    def test_split_sentences_preserve_open_tail(self):
        self.assertEqual(
            split_sentences_preserve_open_tail("我们先看这个函数。它有两个零点。如果这个函数"),
            ["我们先看这个函数。", "它有两个零点。", "如果这个函数"],
        )
        self.assertEqual(
            split_sentences_preserve_open_tail("圆周率是 3.14。下一句"),
            ["圆周率是 3.14。", "下一句"],
        )
        self.assertEqual(split_sentences_preserve_open_tail(""), [])

    def test_words_vs_boundaries_equivalence(self):
        self.assertTrue(words_equivalent("我们先看这个函数", "我们先看这个函数。"))
        self.assertFalse(boundaries_equivalent("我们先看这个函数", "我们先看这个函数。"))

        self.assertFalse(words_equivalent("导数", "倒数"))
        self.assertFalse(words_equivalent("3.14", "314"))
        self.assertFalse(words_equivalent("-5", "5"))
        self.assertFalse(words_equivalent("98.5%", "98.5"))
        self.assertTrue(words_equivalent("Result: 3.14.", "result 3.14"))
        self.assertFalse(words_equivalent(".5", "5"))

        self.assertTrue(boundaries_equivalent("你好。", "你好。"))
        self.assertFalse(boundaries_equivalent("a，b", "a。b"))
        self.assertFalse(boundaries_equivalent("a。b", "a\nb"))

    def test_multis_sentence_and_round2_incomplete_endings(self):
        # Multi-sentence: splits on [。！？!?] FIRST so earlier lead-ins don't poison trailing sentence.
        self.assertEqual(assess_completeness("如果条件满足，结论成立。这是正确的").status, "complete")
        self.assertEqual(assess_completeness("前面说完了。既然我们打了胜仗").status, "incomplete")
        self.assertTrue(assess_completeness("前面说完了。既然我们打了胜仗").should_withhold_period)

        # Unclosed 既然 without 那么/就/那 -> incomplete; with correlative -> complete.
        for inc in ("既然这样", "既然我们出发了", "既然他是这么说的"):
            with self.subTest(text=inc):
                res = assess_completeness(inc)
                self.assertEqual(res.status, "incomplete")
                self.assertTrue(res.should_withhold_period)
        for comp in ("既然这样，那就开始吧", "既然来了，我们就讨论", "既然如此，那么结论成立"):
            with self.subTest(text=comp):
                self.assertEqual(assess_completeness(comp).status, "complete")

        # Trailing prepositional/locative frames without predicate.
        for loc in ("我们在平型关大捷中", "在这个区间内", "在抗日战争里", "在课堂上"):
            with self.subTest(text=loc):
                res = assess_completeness(loc)
                self.assertEqual(res.status, "incomplete")
                self.assertTrue(res.should_withhold_period)

        # Trailing dangling adverbs/negations/auxiliaries.
        for adv in (
            "实际上", "其实", "甚至", "准备", "正在", "已经", "即将",
            "不", "没", "很", "非常", "比较", "特别", "更", "最",
            "但是我们不", "我们不",
        ):
            with self.subTest(text=adv):
                res = assess_completeness(adv)
                self.assertEqual(res.status, "incomplete")
                self.assertTrue(res.should_withhold_period)

        # Homograph/noun exceptions stay complete.
        for ok in ("敌人全军覆没", "需求发生变更", "这是世界之最", "时间就是现在"):
            with self.subTest(text=ok):
                self.assertEqual(assess_completeness(ok).status, "complete")

    def test_extract_domain_terms_rejects_noisy_chunks(self):
        noisy = extract_domain_terms("为什么？节什么正面，亲堂哥，明白了吧，危难战场，the okay really。")
        self.assertEqual(noisy, [])

        bad_quoted = extract_domain_terms("“明白了吧”《节什么正面》“这是一个超过八个字的长引用”")
        self.assertEqual(bad_quoted, [])

        good = extract_domain_terms("这里讲解《平型关大捷》和“切线”以及 HTTP 协议，the derivative。")
        self.assertIn("平型关大捷", good)
        self.assertIn("切线", good)
        self.assertIn("HTTP", good)
        self.assertIn("协议", good)
        self.assertNotIn("the", good)

        cfg = extract_configured_domain_terms("中文大学课堂，准确转写老师原话。术语：平型关大捷、百团大战。")
        self.assertIn("平型关大捷", cfg)
        self.assertIn("百团大战", cfg)
        self.assertNotIn("中文大学课堂", cfg)
        self.assertNotIn("准确转写老师原话", cfg)

    def test_patch_boundary_from_relisten_cases(self):
        # Case A1: move question mark and shift "中国共产党" into next_text.
        res1 = patch_boundary_from_relisten(
            "我们今天讨论一个问题，就是为什么中国共产党",
            "能够在抗日战争中取得胜利。",
            "一个问题，就是为什么？中国共产党能够在抗日战争中",
        )
        self.assertIsNotNone(res1)
        new_p1, new_n1, changed1 = res1
        self.assertTrue(changed1)
        self.assertEqual(new_p1, "我们今天讨论一个问题，就是为什么？")
        self.assertEqual(new_n1, "中国共产党能够在抗日战争中取得胜利。")

        # Case A2: move period and shift "敌后" into next_text.
        res2 = patch_boundary_from_relisten(
            "这就是我党领导敌后",
            "战场发挥了重要作用。",
            "这就是我党领导。敌后战场发挥了",
        )
        self.assertIsNotNone(res2)
        new_p2, new_n2, changed2 = res2
        self.assertTrue(changed2)
        self.assertEqual(new_p2, "这就是我党领导。")
        self.assertEqual(new_n2, "敌后战场发挥了重要作用。")

        # Case B1: retract false period, split after comma.
        res3 = patch_boundary_from_relisten(
            "我们在平型关大捷中。",
            "取得了巨大的胜利。",
            "我们在平型关大捷中，取得了巨大的胜利。",
        )
        self.assertIsNotNone(res3)
        new_p3, new_n3, changed3 = res3
        self.assertTrue(changed3)
        self.assertEqual(new_p3, "我们在平型关大捷中，")
        self.assertEqual(new_n3, "取得了巨大的胜利。")

        # Case B2: retract false period on continuous clause without comma.
        res4 = patch_boundary_from_relisten(
            "我们先看这个函数。",
            "的图像有两个零点。",
            "我们先看这个函数的图像有两个零点。",
        )
        self.assertIsNotNone(res4)
        new_p4, new_n4, changed4 = res4
        self.assertTrue(changed4)
        self.assertEqual(new_p4, "我们先看这个函数")
        self.assertEqual(new_n4, "的图像有两个零点。")

        # No change returns changed=False.
        res_same = patch_boundary_from_relisten(
            "这是第一句。",
            "这是第二句。",
            "这是第一句。这是第二句。",
        )
        self.assertIsNotNone(res_same)
        self.assertFalse(res_same[2])

        # Truncated/unmatched relisten returns None.
        self.assertIsNone(patch_boundary_from_relisten("前面完全不同的一句话", "后面也完全不同的内容", "短"))

    def test_retract_internal_false_periods(self):
        self.assertEqual(
            retract_internal_false_periods("我们先看这个函数。的图像。"),
            "我们先看这个函数的图像。",
        )
        # Chained false periods across multiple adjacent clauses.
        self.assertEqual(
            retract_internal_false_periods("如果这个函数。的导数。等于零。"),
            "如果这个函数的导数等于零。",
        )
        # Valid sentence boundaries, hard terminals, abbreviations, decimals, ellipses stay intact.
        self.assertEqual(
            retract_internal_false_periods("我们先看这个函数。它有两个零点。"),
            "我们先看这个函数。它有两个零点。",
        )
        self.assertEqual(
            retract_internal_false_periods("这是真的吗？是的。"),
            "这是真的吗？是的。",
        )
        self.assertEqual(
            retract_internal_false_periods("圆周率是3.14。e.g. 这个例子。"),
            "圆周率是3.14。e.g. 这个例子。",
        )
        self.assertEqual(
            retract_internal_false_periods("等待一下... 的图像。"),
            "等待一下... 的图像。",
        )

    def test_split_complete_prefix_and_open_tail(self):
        self.assertEqual(
            split_complete_prefix_and_open_tail("这道题有两个已知条件。第一个条件是"),
            ("这道题有两个已知条件。", "第一个条件是"),
        )
        self.assertEqual(
            split_complete_prefix_and_open_tail("第一句成立。第二句成立。我们先看这个函数"),
            ("第一句成立。第二句成立。", "我们先看这个函数"),
        )
        # Stops prefix before an ambiguous middle sentence.
        self.assertEqual(
            split_complete_prefix_and_open_tail("第一句成立。我们先看这个函数。第二个条件是"),
            ("第一句成立。", "我们先看这个函数。第二个条件是"),
        )
        # Single sentence or already complete trailing sentence -> None.
        self.assertIsNone(split_complete_prefix_and_open_tail("第一个条件是"))
        self.assertIsNone(split_complete_prefix_and_open_tail("第一句成立。第二句也成立。"))
        # First sentence itself incomplete -> None.
        self.assertIsNone(split_complete_prefix_and_open_tail("如果这个函数。第一个条件是"))
        # English sentence spacing preserved.
        self.assertEqual(
            split_complete_prefix_and_open_tail("First sentence. The value of"),
            ("First sentence.", "The value of"),
        )

    def test_has_high_risk_word_diff(self):
        # Punctuation-only diffs are not high-risk.
        self.assertFalse(has_high_risk_word_diff("我们先看这个函数。", "我们先看这个函数"))
        self.assertFalse(has_high_risk_word_diff("你好。", "你好！"))
        # Digits and Chinese numerals.
        self.assertTrue(has_high_risk_word_diff("答案是3。", "答案是4。"))
        self.assertTrue(has_high_risk_word_diff("答案是三十。", "答案是四十。"))
        self.assertTrue(has_high_risk_word_diff("圆周率是3.14", "圆周率是314"))
        # Negations.
        self.assertTrue(has_high_risk_word_diff("这个结论是正确的", "这个结论不是正确的"))
        self.assertTrue(has_high_risk_word_diff("函数有界", "函数无界"))
        self.assertTrue(has_high_risk_word_diff("已经定义", "未定义"))
        # Substantive content word / proper name changes.
        self.assertTrue(has_high_risk_word_diff("求函数的导数。", "求函数的倒数。"))
        self.assertTrue(has_high_risk_word_diff("平型关大捷", "平行关大捷"))
        # Pure filler diff is allowed.
        self.assertFalse(has_high_risk_word_diff("我们看，嗯，这个函数。", "我们看这个函数。"))
        repeated = "求导" * 2000
        self.assertFalse(has_high_risk_word_diff(repeated + "啊", repeated))
        self.assertTrue(has_high_risk_word_diff(repeated + "有解", repeated + "无解"))
        self.assertTrue(has_high_risk_word_diff("1嗯2", "12"))

    def test_cleft_verbal_de_and_check_question_boundaries(self):
        self.assertEqual(
            assess_completeness("这是张老师切身的从教经验换来的").status,
            "complete",
        )
        self.assertEqual(
            assess_completeness("都是死里边出来的").status,
            "complete",
        )
        self.assertEqual(
            retract_internal_false_periods("这是张老师切身的从教经验换来的。能听懂了吗？"),
            "这是张老师切身的从教经验换来的。能听懂了吗？",
        )
        # Incomplete modifier/bare-degree trailing 的 must stay incomplete.
        for incomplete in ("这是一个很大的", "这个函数的", "张老师切身的"):
            self.assertEqual(assess_completeness(incomplete).status, "incomplete", msg=incomplete)
        # Teacher check/meta question must never glue onto preceding incomplete clause.
        self.assertEqual(
            decide_boundary("这是一个很大的。", "能听懂了吗？").action,
            "new_sentence",
        )
        # Dangling bare 直接 adverb is incomplete; adjectival 很直接 is complete.
        self.assertEqual(
            assess_completeness("到了南方吃面条儿，他觉得不舒服，他直接。").reason,
            "dangling_直接",
        )
        self.assertEqual(assess_completeness("他很直接。").status, "complete")


if __name__ == "__main__":
    unittest.main()
