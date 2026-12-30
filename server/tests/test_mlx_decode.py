"""Verify speculative decoding without requiring Metal in CI."""
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx_decode


class DraftDecodingTests(unittest.TestCase):
    def test_secondary_check_preserves_the_words_around_a_disputed_syllable(self):
        tokenizer = Mock()
        pieces = ["", "大家", "讲解", "非常", "得", "呃", "，", "再", "常", "清楚", "不", "三"]
        tokenizer.decode.side_effect = lambda ids: "".join(pieces[i] for i in ids)
        check = mlx_decode._verify_close_word
        tokens = [0, 1, 2, 3, 9]
        choices = [(t, 0, 8) for t in tokens]
        choices[3] = (3, 4, 0.125)
        for syllable in "的地得":
            verify = Mock(return_value=True)
            draft = "大家讲解" + syllable + "非常清楚"
            self.assertEqual(check(tokenizer, tokens, 1, choices, draft, verify), [0, 1, 2, 4, 3, 9])
            verify.assert_called_once_with([0, 1, 2], 3, 4, 3)
            self.assertIs(check(tokenizer, tokens, 1, choices, draft, lambda *_: False), tokens)
        for absent in ("", "讲解清楚", "解得", "讲解得和讲解的", "讲解得还是讲解非常"):
            self.assertIs(check(tokenizer, tokens, 1, choices, absent, self.fail), tokens)
        for alt, gap, text in (
            (4, 0.375, "讲解得非常清楚"), (5, 0.125, "讲解呃非常清楚"),
            (6, 0.125, "讲解，非常清楚"), (8, 0.25, "讲解常有"),
            (10, 0.125, "讲解不清楚"), (11, 0.125, "讲解三种方法"),
        ):
            choices[3] = (3, alt, gap)
            with self.subTest(alt=alt, gap=gap):
                self.assertIs(check(tokenizer, tokens, 1, choices, text, self.fail), tokens)

    def test_only_an_exact_lexical_tie_at_a_repeat_requests_another_check(self):
        tokenizer = Mock()
        pieces = ["", "先看", "看", "课", "题", "。"]
        tokenizer.decode.side_effect = lambda ids: "".join(pieces[i] for i in ids)
        for best, other, gap, retry in (
            (2, 3, 0, True), (3, 2, 0, True), (2, 3, 0.125, False),
            (3, 4, 0, False), (2, 5, 0, False), (2, 0, 0, False),
        ):
            with self.subTest(best=best, other=other):
                choices = [(0, 0, 0), (1, 0, 1), (best, other, gap), (4, 0, 1)]
                tokens = [0, 1, best, 4]
                verify = Mock(return_value=True)
                result = mlx_decode._verify_close_word(tokenizer, tokens, 1, choices, "先看看题", verify)
                if retry:
                    self.assertEqual(result, [0, 1, other, 4])
                    verify.assert_called_once_with([0, 1], best, other, 4)
                else:
                    verify.assert_not_called()
                    self.assertIs(result, tokens)

    def test_scalar_check_branches_from_the_start_of_the_batch(self):
        cache = SimpleNamespace(offset=9, keys=[np.arange(18).reshape(1, 1, 9, 2)],
                                values=[np.arange(18, 36).reshape(1, 1, 9, 2)])
        fork = mlx_decode._cache_prefix(cache, 5)
        self.assertEqual(fork.offset, 5)
        np.testing.assert_array_equal(fork.keys[0], cache.keys[0][:, :, :5])
        np.testing.assert_array_equal(fork.values[0], cache.values[0][:, :, :5])
        fork.keys[0] = np.zeros_like(fork.keys[0])
        fork.offset += 1
        self.assertEqual(cache.offset, 9)
        self.assertEqual(cache.keys[0].shape[2], 9)
        for length in (-1, 10):
            with self.assertRaises(ValueError):
                mlx_decode._cache_prefix(cache, length)

    def test_scalar_check_updates_penalty_and_stops_at_first_rejected_guess(self):
        ids = [1, 2, 3, 4]
        wins, runners = [2, 3, 4, 5], [5, 6, 7, 8]
        gaps, penalties = [2.0, 0.25, 0.125, 0.0], [0, 0, 0]
        replay = Mock(return_value=(6, 3, 0.5, 0.5))
        mlx_decode._check_close_calls(ids, wins, runners, gaps, penalties, lambda _: "字", replay)
        replay.assert_called_once_with(ids, 1)
        self.assertEqual(wins, [2, 6, 4, 5])
        self.assertEqual(runners, [5, 3, 7, 8])
        self.assertEqual(gaps, [2.0, 0.5, 0.125, 0.0])
        self.assertEqual(penalties, [0, 0.5, 0])

    def test_scalar_check_skips_punctuation_and_needs_no_penalty_after_last_guess(self):
        ids, wins, penalties = [1, 2], [2, 3], [0.0]
        replay = Mock(return_value=(4, 3, 0.25, None))

        def decode(tokens):
            return "。" if tokens == [5] else "字"

        mlx_decode._check_close_calls(ids, wins, [5, 4], [0.0, 0.0], penalties, decode, replay)
        replay.assert_called_once_with(ids, 1)
        self.assertEqual(wins, [2, 4])
        self.assertEqual(penalties, [0.0])

    def test_opening_proposes_one_long_token_with_four_matching_characters(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [71, 29]
        tokenizer.decode.return_value = "望远镜"
        propose = mlx_decode._proposals
        self.assertEqual(propose(tokenizer, "今天用望远镜看", "今天用", opening=True), [])
        self.assertEqual(propose(tokenizer, "同学们使用望远镜看", "大家使用", opening=True), [])
        self.assertEqual(propose(tokenizer, "大家使用望远镜看", "大家使用", opening=True), [71])
        tokenizer.decode.return_value = "望远"
        self.assertEqual(propose(tokenizer, "大家使用望远镜看", "大家使用", opening=True), [])
        self.assertEqual(propose(tokenizer, "大家使用望远镜看", "大家使用", opening=False), [71, 29])
        tokenizer.encode.return_value = []
        self.assertEqual(propose(tokenizer, "", "大家使用", opening=True), [])

    def test_one_character_extension_needs_an_exact_right_anchor(self):
        choose = mlx_decode._prefer_full_word
        draft = "大家使用望远镜观察"
        self.assertTrue(choose(draft, "大家使用", "望远", "望远镜", "观察到", 1.5))
        for after in ("看", "镜片", "，", "1", ""):
            self.assertFalse(choose(draft, "大家使用", "望远", "望远镜", after, 0.5))
        self.assertFalse(choose(draft, "大家使用", "望", "望远镜", "观察", 0.0))
        self.assertFalse(choose(draft, "大家使用", "望远", "望远镜", "观察", 2.0))
        self.assertFalse(choose("选项有第三个答案", "选项有", "第", "第三个", "答案", 0.5))
        self.assertFalse(choose("结果是不可导函数", "结果是", "不", "不可导", "函数", 0.5))

    def test_complete_only_close_locally_anchored_words(self):
        choose = mlx_decode._prefer_full_word
        self.assertTrue(choose("今天继续学习概率论的内容", "今天继续学习", "概率", "概率论", "的", 0.75))
        self.assertFalse(choose("今天继续学习概率论", "今天继续学习", "概率", "概率论", "。", 0.75))
        self.assertFalse(choose("大家看看望远镜", "大家看看", "望", "望远镜", "的", 2.5))
        self.assertTrue(choose("讲慢一点吧", "讲慢", "一", "一点", "吧", 0.5))
        for draft, prefix, best, proposed, following, margin in (
            ("今天学习概率论的内容", "今天学习", "概率", "概率论", "的", 2.0),
            ("明天继续概率论的内容", "今天学习", "概率", "概率论", "的", 0.1),
            ("学习概率论学习概率论", "学习", "概率", "概率论", "学", 0.1),
            ("今天学习概率论", "学习", "概率", "概率论", "论", 0.1),
            ("今天学习概率论", "学习", "几何", "概率论", "。", 0.1),
            ("章节第三题", "章节", "第", "第三", "题", 0.1),
            ("答案一点三", "答案", "一", "一点", "三", 0.1),
            ("答案一点五", "答案", "一", "一点", "5", 0.1),
            ("答案一点三", "答案", "一", "一点", "。", 0.1),
            ("下午一点开会", "下午", "一", "一点", "开会", 0.1),
            ("下午一点五", "下午", "一", "一点", "吧", 0.1),
            ("现在十一点", "现在十", "一", "一点", "。", 0.1),
            ("举例两个问题", "举例", "两", "两个", "问题", 0.1),
            ("数值三倍", "数值", "三", "三倍", "。", 0.1),
            ("结果不成立", "结果", "不", "不成立", "。", 0.1),
            ("学生不应该", "学生", "不", "不应该", "说", 0.1),
            ("证明并非如此", "证明", "并", "并非", "如此", 0.1),
            ("这是cuda", "这是", "cu", "cuda", "。", 0.1),
        ):
            with self.subTest(proposed=proposed, draft=draft):
                self.assertFalse(choose(draft, prefix, best, proposed, following, margin))

    def test_accepting_a_scored_extension_keeps_its_cache_prefix(self):
        steps = iter([([1], []), ([2, 4, 5, 6], [1.0, 0.0, 8.0]), ([9], [])])
        calls = []
        trimmed = []

        def propose(tokens):
            return [3, 4, 7] if tokens == [1] else []

        def prefer(tokens, best, proposal, following, margin):
            calls.append((tokens.copy(), best, proposal, following, margin))
            return True

        tokens = mlx_decode._generate(lambda ids: next(steps), propose, trimmed.append, {9}, 12, prefer)
        self.assertEqual(tokens, [1, 3, 4, 5, 9])
        self.assertEqual(calls, [([1], 2, 3, 4, 1.0)])
        self.assertEqual(trimmed, [1])

    def test_unique_suffix_and_duplicate_in_proposal_only(self):
        self.assertEqual(mlx_decode._continuation("我们看看下一行", "请注意我们看"), "下一行")
        self.assertEqual(mlx_decode._continuation("今天下午今天晚上", "今天"), "")
        self.assertEqual(mlx_decode._continuation("同学们", "早上好"), "")
        self.assertEqual(mlx_decode._continuation("第一句", ""), "")
        self.assertEqual(mlx_decode._continuation("第一句", "第"), "")

    def test_unsupported_versions_use_native_decoder(self):
        self.assertFalse(mlx_decode.supported(object()))
        model = type("Model", (), {"__module__": "qwen3_asr_mlx.model"})()
        with patch.object(mlx_decode, "version", return_value="0.3.0"):
            self.assertTrue(mlx_decode.supported(model))
        with patch.object(mlx_decode, "version", return_value="0.4.0"):
            self.assertFalse(mlx_decode.supported(model))

    def test_cache_rollback_and_exact_greedy_result(self):
        rng = random.Random(17)
        for _ in range(200):
            # The oracle indexes by the number of tokens *actually cached*.
            # Any stale or over-trimmed positions change the next prediction.
            limit = rng.randrange(1, 65)
            target = [rng.randrange(1, 6) for _ in range(rng.randrange(70))] + [0]
            cache = []

            def step(ids):
                if not ids:
                    return target[:1], []
                self.assertLessEqual(len(ids), 5)
                self.assertEqual(cache + ids[:1], target[:len(cache) + 1])
                start = len(cache) + 1
                cache.extend(ids)
                return (target + [99] * 5)[start:start + len(ids)], []

            def trim(count):
                self.assertGreater(count, 0)
                del cache[-count:]

            def propose(tokens):
                end = len(tokens) + rng.randrange(6)
                return target[len(tokens):end] + [rng.randrange(1, 6) for _ in range(6)]

            received = mlx_decode._generate(step, propose, trim, {0}, limit)
            self.assertEqual(received, target[:limit])
            self.assertEqual(cache, received[:-1])

    def test_repetition_and_end_of_sentence_are_model_decisions(self):
        steps = iter([[7], [7, 7, 9, 22, 23]])
        removed = []
        out = mlx_decode._generate(lambda ids: (next(steps), []), lambda _: [7, 7, 7, 7],
                                   removed.append, {8, 9}, 128)
        self.assertEqual(out, [7, 7, 7, 9])
        self.assertEqual(removed, [2])

    def test_invalid_prediction_shape_cannot_spin_or_skip_tokens(self):
        self.assertEqual(mlx_decode._generate(None, None, None, {}, 0), [])
        for batch in ([], [1], [1, 2, 3]):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                steps = iter([[1], batch])
                mlx_decode._generate(lambda _: (next(steps), []), lambda _: [3],
                                     self.fail, {9}, 20)
