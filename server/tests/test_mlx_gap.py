"""Exercise local omission checks without loading a model or reading recordings."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio import SAMPLE_RATE
from mlx_gap import verify_gap


class GapTests(unittest.TestCase):
    def check(self, listen, *, text="大家准备好。接着讲课文。", draft="大家准备好请听接着讲课文",
              prefix="大家准备好。", best="接着", runner="听", margin=0.5, seconds=15):
        pieces = [prefix, best, runner]
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids: "".join(pieces[i] for i in ids)
        return verify_gap(
            text, draft, seconds * SAMPLE_RATE, lambda *args: (listen(*args), (1, 2)), tokenizer,
            [0, 1], [(0, 0, 25), (1, 2, margin)],
        )

    def test_preserves_the_original_punctuation_and_only_adds_what_was_heard(self):
        listen = Mock(side_effect=["大家准备好，听，接着讲课文。", "请大家准备好。听，接着讲课文了。"])
        self.assertEqual(self.check(listen), "大家准备好。听，接着讲课文。")
        self.assertEqual([call.args[-1] for call in listen.call_args_list], [(), (1, 2)])
        spans = [call.args[:2] for call in listen.call_args_list]
        self.assertEqual([b - a for a, b in spans], [5 * SAMPLE_RATE, 6 * SAMPLE_RATE])
        self.assertTrue(all(0 <= a < b <= 15 * SAMPLE_RATE for a, b in spans))

    def test_no_probe_without_draft_anchors_and_a_local_runner(self):
        for change in (
            {"draft": ""}, {"draft": "大家准备好听接着讲课文"}, {"draft": "大家准备好不用接着讲课文"},
            {"draft": "大家准备好三个接着讲课文"}, {"draft": "大家准备好请听接着讲课文" * 2},
            {"draft": "大家准备好听听接着讲课文"}, {"prefix": "不同的上下文。"},
            {"runner": "写"}, {"best": "后面"}, {"margin": 2.125}, {"seconds": 8},
        ):
            with self.subTest(change=change):
                listen = Mock()
                self.assertEqual(self.check(listen, **change), "大家准备好。接着讲课文。")
                listen.assert_not_called()

    def test_disagreement_loop_or_unrelated_continuation_keeps_source(self):
        good = "大家准备好，听，接着讲课文。"
        for other in ("", "大家准备好，接着讲课文。", "大家准备好，听写，接着讲课文。",
                      "大家准备好，请听，接着讲课文。", "大家准备好，听，后面讲新课。", good * 2):
            with self.subTest(other=other):
                listen = Mock(side_effect=[good, other])
                self.assertEqual(self.check(listen), "大家准备好。接着讲课文。")
                self.assertEqual(listen.call_count, 2)

    def test_do_not_insert_an_ordinary_word_inside_a_phrase(self):
        text = "大家准备好接着讲课文。"
        listen = Mock(return_value="大家准备好，听，接着讲课文。")
        self.assertEqual(self.check(listen, text=text), text)
        listen.assert_not_called()

    def test_self_repair_requires_a_repeated_onset_and_the_entire_longer_phrase(self):
        text = "先来了解环境保护措施。"
        settings = dict(text=text, draft="先来了解环保和境保护措施", prefix="先来了解",
                        best="环境", runner="环保")
        good = "先来了解环保和保护措施。"
        self.assertEqual(self.check(Mock(return_value=good), **settings), good)
        for variant in ("先来了解环保保护措施。", "先来了解环保及保护措施。", text):
            with self.subTest(variant=variant):
                self.assertEqual(self.check(Mock(return_value=variant), **settings), text)

    def test_clipped_draft_must_match_a_new_onset_and_next_syllable(self):
        text = "请大家听好，学习时间已经到了。"
        settings = dict(text=text, draft="请大家听好好前的课学习时间已经到了",
                        prefix="请大家听好，", best="学习", runner="目")
        heard = "大家听好，目前的学习时间已经到了。"
        listen = Mock(return_value=heard)
        self.assertEqual(self.check(listen, **settings), "请大家听好，目前的学习时间已经到了。")
        for call in listen.call_args_list:
            self.assertEqual(call.args[2], [0])
            self.assertEqual(call.args[3], "学习时间已")
        for words in ("眼前的", "目前", "目的是", "目前一", "目前不", "目前，的", "目前们们"):
            with self.subTest(words=words):
                self.assertEqual(self.check(Mock(return_value=heard.replace("目前的", words)), **settings), text)
        short = dict(settings, draft="请大家听好该前的课学习时间已经到了")
        reader = Mock()
        self.assertEqual(self.check(reader, **short), text)
        reader.assert_not_called()

    def test_two_possible_gaps_are_ambiguous(self):
        listen = Mock()
        text = "大家准备好。接着讲课文。我们复习知识。"
        draft = "大家准备好请听接着讲课文接下来我们复习知识"
        self.assertEqual(self.check(listen, text=text, draft=draft), text)
        listen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
