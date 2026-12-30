"""Near ties resolved without seeding the utterance model with a proposed word."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_decode as md


class Ties(unittest.TestCase):
    def setUp(self):
        self.prefix = [""] * 3 + list("现在同学们都可以看一下这张图片")
        self.win = SimpleNamespace(tokenizer=SimpleNamespace(decode="".join),
                                   context="", predicts=Mock(return_value=True))

    def choose(self, previous, alternative, suffix, draft, margin=.25, first=None):
        tokens = self.prefix + previous + suffix + [""]
        choices = [(t, t, 10.) for t in tokens]
        choices[len(self.prefix)] = (first or previous[0], alternative, margin)
        return md._stabilize(self.win, tokens, 3, choices, draft)

    def test_whole_word_rejoins_both_following_tokens(self):
        args = (["显", "示"], "显微镜", ["下面", "，", "我们"], "一张图片显微镜镜下面")
        current = self.prefix + args[0] + args[2] + [""]
        self.assertEqual(self.choose(*args), self.prefix + ["显微镜"] + args[2] + [""])
        self.win.predicts.assert_called_once_with(self.prefix, ["显微镜", "下面", "，"])
        self.win.predicts.return_value = False
        self.assertEqual(self.choose(*args), current)

    def test_draft_end_must_agree_including_four_syllables(self):
        args = (["呢"], "的", ["？"])
        expected = self.prefix + ["呢", "？", ""]
        for d in ("条图片的", "图片的", "这张图片的老师"):
            self.assertEqual(self.choose(*args, d), expected)
        self.win.predicts.assert_not_called()
        self.assertEqual(self.choose(*args, "这张图片的"), self.prefix + ["的", "？", ""])

    def test_no_lost_words_changed_operators_or_guesses_without_support(self):
        for old, new, draft in (
            (["来", "了"], "来过", "图片来过之后"),
            (["需", "要"], "需要的", "图片需要的之后"),
            (["带"], "拿", "图片拿之前"),
            (["带"], "不", "图片不之后"),
            (["带"], "三", "图片三之后"),
            (["带"], "拿", "图片拿之后图片拿之后"),
            (["带"], "拿", "图片带之后图片拿之后"),
            (["用", "用"], "用得上", "图片用得上之后"),
        ):
            suffix = ["之后", "还要"]
            self.assertEqual(self.choose(old, new, suffix, draft), self.prefix + old + suffix + [""])
        self.win.predicts.assert_not_called()

    def test_scores_must_belong_to_same_step_and_be_finite(self):
        args = (["拿"], "放", ["之后", "，"], "图片放之后")
        for values in ({"margin": float("nan")}, {"margin": .5}, {"margin": -.1}, {"first": "去"}):
            self.choose(*args, **values)
        self.win.context = "放"
        self.choose(*args)
        self.win.predicts.assert_not_called()
