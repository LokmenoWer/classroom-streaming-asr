"""Adversarial phrase checks. Deliberately no recorded lecture text or audio."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_disputes as ad
from acoustic_timeline import Peak, Reading
from audio import SAMPLE_RATE
from semantic import normalize_words


def peaks(words, delta=0, prob=-.03):
    chars = normalize_words(words)
    return Reading(200, tuple(Peak(c, 10 + 3 * i + delta, prob, 3) for i, c in enumerate(chars)))


class DisputeTests(unittest.TestCase):
    def setUp(self):
        self.lead, self.tail = "我们观察", "实验结果"
        self.orig, self.target = "形态", "动态"
        self.old = self.lead + "，变化" + self.tail
        self.new = self.lead + "，动态" + self.tail
        self.view = normalize_words(self.new)
        self.win = SimpleNamespace(tokenizer=SimpleNamespace(decode="".join),
                                   audio=np.random.default_rng(1024).normal(size=12*SAMPLE_RATE).astype("f"),
                                   context="课堂笔记")
        self.win.audio *= 1 + .93 * np.sin(np.arange(self.win.audio.size) * (2 * np.pi * 9 / SAMPLE_RATE))

    def check(self, *, choices=None, tokens=None, text=None, draft="语音草稿", second=None,
              first=None, heard=None, masked=None, expect=None, count=0):
        tokens = tokens or [self.lead, "，", "变化", self.tail]
        text = self.old if text is None else text
        if choices is None:
            choices = [(t, self.target if t == "变化" else t, .25) for t in tokens]
        confirm = Mock(return_value=second or peaks(self.new))
        lines = heard if heard is not None else [self.view] * 4
        masks = masked if masked is not None else [self.lead + self.tail] * 4
        with patch.object(ad, "read_clips", return_value=lines + masks) as reader:
            actual = ad.resolve_dispute(
                self.win, text, first or peaks(self.new), draft, tokens, choices, confirm)
        self.assertEqual(text if expect is None else expect, actual)
        self.assertEqual(reader.call_count, count)

    def test_complete_read_and_ablation_required(self):
        self.check(expect=self.new, count=1)
        self.check(heard=[self.view] * 3 + ["变动"], count=1)
        self.check(masked=["", "动态", "", ""], count=1)
        self.check(heard=[self.view + self.view] * 4, count=1)
        self.check(draft=normalize_words(self.old))
        self.check(first=peaks(self.new, prob=-.36))
        self.check(second=peaks(self.new, delta=5))
        self.check(second=peaks(self.new + self.new))
        self.check(first=peaks(self.new + self.new))
        self.check(text=self.old.replace("变化", "变，化"))
        self.check(text=self.old.replace("变化", "转变"))
        self.win.context = "提到动态"
        self.check()

    def test_split_token_preserves_both_peaks(self):
        tokens = [self.lead, "，", "变", "化", self.tail]
        ks = [(x, {"变":"动", "化":"态"}.get(x, x), 1.) for x in tokens]
        self.check(tokens=tokens, choices=ks, expect=self.new, count=1)
        ks[3] = ("化", "态", 6.)
        self.check(tokens=tokens, choices=ks)
        ks[3] = ("别", "态", .1)
        self.check(tokens=tokens, choices=ks)
        self.win.audio.fill(0.)
        self.check()

    def test_negation_number_and_modifier_protection(self):
        for phrase in ("四季", "禁止", "未知", "至少", "必须", "不会", "不等"):
            self.target = phrase
            self.new = self.lead + "，" + phrase + self.tail
            self.view = normalize_words(self.new)
            self.check()
        self.assertFalse(ad._safe("数量", "大约", "至多", "半个", ""))
        self.assertFalse(ad._safe("就是", "不能", "允许", "经过", ""))

    def test_linked_changes_need_independent_negative_controls(self):
        tokens = [self.lead, "频谱", "，", "出现", "抖动", self.tail]
        text = "".join(tokens)
        ctc = self.lead + "频率出现装" + self.tail
        desired = self.lead + "频率，出现撞击" + self.tail
        choices = [(x, {"频谱":"频率", "抖动":"装置"}.get(x, x), .25) for x in tokens]
        full = normalize_words(desired)
        votes = [full] * 3 + ["出现撞击" + self.tail]
        kwargs = dict(tokens=tokens, choices=choices, text=text, draft="出现", first=peaks(ctc),
                      second=peaks(ctc), heard=votes)
        self.check(**kwargs, expect=desired, count=1)
        self.check(**kwargs, masked=["", "频率", "", ""], count=1)
        self.check(**kwargs, masked=["", "", "撞击", ""], count=1)
        self.check(**dict(kwargs, heard=[full] * 3 + ["出现震动" + self.tail]), count=1)
        self.check(**dict(kwargs, heard=[full.replace("撞击", "跳动")] * 4), count=1)
        self.check(**dict(kwargs, draft="出现抖动实验"), count=1)
        self.check(**dict(kwargs, draft="消失"))
        self.check(**dict(kwargs, second=peaks(ctc.replace("装", "乱"))))
