"""A matching pronunciation can request a blind read but cannot settle a spelling."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_evidence import _homophone_span
from mlx_crops import _anchored, read_between
from audio import SAMPLE_RATE


TEXT = "同学注意植备的图在这里。"
DRAFT = "同学注意植背的图在这里"
PAST = (("植被分布情况", "植备分布情况"),)


@unittest.skipUnless(importlib.util.find_spec("pypinyin"), "needs pronunciation dictionary")
class HistoryTests(unittest.TestCase):
    def test_read_trigger_does_not_contain_the_proposed_answer(self):
        span = _homophone_span(TEXT, DRAFT, PAST)
        self.assertEqual(span.context(TEXT), ("注意", "的图", 4 / len(TEXT)))
        self.assertEqual(span.apply(TEXT, "植被"), TEXT.replace("植备", "植被"))
        for answer in ("", "植背", "被", "注意植被的图", "植被。", None):
            self.assertEqual(span.apply(TEXT, answer), TEXT)

    def test_require_unique_flanks_same_tone_and_no_competing_history(self):
        for text, draft, history, protected in (
            (TEXT, DRAFT, (), ()),
            (TEXT, DRAFT, (("植被分布情况", "植备特征"),), ()),
            (TEXT, DRAFT, PAST + (("植背", "植背"),), ()),
            (TEXT, DRAFT, PAST + (("植倍覆盖率", "植备覆盖率"),), ()),
            (TEXT, DRAFT, PAST, ("植备",)),
            (TEXT, DRAFT, PAST, ("备的图",)),
            (TEXT, DRAFT, PAST, ("植被",)),
            (TEXT, DRAFT.replace("背", "杯"), PAST, ()),
            (TEXT, DRAFT + DRAFT, PAST, ()),
            (TEXT, TEXT, PAST, ()),
            (TEXT.replace("备", "，备"), DRAFT, PAST, ()),
            (TEXT.replace("的图", "，的图"), DRAFT, PAST, ()),
            (TEXT.replace("备", "不"), DRAFT, PAST, ()),
            (TEXT, DRAFT.replace("背", "八"), PAST, ()),
        ):
            with self.subTest(text=text, draft=draft, prior=history, protected=protected):
                self.assertIsNone(_homophone_span(text, draft, history, protected))


class UnpromptedTests(unittest.TestCase):
    def test_ambiguous_or_contradictory_votes_keep_original(self):
        line = "分析植被数据"
        def read(lines):
            return _anchored(lines, "分析", "数据")
        self.assertEqual(read([line] * 3 + [""]), "植被")
        self.assertEqual(read([line] * 2 + ["其他", ""]), "")
        self.assertEqual(read([line] * 3 + [line * 2]), "")
        self.assertEqual(read([line] * 3 + ["分析植背数据"]), "")

    def test_edges_are_shifted_within_real_audio_and_no_prompt_is_passed(self):
        signal = np.linspace(.05, .8, SAMPLE_RATE * 15, dtype="f")
        w = SimpleNamespace(audio=signal)
        for pos in (0., .5, 1.):
            with patch("mlx_crops.read_clips", return_value=["分析植被数据"] * 4) as decode:
                self.assertEqual(read_between(w, "分析", "数据", pos), "植被")
                self.assertEqual(decode.call_args.kwargs, {})
                actual, clips, limit = decode.call_args.args
                self.assertIs(actual, w)
                self.assertEqual((len(clips), limit), (4, 12))
                for x in clips:
                    self.assertEqual(x.shape, (4 * SAMPLE_RATE,))
                    self.assertGreaterEqual(x.min(), signal.min())
                    self.assertLessEqual(x.max(), signal.max())
