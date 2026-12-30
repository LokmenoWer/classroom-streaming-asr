"""Adversarial acoustic alignments, with no lesson transcripts or model files."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic_timeline import Peak, Reading, coverage, fill_gaps
from audio import SAMPLE_RATE
from mlx_decode import _check_span, _verify_extension
from semantic import normalize_words


def reading(phrase, *, prob=-.02, margin=4, shift=0):
    s = normalize_words(phrase)
    return Reading(5 * len(s), tuple(
        Peak(ch, 2 + i * 4 + shift, prob, margin) for i, ch in enumerate(s)
    ))


def fill(old, new, draft="其他的草稿", *, main=None, second=None, alt=None, **options):
    tokens = list(old)
    choices = [(ch, ch, 9) for ch in tokens]
    for i, other in (alt or {}).items():
        choices[i] = (tokens[i], other, .25)
    tk = SimpleNamespace(decode="".join)
    return fill_gaps(old, main or reading(new), draft, tk, tokens, choices, confirm=(lambda: second) if second else None, **options)


LEFT = "请同学们认真观察"
RIGHT = "实验现象然后记录"


class GapTests(unittest.TestCase):
    def test_direct_peak_and_draft_cannot_override_a_dropout_or_hiss(self):
        old = LEFT + "，" + RIGHT
        new = LEFT + "啊，" + RIGHT
        track = reading(new)
        peak = track.peaks[len(LEFT)].frame
        count = 4 * SAMPLE_RATE
        t = np.arange(count) / SAMPLE_RATE
        voiced = np.sin(2 * np.pi * (145 * t + 8 * t ** 2))
        voiced *= .035 + .028 * np.sin(2 * np.pi * 9 * t)
        self.assertEqual(fill(old, new, new, signal=voiced), new)
        for stop in (0., np.nan):
            dropout = voiced.copy()
            mid = (peak + 1) * SAMPLE_RATE * 6 // 100
            dropout[mid - 640:mid + 640] = stop
            self.assertEqual(fill(old, new, new, signal=dropout), old)
        for noise in (np.zeros(count), np.sin(2 * np.pi * 175 * t) * .05,
                      np.random.default_rng(34).normal(0, .06, size=count), voiced[:1600]):
            self.assertEqual(fill(old, new, new, signal=noise), old)
            self.assertEqual(fill(old, new, alt={len(LEFT): "啊"}, signal=noise), old)

    def test_insertion_requires_independent_evidence_and_preserves_punctuation(self):
        old = LEFT + "，" + RIGHT + "。"
        new = LEFT + "啊，" + RIGHT + "。"
        self.assertEqual(fill(old, new, new), new)
        self.assertEqual(fill(old, new), old)
        self.assertEqual(fill(old, new, old), old)
        self.assertEqual(fill(old, new, new + new), old)
        self.assertEqual(fill(old, new, new, context="观察啊"), old)
        self.assertEqual(fill(old, new, alt={len(LEFT): "啊"}), new)
        self.assertEqual(fill(old, new, new, main=reading(new, prob=-.8)), old)
        self.assertEqual(fill(old, new, new, main=reading(new, margin=.05)), old)
        self.assertEqual(fill(new, new, new), new)
        self.assertEqual(fill(old, new.replace("啊", "的"), LEFT + "的" + RIGHT), old)

    def test_bad_frames_and_bad_certainty_are_ignored(self):
        old, new = LEFT + RIGHT, LEFT + "的" + RIGHT
        track = reading(new)
        i = len(LEFT)
        for change in (
            dict(logp=1), dict(logp=float("nan")), dict(margin=-2), dict(margin=float("inf")),
            dict(frame=track.peaks[i - 1].frame), dict(frame=track.peaks[i + 1].frame + 1),
        ):
            row = list(track.peaks)
            row[i] = row[i]._replace(**change)
            invalid = Reading(track.frames, tuple(row))
            self.assertEqual(fill(old, new, new, main=invalid), old)
        self.assertFalse(list(coverage(old, Reading(2, track.peaks))))
        self.assertFalse(list(coverage(old, Reading(1, ()))))
        self.assertFalse(list(coverage("课" * 513, track)))

    def test_safeguards_for_negation_numbers_operators_and_letter_names(self):
        old = LEFT + RIGHT
        for extra in ("不", "无", "三", "7", "A", "第二", "至少", "必须", "禁", "非", "几"):
            with self.subTest(extra=extra):
                new = LEFT + extra + RIGHT
                self.assertEqual(fill(old, new, new), old)
        for before, extra, after in (("温度小", "于", "正常值"), ("高度三", "米", "左右"),
                                     ("符号A", "的", "含义")):
            old = LEFT + before + after + RIGHT
            new = LEFT + before + extra + after + RIGHT
            self.assertEqual(fill(old, new, new), old)

    def test_a_new_read_cannot_remove_a_word_or_replace_one_with_its_homophone(self):
        old = LEFT + "方案" + RIGHT
        for word in ("", "方", "放暗", "设计", "方法表"):
            new = LEFT + word + RIGHT
            self.assertEqual(fill(old, new, new, second=reading(new)), old)

    def test_different_word_needs_evidence_at_the_same_time_and_on_both_sides(self):
        left = "请各位仔细观察设备运转时"
        old = left + "往" + RIGHT
        new = left + "然后把" + RIGHT
        self.assertEqual(fill(old, new), old)
        self.assertEqual(fill(old, new, second=reading(new, shift=4)), old)
        self.assertEqual(fill(old, new, second=reading(new, prob=-2)), old)
        self.assertEqual(fill(old, new, second=reading(new), context="往实"), old)
        self.assertEqual(fill(old, new, second=reading(new)), new)

    def test_two_tokenizations_must_agree_on_the_next_word(self):
        old = LEFT + "的" + RIGHT
        new = LEFT + "这些" + RIGHT
        for ok in (False, True):
            probe = Mock(return_value=ok)
            result = fill(old, new, main=reading(new, prob=-.25, margin=1.5),
                          alt={len(LEFT): "这些"}, check=probe)
            self.assertEqual(result, new if ok else old)
            probe.assert_called_once()
            self.assertEqual(probe.call_args.args[:3], (len(LEFT), len(LEFT) + 1, "这些"))

    def test_expansion_next_to_a_quantity_needs_two_reliable_anchors(self):
        for before, after in ((LEFT + "三", RIGHT), (LEFT, "五" + RIGHT)):
            old, new = before + "份" + after, before + "小组" + after
            i = len(before)
            normal = reading(new)
            probe = Mock(return_value=True)
            hints = {i: "小组"}
            self.assertEqual(fill(old, new, main=normal, alt=hints, check=probe), new)
            probe.assert_called_once()
            probe.reset_mock()
            for k in (i - 1, i + 2):
                close = normal.peaks[i].frame - 1 if k < i else normal.peaks[i + 1].frame + 1
                for change in (dict(frame=close), dict(logp=-1.), dict(margin=.1)):
                    peaks = list(normal.peaks)
                    peaks[k] = peaks[k]._replace(**change)
                    t = normal._replace(peaks=tuple(peaks))
                    self.assertTrue(list(coverage(old, t)))
                    self.assertEqual(fill(old, new, main=t, alt=hints, check=probe), old)
            probe.assert_not_called()

    def test_expanding_repeated_fragment_requires_distinct_frames_and_a_tied_ending(self):
        old = "这里就写写" + RIGHT
        new = "这里就把过程也写" + RIGHT
        hints = {3: "也"}
        self.assertEqual(fill(old, new, second=reading(new), alt=hints), new)
        self.assertEqual(fill(old, new, second=reading(new)), old)
        self.assertEqual(fill(old, new, alt=hints), old)
        self.assertEqual(fill(old, new, alt=hints, second=reading(new, shift=5)), old)
        self.assertEqual(fill(old, new, alt={3: "把"}, second=reading(new)), old)

    def test_repeated_suffix_before_a_pause_requires_term_and_alternative_read(self):
        old = "刚才讲解机械设计原理现在回到机械设计，实验部分"
        new = old.replace("设计，", "设计原理，")
        slow = reading(new.replace("实验部", "实盐布"))
        i = old.index("，") - 1
        alt = {i: "计原理"}
        self.assertEqual(fill(old, old, second=slow, alt=alt), new)
        self.assertEqual(fill(old, old, second=slow), old)
        self.assertEqual(fill(old, old, alt=alt), old)
        other = old.replace("设计原理", "设计概念")
        self.assertEqual(fill(other, other, second=slow, alt=alt), other)


class ConfirmationTests(unittest.TestCase):
    def test_check_keeps_the_real_successor_including_a_comma(self):
        tk = SimpleNamespace(encode=list, decode="".join)
        old = LEFT + "呢，" + RIGHT
        expected = tuple("部分，")
        window = SimpleNamespace(tokenizer=tk, audio=np.zeros(10 * SAMPLE_RATE, "f"),
                                 read_until=Mock(return_value=("", expected)))
        self.assertTrue(_check_span(window, old, len(LEFT), len(LEFT) + 1, "部分", 4))
        self.assertEqual(window.read_until.call_count, 2)
        for call in window.read_until.call_args_list:
            self.assertEqual(call.args[1], list(LEFT))
            self.assertEqual(call.args[3], expected)
        window.read_until.side_effect = [("", expected), ("", ())]
        self.assertFalse(_check_span(window, old, len(LEFT), len(LEFT) + 1, "部分", 4))

    def test_secondary_proposal_cannot_hide_a_verified_streaming_extension(self):
        vocab = ["", "现在", "回来", "之后", "继续", "回来了"]
        window = SimpleNamespace(context="", tokenizer=SimpleNamespace(
            decode=lambda ids: "".join(vocab[j] for j in ids)))
        old = [0, 1, 2, 3, 4, 0]
        choices = [(t, 0, 10.) for t in old]
        choices[2] = (2, 5, .5)
        args = (window, old, 1, choices, "现在回来了之后继续")
        for ok in (True, False):
            check = Mock(return_value=ok)
            new = _verify_extension(*args, check)
            self.assertEqual(new, [0, 1, 5, 3, 4, 0] if ok else old)
            check.assert_called_once_with(2, 5, 3)
        self.assertEqual(old[2], 2)


if __name__ == "__main__":
    unittest.main()
