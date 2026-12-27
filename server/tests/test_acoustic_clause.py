"""Check short free readings and time-local negative controls without model weights."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic_timeline import Peak, Reading, fill_gaps, may_need_confirmation
from audio import SAMPLE_RATE
from mlx_window import letters
from mlx_decode import _clause_rival
import mlx_crops


def evidence(text, *, shift=0):
    words = letters(text)
    return Reading(len(words) * 5, tuple(Peak(c, 2 + shift + i * 5, -.2, 2)
                                        for i, c in enumerate(words)))


class ClauseTests(unittest.TestCase):
    def setUp(self):
        self.text = "现在听这道题的条件，按照顺序填写答题卡。"
        self.found = self.text.replace("，", "，接着")
        self.read = Mock(return_value=True)

    def check(self, found, *, second=None, raw=None):
        text = raw or self.text
        tokens = list(text)
        return fill_gaps(text, evidence(found), "第一份记录", SimpleNamespace(decode="".join, encode=list),
                         tokens, [(c, c, 10) for c in tokens],
                         confirm=lambda: second or evidence(found), listen=self.read)

    def test_only_a_confirmed_insert_after_the_break_preserves_the_old_punctuation(self):
        self.assertTrue(may_need_confirmation(letters(self.text), evidence(self.found), "", opening=True))
        self.assertEqual(self.check(self.found), self.found)
        self.read.assert_called_once()
        a, b, left, word, right = self.read.call_args.args
        self.assertTrue(0 < a < b < 1)
        self.assertEqual((left, word, right), ("的条件", "接着", "按"))
        self.read.return_value = False
        self.assertEqual(self.check(self.found), self.text)

    def test_a_time_mismatch_or_changed_negation_quantity_or_operator_vetoes_the_patch(self):
        self.assertEqual(self.check(self.found, second=evidence(self.found, shift=3)), self.text)
        for word in ("不是", "不可", "必须", "至少", "低于", "三次", "随随"):
            self.assertEqual(self.check(self.found.replace("接着", word)), self.text)
        self.assertEqual(self.check(self.found, second=evidence(self.text)), self.text)
        self.read.assert_not_called()

    def test_single_syllable_keeps_both_original_flanks_and_avoids_a_number(self):
        found = self.text.replace("，", "，请")
        self.assertEqual(self.check(found), found)
        self.read.assert_called_once()
        self.read.reset_mock()
        self.assertEqual(self.check(self.text.replace("，", "，三")), self.text)
        self.read.assert_not_called()

    def test_muting_must_remove_the_phrase_and_leave_original_pcm_untouched(self):
        x = np.arange(10 * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        audio = np.sin(x * 1620) * (.5 + .48 * np.sin(x * 47))
        original = audio.copy()
        w = SimpleNamespace(audio=audio)
        yes, lead, other = "条件接着按", "条件接着接", "条件之后按"
        for voiced, controls, verdict in (
            ([yes] * 4, [other] * 4, True),
            ([yes, lead, lead, other], [other] * 4, True),
            ([yes] * 4, [other, other, yes, other], False),
            ([yes] * 4, ["接着", other, other, other], False),
            ([lead] * 4, [other] * 4, False),
            ([yes, yes, other, other], [other] * 4, False),
        ):
            with self.subTest(voiced=voiced, controls=controls):
                lines = [line for pair in zip(voiced, controls) for line in pair]
                with patch.object(mlx_crops, "read_clips", return_value=lines) as read:
                    self.assertEqual(mlx_crops.confirm_clause(w, .3, .34, "的条件", "接着", "按"), verdict)
                    read.assert_called_once()
                    clips = read.call_args.args[1]
                    self.assertEqual(len(clips), 8)
                    self.assertEqual(len({len(c) for c in clips}), 1)
                    self.assertTrue(all(np.std(x) > .1 for x in clips[::2]))
                    self.assertGreater(np.sum(clips[1] == 0), SAMPLE_RATE // 4)
        np.testing.assert_array_equal(audio, original)
        for a, b in ((0, .01), (.3, .6), (.4, .4), (.3, .301), (-.1, .01), (.99, 1)):
            self.assertFalse(mlx_crops.confirm_clause(w, a, b, "的条件", "接着", "按"))

    def test_greedy_batch_stops_each_row_independently(self):
        def embed(ids):
            return np.zeros((*ids.shape, 4))

        w = SimpleNamespace(
            mx=np, decoder=SimpleNamespace(embed_tokens=embed), header=[9], eos={8},
            tokenizer=SimpleNamespace(decode=lambda ids: "".join("课程示例"[i] for i in ids)),
            condition=Mock(return_value=np.zeros((2, 5, 4))), new_cache=Mock(),
            hidden=Mock(return_value=np.zeros((2, 1, 4))),
            ranker=SimpleNamespace(rank=Mock(side_effect=[
                ([0, 2], [], [], []), ([8, 3], [], [], []), ([1, 8], [], [], []),
            ])),
        )
        features = np.zeros((2, 4, 4))
        with patch.object(mlx_crops, "_features", return_value=features):
            self.assertEqual(mlx_crops.read_clips(w, [b"1", b"2"], 5), ["课", "示例"])
        w.condition.assert_called_once_with(features, w.header, context=None)
        self.assertEqual(w.ranker.rank.call_count, 3)
        for clips in ([], [b"1", b"22"], [b"1"] * 9):
            with self.assertRaises(ValueError):
                mlx_crops.read_clips(w, clips, 5)

    def test_dc_silence_and_submerged_word_skip_gpu_checks(self):
        audio = np.zeros(4 * SAMPLE_RATE, dtype="f")
        for level in (0., .0001, .999):
            audio[:] = level
            self.assertFalse(mlx_crops._audible(audio, 4000, 14000))
        audio[::2] = -.2
        audio[1::2] = .2
        self.assertTrue(mlx_crops._audible(audio, 4000, 14000))
        audio[4000:13000] *= .01
        with patch.object(mlx_crops, "read_clips") as read:
            self.assertFalse(mlx_crops.confirm_clause(SimpleNamespace(audio=audio),
                                                      .07, .21, "的条件", "接着", "按"))
            read.assert_not_called()

    def test_sustained_tones_and_stationary_noise_veto_an_insert(self):
        rng = np.random.default_rng(7)
        t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        tone = .5 * np.sin(2 * np.pi * 430 * t)
        noise = rng.normal(0., .2, SAMPLE_RATE).astype("f")
        for x in (tone, noise, np.zeros_like(t)):
            self.assertFalse(mlx_crops._changing_spectrum(x))
        self.assertTrue(mlx_crops._changing_spectrum(noise * (.5 + .47 * np.sin(36 * t))))
        with patch.object(mlx_crops, "read_clips") as read:
            self.assertFalse(mlx_crops.confirm_clause(
                SimpleNamespace(audio=tone), .2, .7, "的条件", "接着", "按"))
            read.assert_not_called()

    def test_fixed_tones_between_short_fft_bins_do_not_count_as_speech(self):
        t = np.arange(round(.18 * SAMPLE_RATE)) / SAMPLE_RATE
        for freq in (75, 125, 175, 225, 441.25, 570.3, 4000.5):
            for phase in (0., .5, 1.):
                tone = (.12 * np.sin(2 * np.pi * freq * t + phase)).astype("f")
                self.assertFalse(mlx_crops._changing_spectrum(tone))

    def test_rival_must_be_the_whole_word_at_one_unambiguous_onset(self):
        tok = SimpleNamespace(decode="".join)
        tokens = ["说明", "的条件", "，", "按", "要求"]
        choices = [(t, t, 10) for t in tokens]
        choices[3] = ("按", "接着", 4)

        def accepted():
            return _clause_rival(tok, tokens, choices, "的条件", "接着", "按")

        self.assertTrue(accepted())
        for bad in (("按", "接", 4), ("按", "接着", 9), ("按", "接着", float("nan")),
                    ("看", "接着", 4)):
            choices[3] = bad
            self.assertFalse(accepted())
        choices[3] = ("按", "接着", 4)
        tokens *= 2
        choices *= 2
        self.assertFalse(accepted())
