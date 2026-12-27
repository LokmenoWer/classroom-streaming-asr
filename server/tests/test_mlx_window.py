"""GPU-free checks for the cache boundaries of Qwen's local acoustic passes."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_decode import _DecodingPass
from mlx_window import AudioWindow


class Arrays:
    array = staticmethod(np.array)
    argmax = staticmethod(np.argmax)
    eval = staticmethod(lambda *args: None)
    take_along_axis = staticmethod(np.take_along_axis)

    @staticmethod
    def put_along_axis(x, index, values, axis):
        y = x.copy()
        np.put_along_axis(y, index, values, axis)
        return y


class WindowTests(unittest.TestCase):
    def test_block_and_scalar_steps_each_update_the_offset_once_across_all_layers(self):
        window = AudioWindow.__new__(AudioWindow)
        calls = []

        def observe(inputs, state, layer_idx):
            calls.append((state.offset, layer_idx))
            return inputs + 1

        window.decoder = SimpleNamespace(layers=[observe, observe], norm=lambda x: x)
        window.mx = Arrays
        window.weight = np.eye(2)
        window.embed = lambda ids: np.array([[[v, 0] for v in ids]])
        cache = SimpleNamespace(offset=10)
        logits = window.logits(window.embed([1, 2, 3]), cache, 1)
        np.testing.assert_array_equal(logits, [[5, 2]])
        self.assertEqual(cache.offset, 13)
        logits = window.tokenwise(cache, [4, 5])
        np.testing.assert_array_equal(logits, [[7, 2]])
        self.assertEqual(calls, [(10, 0), (10, 1), (13, 0), (13, 1), (14, 0), (14, 1)])
        self.assertEqual(cache.offset, 15)

    def test_successor_check_forks_before_the_branch_without_mutating_live_cache(self):
        class Cache:
            pass

        cache = Cache()
        cache.offset = 13
        cache.keys = [np.zeros((1, 1, 13, 2))]
        cache.values = [np.zeros((1, 1, 13, 2))]
        window = SimpleNamespace(inputs=np.empty((1, 5, 3)), header=[], tokenizer=None,
                                 new_cache=lambda: cache, mx=np, tokenwise=Mock())
        decoder = _DecodingPass(window, "", False)
        for value, supported in ((12., True), (8., True), (7., False), (float("nan"), False)):
            window.tokenwise.return_value = np.array([[0., 12., value]])
            self.assertEqual(decoder.supports_insertion(3, 1, 2), supported)
            fork, ids = window.tokenwise.call_args.args
            self.assertIsNot(fork, cache)
            self.assertEqual(ids, [1])
            self.assertEqual(fork.offset, 8)
            for block in (fork.keys, fork.values):
                self.assertEqual(block[0].shape[2], 8)
            self.assertEqual(cache.offset, 13)
            self.assertEqual(cache.keys[0].shape[2], 13)

    def test_rejecting_a_guess_trims_all_layers_and_scores_but_preserves_the_prompt(self):
        cache = SimpleNamespace(offset=7, keys=[np.arange(7).reshape(1, 1, 7)] * 2,
                                values=[np.arange(7).reshape(1, 1, 7)] * 2)
        window = SimpleNamespace(inputs=np.empty((1, 4, 2)), tokenizer=None, header=[],
                                 new_cache=lambda: cache)
        decoder = _DecodingPass(window, "草稿", False)
        decoder.choices.extend(range(4))
        decoder.trim(2)
        self.assertEqual(cache.offset, 5)
        self.assertEqual(decoder.choices, [0, 1])
        for block in cache.keys + cache.values:
            np.testing.assert_array_equal(block.ravel(), np.arange(5))
        with self.assertRaises(ValueError):
            decoder.trim(2)
        self.assertEqual(cache.offset, 5)

    @staticmethod
    def score_crop(*, size=20, count=12, history=(1, 2, 3, 4)):
        window = AudioWindow.__new__(AudioWindow)
        window.audio = np.arange(size * 16000, dtype=np.float32)
        window.mx = Arrays
        window.header = [10]
        window.tokenizer = SimpleNamespace(decode=lambda ids: "".join(str(t) for t in ids))
        window.new_cache = Mock()
        window.prepare = Mock()
        n = len(history) if count and size > 8 else 0
        scores = np.zeros((n + 2, 9))
        if n:
            scores[np.arange(n), history] = 4
        scores[-2, 6] = 8
        scores[-1, 7] = 6
        window.logits = Mock(return_value=scores)
        result = window.score(1., [10, 1, 2, 3, 4], 5, 6, word_count=count)
        return window, result

    def test_anchored_probe_uses_the_correct_center_and_excludes_the_future_from_the_prefix(self):
        window, result = self.score_crop()
        self.assertEqual(result, (6, 7, 8.))
        lo = round(4 * len(window.audio) / 12) - 3 * 16000
        signal, tokens = window.prepare.call_args.args
        np.testing.assert_array_equal(signal, window.audio[lo:lo + 6 * 16000])
        self.assertEqual(tokens, [10, 1, 2, 3, 4, 6])
        self.assertEqual(window.logits.call_args.args[-1], 6)
        for count in (4, 150):
            window, _ = self.score_crop(count=count)
            clip = window.prepare.call_args.args[0]
            self.assertEqual(len(clip), 6 * 16000)
            self.assertEqual(clip[0], len(window.audio) - len(clip) if count == 4 else 0)

    def test_short_audio_and_unanchored_probes_use_the_full_span(self):
        for args in (dict(count=0), dict(size=8)):
            window, result = self.score_crop(**args)
            np.testing.assert_array_equal(window.prepare.call_args.args[0], window.audio)
            self.assertEqual(window.logits.call_args.args[-1], 2)
            self.assertEqual(result, (6, 7, 8.))

    def test_no_override_if_the_crop_misses_the_preceding_syllables(self):
        _, result = self.score_crop(history=(1, 2, 2, 4))
        self.assertEqual(result, (5, 7, float("-inf")))

    @staticmethod
    def read(*, history=(1, 2), onset=3, initial=3., following=4, gap=3., context=""):
        window = AudioWindow.__new__(AudioWindow)
        window.mx = Arrays
        window.header = [12]
        window.context = context
        window.eos = {0}
        window.audio = np.arange(200)
        window.new_cache = Mock(side_effect=lambda: SimpleNamespace(offset=0))
        window.prepare = Mock(return_value=None)
        window.embed = lambda ids: None
        window.hidden = Mock(return_value=[None])
        window.tokenizer = SimpleNamespace(decode=lambda seq: "".join(("？", "今", "天", "读", "书本", "课")[i] for i in seq))
        window.ranker = Mock()
        window.ranker.rank.return_value = [following], [1], [gap], []
        logits = np.zeros((3, 6))
        logits[np.arange(3), [*history, onset]] = [4., 4., initial]
        window.logits = Mock(return_value=logits)
        result, words = window.listen(12, 80, [1, 2], "书本")
        assert words == ((3, 4) if result else ())
        assert window.prepare.call_args.args[1] == [12, 1, 2]
        np.testing.assert_array_equal(window.prepare.call_args.args[0], np.arange(12, 80))
        return result, window

    def test_local_reads_never_seed_with_the_proposed_new_word(self):
        result, window = self.read()
        self.assertEqual(result, "今天读书本")
        self.assertEqual(window.ranker.rank.call_count, 1)
        self.assertEqual(window.new_cache.call_count, 1)

    def test_second_view_verifies_every_token_from_the_preceding_positions(self):
        for guess, margin, accept in (
            ((3, 4), 1., True), ((3, 5), 2., False), ((5, 4), 2., False),
            ((3, 4), .49, False), ((3, 4), float("nan"), False),
        ):
            with self.subTest(guess=guess, margin=margin):
                _, window = self.read()
                logits = np.zeros((4, 6))
                logits[np.arange(4), [1, 2, 3, 4]] = [6., 5., 3., margin]
                window.logits.return_value = logits
                result = window.listen(2, 100, [1, 2], "书本", guess)
                self.assertEqual(result, ("今天读书本", guess) if accept else ("", ()))
                self.assertEqual(window.prepare.call_args.args[1], [12, 1, 2, guess[0]])
                self.assertEqual(window.new_cache.call_count, 2)
                self.assertEqual(window.ranker.rank.call_count, 1)

    def test_abstain_on_wrong_history_low_margin_loop_echo_or_eos(self):
        for kwargs in (dict(history=(2, 1)), dict(initial=.99), dict(gap=.49),
                       dict(gap=float("nan")), dict(onset=0), dict(following=0),
                       dict(following=3), dict(context="比如，今天读书本。")):
            with self.subTest(**kwargs):
                answer, window = self.read(**kwargs)
                self.assertEqual(answer, "")
                self.assertLessEqual(window.ranker.rank.call_count, 4)


if __name__ == "__main__":
    unittest.main()
