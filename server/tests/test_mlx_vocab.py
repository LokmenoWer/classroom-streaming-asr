"""Check shortlisting and cache rollback on CPU-only installations."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_decode import _BoundaryVerifier
from mlx_vocab import TokenRanker, _coarse_pool


class ArrayOps:
    """MLX-shaped operators with an independently controllable coarse projection."""
    bfloat16 = np.float32
    uint32 = np.uint32

    def __init__(self, coarse=None):
        self.coarse = coarse
        self.quantize = Mock(side_effect=lambda w, **kw: (w,))

    def __getattr__(self, key):
        return getattr(np, key)

    @staticmethod
    def put_along_axis(a, i, values, axis):
        out = a.copy()
        np.put_along_axis(out, i, values, axis)
        return out

    @staticmethod
    def eval(*_):
        pass

    def quantized_matmul(self, hidden, weight, **kwargs):
        return hidden @ weight.T if self.coarse is None else self.coarse


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        self.weight = np.zeros((96, 64), dtype=np.float32)
        self.weight[:, 0] = np.arange(96)
        self.weight[11, 0] = 95  # tied with the last row
        self.weight[0, 0] = -12

    def test_token_order_breaks_ties_and_a_low_scoring_proposal_is_not_lost(self):
        mx = ArrayOps()
        ranker = TokenRanker(self.weight, prefilter=True)
        for n in (1, 2, 5, 8):
            with self.subTest(rows=n):
                h = np.ones((n, 64), dtype=np.float32)
                ids = [25] + [0] * (n - 1)
                self.assertEqual(ranker.rank(mx, h, ids), (
                    [11] * n, [95] * n, [0.0] * n, [107.0] * (n - 1),
                ))
        mx.quantize.assert_called_once()

    def test_block_bound_preserves_score_cutoff_and_all_winners(self):
        rng = np.random.default_rng(9)
        for n in (8192, 8193, 151936):
            # Include a forced draft token and many winners from one block.
            scores = rng.random((4, n), dtype=np.float32)
            scores[0, 2502] = np.inf
            scores[1, :32] += 2.
            scores[2, :] = np.round(scores[2, :], 1)
            pool = _coarse_pool(np, scores)
            actual = np.take_along_axis(scores, pool, axis=1)
            expected = -np.sort(-scores, axis=1)[:, :33]
            np.testing.assert_array_equal(np.sort(actual, axis=1), np.sort(expected, axis=1))
            np.testing.assert_array_equal(actual[:, -1], expected[:, -1])
            self.assertTrue(all(len(set(v)) == 33 for v in pool.tolist()))

    def test_coarse_ranking_does_not_supply_the_actual_scores(self):
        x = np.ones((2, 64), dtype=np.float32)
        approx = x @ self.weight.T
        approx[:, 94] = 120
        mx = ArrayOps(approx)
        exact = TokenRanker(self.weight).rank(mx, x, [51, 94])
        self.assertEqual(TokenRanker(self.weight, prefilter=True).rank(mx, x, [51, 94]), exact)
        self.assertEqual(exact[-1], [1.0])

    def test_nearly_flat_distribution_uses_the_entire_vocabulary(self):
        x = np.ones((2, 64), dtype=np.float32)
        approx = np.full((2, 96), 94.0, dtype=np.float32)
        approx[:, [11, 95]] = -5
        mx = ArrayOps(approx)
        self.assertEqual(TokenRanker(self.weight, prefilter=True).rank(mx, x, [4, 1]),
                         TokenRanker(self.weight).rank(mx, x, [4, 1]))

    def test_unsupported_backend_disables_just_this_prefilter(self):
        mx = ArrayOps()
        mx.quantize.side_effect = RuntimeError("unsupported")
        x = np.ones((3, 64), dtype=np.float32)
        ranker = TokenRanker(self.weight, prefilter=True)
        full = TokenRanker(self.weight).rank(mx, x, [7, 12, 95])
        with self.assertLogs(level="ERROR"):
            self.assertEqual(ranker.rank(mx, x, [7, 12, 95]), full)
        self.assertFalse(ranker.enabled)
        self.assertEqual(ranker.rank(mx, x, [7, 12, 95]), full)
        mx.quantize.assert_called_once()


class BoundaryVerifierTests(unittest.TestCase):
    def test_near_ties_replay_from_a_clean_prefix_across_rollbacks(self):
        state = object()
        fork = Mock(return_value=state)
        advance = Mock(side_effect=[5, 10, 12])
        verifier = _BoundaryVerifier(fork, advance, {99})
        verifier.check([1], [2], [0.0])
        verifier.check([2, 3], [3, 4], [3, 4])
        fork.assert_not_called()
        predicted = [8, 9, 10]
        verifier.check([4, 8, 9], predicted, [0.625, 0.0, 0.0])
        self.assertEqual(predicted, [5, 9, 10])
        fork.assert_called_once_with(1)
        advance.assert_called_once_with(state, [2, 3, 4])
        verifier.trim(2)
        verifier.check([5], [10], [2.0])
        verifier.check([10], [11], [0.25])
        advance.assert_called_with(state, [5, 10])
        verifier.check([10, 12], [12, 13], [0.0, 8])
        advance.assert_called_with(state, [10])
        with self.assertRaises(ValueError):
            verifier.trim(2)
        verifier.trim(1)

    def test_rejected_and_end_of_sentence_suffixes_are_never_scored(self):
        for winner in (5, 99):
            advance = Mock()
            verifier = _BoundaryVerifier(Mock(), advance, {99})
            verifier.check([1, 99, 3], [winner, 3, 4], [2, 0, 0])
            advance.assert_not_called()
            verifier.trim(2)
            with self.assertRaises(ValueError):
                verifier.trim(0)


if __name__ == "__main__":
    unittest.main()
