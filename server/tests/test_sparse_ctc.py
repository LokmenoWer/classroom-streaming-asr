"""Sparse frame evidence must keep the dense reader's peaks and times."""
import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic_reader import _read_peaks, collapse


@unittest.skipIf(torch is None, "requires CPU torch")
class SparseReadTests(unittest.TestCase):
    def test_dense_equivalence(self):
        blank = 2
        rng = torch.Generator().manual_seed(4117)

        def decode(one):
            return chr(0x4e00 + one[0])

        for scores in (
            torch.empty(0, 3),
            torch.tensor([[1., 1., 3.]] * 8),
            torch.zeros(4, 5),
            torch.tensor([[0., 2., 1.], [0., 4., 0.], [0., 0., 5.],
                          [1., 2., 1.], [2., 1., 0.]]),
            torch.randn(197, 93, generator=rng),
        ):
            with self.subTest(shape=scores.shape), torch.inference_mode():
                saved = scores.clone()
                dense = scores.log_softmax(-1)
                result = collapse(blank, decode, dense.argmax(-1).tolist(),
                                  dense.topk(2, dim=-1).values.tolist())
                self.assertEqual(result, _read_peaks(scores, blank, decode))
                self.assertTrue(torch.equal(saved, scores))
