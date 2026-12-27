"""Exercise ordered decoding and fallback without a Mac or model download."""
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_decode
import mlx_ordered
from acoustic_reader import FrameJob
from acoustic_timeline import Reading
from mlx_window import AudioWindow


class OrderedTests(unittest.TestCase):
    def test_projection_checks_shape_before_dispatch(self):
        packed = SimpleNamespace(weight=np.zeros((64, 128), dtype=np.uint32), scales=None, biases=None)
        kernel = Mock(return_value=["output"])
        operation = mlx_ordered._Projection(kernel, packed, np.float32)
        for shape in ((1, 1, 512), (1, 9, 512), (1, 2, 256), (2, 2, 512)):
            with self.assertRaises(ValueError):
                operation(np.zeros(shape, dtype=np.float32))
        with self.assertRaises(ValueError):
            operation(np.zeros((1, 2, 512), dtype=np.float16))
        kernel.assert_not_called()
        self.assertEqual(operation(np.zeros((1, 8, 512), dtype=np.float32)), "output")
        self.assertEqual(kernel.call_args.kwargs["grid"], (64 * 16, 1, 1))
        self.assertEqual(kernel.call_args.kwargs["output_shapes"], [(1, 8, 64)])

    def test_native_projections_are_not_mutated_or_copied(self):
        class Affine(dict):
            bits = 8
            mode = "affine"
            group_size = 64
            weight = np.empty((64, 128), dtype=np.uint32)
            scales = np.empty((64, 8), dtype=np.float32)
            biases = np.empty_like(scales)

        layer = Affine()
        def branch(*keys):
            return SimpleNamespace(**{k + "_proj": layer for k in keys})
        original = SimpleNamespace(self_attn=branch("q", "k", "v", "o"), mlp=branch("up", "down", "gate"))
        mx = SimpleNamespace(bfloat16=np.float32, uint32=np.uint32)
        nn = SimpleNamespace(QuantizedLinear=Affine)
        adapted = mlx_ordered._adapt(original, mx, nn, Mock())
        self.assertIs(original.self_attn.v_proj, layer)
        self.assertIs(original.mlp.down_proj, layer)
        self.assertIs(adapted.self_attn.q_proj.args[0], layer.weight)
        self.assertIs(adapted.mlp.down_proj.args[2], layer.biases)
        layer.bits = 4
        with self.assertRaises(ValueError):
            mlx_ordered._adapt(original, mx, nn, Mock())

    def test_ordered_steps_split_long_prefix_and_advance_offset_once(self):
        calls = []
        def visit(kind):
            def apply(x, state, layer_idx):
                calls.append((kind, state.offset, x.shape[1]))
                return x
            return apply
        window = AudioWindow.__new__(AudioWindow)
        window.decoder = SimpleNamespace(layers=[visit("standard")], norm=lambda x: x)
        window.ordered_layers = (visit("ordered"),)
        window.weight = np.eye(2)
        window.embed = lambda ids: np.asarray([[[v, 0] for v in ids]])
        state = SimpleNamespace(offset=10)
        self.assertEqual(window.tokenwise(state, list(range(17))).tolist(), [[16., 0.]])
        self.assertEqual(state.offset, 27)
        self.assertEqual(calls, [("ordered", 10, 8), ("ordered", 18, 8), ("standard", 26, 1)])

    def test_close_choice_reranks_only_valid_prefix(self):
        win = SimpleNamespace(mx=np, weight=np.eye(3), eos={2})
        h = np.array([[[0, 1, 2], [2, 1, 0], [0, 2, 0]]])
        prediction = [1, 1, 1]
        mlx_decode._resolve_boundary(win, h, [0, 1, 1], prediction, [.625, 0., 0.])
        self.assertEqual(prediction, [2, 1, 1])
        prediction = [1, 1, 0]
        mlx_decode._resolve_boundary(win, h, [0, 1, 1], prediction, [.75, 0., 0.])
        self.assertEqual(prediction, [1, 0, 0])

    def test_wrong_language_proposal_discards_its_unaccepted_cache_and_choices(self):
        tokenizer = SimpleNamespace(decode=lambda t: "汉", encode=lambda t: [])
        cache = SimpleNamespace(offset=6, keys=[], values=[])
        w = SimpleNamespace(header=[6, 7, 8], tokenizer=tokenizer, ordered_layers=(Mock(),),
                            new_cache=lambda: cache, embed=Mock(), inputs=np.zeros((1, 6, 1)),
                            ranker=Mock(), eos={99})
        def hidden(x, state, last, *, ordered):
            self.assertTrue(ordered)
            state.offset += last
            return np.zeros((1, last, 8))
        w.hidden = hidden
        w.ranker.rank.side_effect = [([n], [0], [6], []) for n in (5, 8, 9)]
        w.mx = np
        dec = mlx_decode._DecodingPass(w, "", False)
        self.assertEqual(dec.propose([1]), [])
        self.assertEqual(dec.propose([6]), [7, 8])
        best, gaps = dec.step([6, 7, 8])
        self.assertEqual(best, [5, 0, 0])
        self.assertEqual(len(gaps), 2)
        dec.trim(2)
        self.assertEqual(cache.offset, 7)
        self.assertEqual(dec.choices, [(5, 0, 6)])

    def test_failed_projection_restarts_without_its_rejected_state(self):
        model = SimpleNamespace(_lock=nullcontext(), _asr_ordered=(Mock(),))
        w = SimpleNamespace(ordered_layers=model._asr_ordered)
        attempt = Mock()
        attempt.return_value.run.side_effect = [RuntimeError("kernel"), "保留"]
        with patch.object(mlx_decode, "AudioWindow", return_value=w), \
                patch.object(mlx_decode, "_DecodingPass", attempt), self.assertLogs(level="ERROR"):
            self.assertEqual(mlx_decode.transcribe(model, b"", "", "草稿", 128), "保留")
        self.assertEqual(attempt.call_count, 2)
        self.assertIsNone(w.ordered_layers)
        self.assertIsNone(model._asr_ordered)

    def test_late_reader_never_waits_twice(self):
        primary = Mock()
        expected = Reading(1, ())
        primary.result.side_effect = [TimeoutError(), expected]
        primary.done.side_effect = [False, True]
        w = SimpleNamespace(tokenizer=None, header=[], new_cache=Mock())
        dec = mlx_decode._DecodingPass(w, "草稿", False, FrameJob(primary, None))
        self.assertIsNone(dec._timeline())
        self.assertIsNone(dec._timeline())
        primary.result.assert_called_once()
        self.assertIs(dec._timeline(), expected)
        self.assertIs(dec._timeline(), expected)
        self.assertEqual(primary.result.call_count, 2)
