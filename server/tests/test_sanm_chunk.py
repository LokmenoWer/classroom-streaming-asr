"""Check chunk and cache arithmetic using small synthetic SANM sessions."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paraformer_sanm as sanm
from audio import DRAFT_WINDOWS
from paraformer_cpu import _StreamingFilter, _StreamingLinear


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(512)
        self.norm2 = nn.LayerNorm(512)
        self.self_attn = nn.Module()
        self.self_attn.linear_q_k_v = _StreamingLinear(nn.Linear(512, 1536))
        self.self_attn.linear_out = _StreamingLinear(nn.Linear(512, 512))
        self.self_attn.fsmn_block = _StreamingFilter(nn.Conv1d(512, 512, 11, groups=512, bias=False))
        self.feed_forward = nn.Module()
        self.feed_forward.w_1 = _StreamingLinear(nn.Linear(512, 128))
        self.feed_forward.w_2 = _StreamingLinear(nn.Linear(128, 512))
        self.forward_chunk = Mock(side_effect=self.reference)
        self.eval()

    def reference(self, x, cache, layout, look_back):
        a, ff = self.self_attn, self.feed_forward
        q, k, v = a.linear_q_k_v(self.norm1(x)).split(512, dim=-1)
        query, key, value = (item.view(1, -1, 4, 128).transpose(1, 2) for item in (q, k, v))
        scores = torch.matmul(query * (128 ** -0.5), torch.cat((cache["k"], key), 2).transpose(-1, -2))
        weighted = torch.matmul(torch.softmax(scores, -1), torch.cat((cache["v"], value), 2))
        frame = a.linear_out(weighted.transpose(1, 2).contiguous().view_as(x))
        memory = a.fsmn_block(F.pad(v.transpose(1, 2), (5, 5))).transpose(1, 2) + v
        x = x + (frame + memory)
        new = {}
        for name, data in (("k", key), ("v", value)):
            past = torch.cat((cache[name], data[:, :, :-layout[2]]), 2)
            new[name] = past[:, :, -look_back * layout[1]:]
        return x + ff.w_2(F.relu(ff.w_1(self.norm2(x)))), new


class CachedEncoderTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rolled_cache_excludes_future_and_matches_native_through_a_short_tail(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            layer = Layer()
            check = sanm._CachedChunk(layer)
            for layout in DRAFT_WINDOWS.values():
                back = 4
                state = {k: torch.randn(1, 4, 1, 128) for k in ("k", "v")}
                gold = state.copy()
                for length in (sum(layout),) * 6 + (layout[2] + 1,):
                    x = torch.randn(1, length, 512)
                    expected, gold = layer.reference(x, gold, layout, back)
                    original = state
                    got, state = check(x, state, layout, back)
                    self.assertIs(state, original)
                    self.assertTrue(torch.equal(expected, got))
                    for name in state:
                        self.assertTrue(torch.equal(state[name], gold[name]))
            layer.forward_chunk.assert_not_called()

    def test_only_cached_inference_with_bounded_lookback_uses_the_fast_path(self):
        layer = SimpleNamespace(training=False, forward_chunk=Mock(return_value="native"))
        check = sanm._CachedChunk(layer)
        x, cache = torch.randn(1, 8, 512), {}
        self.assertEqual(check(x, cache, [0, 5, 3], 4), "native")
        with torch.inference_mode():
            for args in (
                (x, None, [0, 5, 3], 4), (x, cache, [0, 5, 3], -1),
                (x, cache, [0, 5, 0], 4), (x[:, :2], cache, [0, 5, 3], 4),
                (x.half(), cache, [0, 5, 3], 4), (x.expand(2, -1, -1), cache, [0, 5, 3], 4),
            ):
                self.assertEqual(check(*args), "native")
            layer.training = True
            self.assertEqual(check(x, cache, [0, 5, 3], 4), "native")

    def test_compiled_and_eager_blocks_preserve_each_cache_tensor(self):
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(94)
            layer = Layer()
            op = sanm._compile_block()
            adapter = sanm._CachedChunk(layer, op)
            x = torch.randn(1, 16, 512)
            for layout in DRAFT_WINDOWS.values():
                current = {k: torch.randn(1, 4, 4 * layout[1], 128) for k in ("k", "v")}
                self.assertTrue(sanm._matches(adapter, x[:, :sum(layout)], current, layout))

    def test_unavailable_compiler_preserves_the_eager_implementation(self):
        with patch.object(torch.jit, "script", side_effect=RuntimeError("unsupported")), \
                self.assertLogs(level="ERROR"):
            self.assertIs(sanm._compile_block(), sanm._run_block)

    def test_probe_failure_leaves_every_layer_unchanged(self):
        obj = nn.Module()
        layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in layers:
            layer.forward_chunk = Mock()
        obj.encoder = nn.Module()
        obj.encoder.encoders = layers
        obj.eval()
        old = [layer.forward_chunk for layer in layers]
        with (patch.object(sanm, "version", return_value="1.4.29"),
              patch.object(sanm, "_compatible", return_value=True),
              patch.object(sanm, "_matches", side_effect=[True, False])):
            self.assertEqual(sanm.optimize_cached_encoder(obj), 0)
        for layer, call in zip(layers, old):
            self.assertIs(layer.forward_chunk, call)
        with patch.object(sanm, "version", return_value="2.0"):
            self.assertEqual(sanm.optimize_cached_encoder(obj), 0)


if __name__ == "__main__":
    unittest.main()
