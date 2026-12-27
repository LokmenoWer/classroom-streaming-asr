"""An optimized layer may publish only the same values as the reference decoder."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paraformer_cpu as cpu
import paraformer_decoder as decoder


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(512) for _ in range(3))
        self.feed_forward = nn.Module()
        ff = self.feed_forward
        ff.w_1, ff.w_2 = nn.Linear(512, 2048), nn.Linear(2048, 512, bias=False)
        ff.norm = nn.LayerNorm(2048)
        self.src_attn = nn.Module()
        attn = self.src_attn
        attn.linear_q = nn.Linear(512, 512)
        attn.linear_k_v = nn.Linear(512, 1024)
        attn.linear_out = nn.Linear(512, 512)
        self.self_attn = nn.Module()
        self.self_attn.fsmn_block = cpu._StreamingFilter(
            nn.Conv1d(512, 512, 11, groups=512, bias=False))
        self.eval()
        self.forward_chunk = Mock(side_effect=self.reference)

    def reference(self, x, memory, old, cache, sizes, look_back):
        ff, attn = self.feed_forward, self.src_attn
        value = self.norm2(ff.w_2(ff.norm(ff.w_1(self.norm1(x)).relu())))
        local = torch.cat([old[:, :, 1:], value.transpose(1, 2)], 2)[:, :, -(10 + x.size(1)):]
        memory_filter = self.self_attn.fsmn_block(local).transpose(1, 2)
        hidden = x + (memory_filter + value)
        query = attn.linear_q(self.norm3(hidden)).reshape(1, -1, 4, 128).transpose(1, 2)
        k, v = attn.linear_k_v(memory).chunk(2, -1)
        keys, values = [torch.cat([cache[name], item.view(1, -1, 4, 128).transpose(1, 2)], 2)
                        for name, item in (("k", k), ("v", v))]
        score = torch.matmul(query * (128 ** -.5), keys.transpose(2, 3))
        att = torch.matmul(torch.softmax(score, -1), values).transpose(1, 2).contiguous().view_as(x)
        n = look_back * sizes[1]
        cache.update(k=keys[:, :, -n:], v=values[:, :, -n:])
        return hidden + attn.linear_out(att), memory, local, cache


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.op = staticmethod(torch.jit.script(decoder._decode))

    def setUp(self):
        self.model = nn.Module()
        self.model.decoder = nn.Module()
        self.layer = _Layer()
        self.model.decoder.decoders = nn.ModuleList([self.layer])
        self.model.eval()
        with patch.object(cpu, "_linear_matches_native", return_value=True):
            self.assertEqual(cpu.optimize_decoder_linears(self.model), 5)
        self.adapter = decoder._CachedDecoder(self.layer, self.op)

    def test_attention_and_caches_match_after_variable_length_updates(self):
        with torch.inference_mode():
            self.assertTrue(decoder._matches([self.adapter]))
            old = torch.empty(1, 512, 11).zero_()
            cache = {k: torch.randn(1, 4, 5, 128) for k in ("k", "v")}
            for size in (1, 3, 4, 2, 1, 7):
                memory, x = torch.randn(1, 8, 512), torch.randn(1, size, 512)
                baseline = self.layer.reference(x, memory, old, cache.copy(), [0, 5, 3], 4)
                actual = self.adapter(x, memory, old, cache, [0, 5, 3], 4)
                self.assertIs(memory, actual[1])
                self.assertIs(cache, actual[3])
                self.assertTrue(torch.equal(baseline[0], actual[0]))
                self.assertTrue(torch.equal(baseline[2], actual[2]))
                for key in cache:
                    self.assertTrue(torch.equal(baseline[3][key], cache[key]))
                old = actual[2]

    def test_live_weight_updates_including_bias_free_projection(self):
        ff = self.layer.feed_forward
        self.assertIsNone(ff.w_2.bias)
        self.assertIsNotNone(ff.w_2._native)
        self.assertFalse(any("_native" in k for k in ff.state_dict()))
        with torch.no_grad():
            ff.w_2.weight.mul_(.5)
        self.assertTrue(torch.equal(ff.w_2.native_rows(), ff.w_2.weight))
        self.assertTrue(decoder._matches([self.adapter]))

    def test_first_chunk_disabled_and_noncontiguous_inputs_delegate(self):
        self.adapter.original = Mock(return_value=99)
        x, memory = torch.randn(1, 3, 512), torch.randn(1, 8, 512)
        past = torch.randn(1, 512, 13)
        layout = [0, 5, 3]
        self.assertEqual(self.adapter(x, memory, past, {}, layout, 4), 99)
        with torch.inference_mode():
            for args in (
                (x, memory), (x, memory, past, None, layout, 4),
                (x, memory[:, ::2], past, {}, layout, 4), (x, memory[:, :1], past, {}, layout, 4),
                (x, memory, past, {}, layout, 0), (x.double(), memory, past, {}, layout, 4),
            ):
                self.assertEqual(self.adapter(*args), 99)
            self.layer.train()
            self.assertEqual(self.adapter(x, memory, past, {}, layout, 4), 99)
        self.assertEqual(self.adapter.original.call_count, 8)

    def test_incompatible_version_or_failed_comparison_never_installs(self):
        self.assertFalse(decoder._supported(self.layer))
        previous = self.layer.forward_chunk
        with (patch.object(decoder, "version", return_value="1.4.29") as version,
              patch.object(decoder, "_supported", return_value=True),
              patch.object(decoder, "_matches", return_value=False) as compare):
            with self.assertLogs(level="WARNING"):
                self.assertEqual(decoder.optimize_cached_decoder(self.model), 0)
            self.assertIs(previous, self.layer.forward_chunk)
            version.return_value = "other"
            self.assertEqual(decoder.optimize_cached_decoder(self.model), 0)
            compare.assert_called_once()
