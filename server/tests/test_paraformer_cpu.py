import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr_server
import paraformer_cpu as cpu


def make_block(**overrides):
    settings = dict(in_channels=512, out_channels=512, groups=512, kernel_size=11, bias=False)
    block = nn.Module()
    block.fsmn_block = nn.Conv1d(**(settings | overrides))
    return block.eval()


class StreamingFilterTests(unittest.TestCase):
    def test_only_apple_silicon_cpu_uses_the_fast_path(self):
        for system, arch, device, enabled in (
            ("darwin", "arm64", "cpu", True),
            ("darwin", "arm64", "mps", False),
            ("darwin", "x86_64", "cpu", False),
            ("win32", "arm64", "cpu", False),
        ):
            backend = Mock()
            with (
                self.subTest(system=system, arch=arch, device=device),
                patch.dict(sys.modules, funasr=backend),
                patch.object(sys, "platform", system),
                patch.object(asr_server.platform, "machine", return_value=arch),
                patch.object(asr_server, "local_draft_model", return_value=None),
                patch.object(cpu, "optimize_streaming_filters", return_value=66) as install,
                patch.object(cpu, "optimize_encoder_linears", return_value=200) as linears,
                patch.object(cpu, "optimize_decoder_linears", return_value=65) as decoder,
            ):
                recognizer = asr_server.StreamingRecognizer("test", device)
                if enabled:
                    install.assert_called_once_with(recognizer.model.model)
                    linears.assert_called_once_with(recognizer.model.model)
                    decoder.assert_called_once_with(recognizer.model.model)
                    with recognizer._inference_context():
                        self.assertTrue(torch.is_inference_mode_enabled())
                else:
                    install.assert_not_called()
                    linears.assert_not_called()
                    decoder.assert_not_called()
                    with recognizer._inference_context():
                        self.assertFalse(torch.is_inference_mode_enabled())

    @torch.no_grad()
    def test_short_inputs_and_noncontiguous_decoder_cache(self):
        conv = make_block().fsmn_block
        optimized = cpu._StreamingFilter(conv)
        with patch.object(cpu, "_filter", wraps=cpu._filter) as fast:
            for steps in range(1, 17):
                cache = torch.randn(1, 512, steps + 15)
                for x in (cache[..., 5:], cache[..., 5:].contiguous()):
                    before = x.clone()
                    torch.testing.assert_close(optimized(x), conv(x))
                    self.assertTrue(torch.equal(x, before))
            self.assertEqual(fast.call_count, 32)

    def test_replacement_is_local_keeps_weights_and_does_not_consume_rng(self):
        model = nn.Sequential(make_block(), make_block())
        other = make_block()
        weights = dict(model.named_parameters())
        rng = torch.get_rng_state()
        with patch.object(cpu, "_matches_native", return_value=True):
            self.assertEqual(cpu.optimize_streaming_filters(model), 2)
            self.assertEqual(cpu.optimize_streaming_filters(model), 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIsInstance(other.fsmn_block, nn.Conv1d)
        self.assertEqual(set(model.state_dict()), set(weights))
        for name, weight in model.named_parameters():
            self.assertIs(weight, weights[name])
        self.assertFalse(model[0].fsmn_block.training)

    def test_different_model_shapes_and_training_are_left_alone(self):
        model = nn.ModuleList([
            make_block(stride=2), make_block(padding=5), make_block(dilation=2),
            make_block(kernel_size=3), make_block(groups=1), make_block(bias=True),
            make_block().train(), make_block().double(),
        ])
        with patch.object(cpu, "_matches_native") as probe:
            self.assertEqual(cpu.optimize_streaming_filters(model), 0)
            probe.assert_not_called()

    def test_probe_rejects_different_accumulation_without_modifying_model(self):
        model = make_block()
        original = model.fsmn_block
        rng = torch.get_rng_state()
        with patch.object(cpu, "_filter", return_value=torch.zeros(1, 512, 1)):
            self.assertEqual(cpu.optimize_streaming_filters(model), 0)
        self.assertIs(model.fsmn_block, original)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_unavailable_kernel_keeps_native_model(self):
        model = make_block()
        with patch.object(cpu, "_filter", side_effect=RuntimeError("unsupported")), self.assertLogs():
            self.assertEqual(cpu.optimize_streaming_filters(model), 0)
        self.assertIsInstance(model.fsmn_block, nn.Conv1d)

    def test_unsupported_inputs_use_original_operation(self):
        conv = make_block().fsmn_block
        optimized = cpu._StreamingFilter(conv)
        with patch.object(cpu, "_filter", side_effect=AssertionError):
            x = torch.randn(1, 512, 18, requires_grad=True)
            optimized(x).sum().backward()
            self.assertIsNotNone(x.grad)
            with torch.no_grad():
                for shape in ((512, 18), (2, 512, 18), (1, 512, 27)):
                    x = torch.randn(shape)
                    self.assertTrue(torch.equal(optimized(x), conv(x)))


class EncoderLinearTests(unittest.TestCase):
    def test_layout_is_local_to_compatible_encoder_layers(self):
        model = nn.Module()
        model.encoder = nn.Sequential(
            nn.Linear(512, 512), nn.Linear(512, 512), nn.Linear(512, 64),
            nn.Linear(512, 512, bias=False), nn.Linear(512, 512).double(),
        )
        model.decoder = nn.Linear(512, 512)
        model.eval()
        old = {k: t.clone() for k, t in model.state_dict().items()}
        rng = torch.get_rng_state()
        with patch.object(cpu, "_linear_matches_native", return_value=True) as probe:
            self.assertEqual(cpu.optimize_encoder_linears(model), 2)
            self.assertEqual(cpu.optimize_encoder_linears(model), 0)
            self.assertEqual(probe.call_count, 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(model.state_dict().keys(), old.keys())
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, old[key]))
            packed = key in ("encoder.0.weight", "encoder.1.weight")
            self.assertEqual(value.is_contiguous(), not packed, key)

    def test_probe_skips_unsupported_shapes_and_training(self):
        model = nn.Module()
        model.encoder = nn.Sequential(nn.Linear(512, 512), nn.Linear(512, 2048))
        self.assertEqual(cpu.optimize_encoder_linears(model), 0)
        model.eval()
        with patch.object(cpu, "_linear_matches_native", side_effect=[False, RuntimeError("unsupported")]):
            with self.assertLogs(level="WARNING"):
                self.assertEqual(cpu.optimize_encoder_linears(model), 0)
        self.assertTrue(all(type(layer) is nn.Linear for layer in model.encoder))

    def test_single_frame_and_unusual_inputs_use_original_layout(self):
        layer = nn.Linear(32, 48).eval()
        packed = cpu._StreamingLinear(layer)
        with torch.no_grad():
            for x in (
                torch.randn(1, 1, 32), torch.randn(1, 17, 32), torch.randn(2, 8, 32),
                torch.randn(1, 8, 64)[:, :, ::2], torch.randn(1, 32),
            ):
                with patch.object(nn.functional, "linear", wraps=nn.functional.linear) as linear:
                    out = packed(x)
                    self.assertTrue(linear.call_args.args[1].is_contiguous())
                self.assertTrue(torch.equal(out, layer(x)))
            for steps in (2, 8, 16):
                x = torch.randn(1, steps, 32)
                with patch.object(nn.functional, "linear", wraps=nn.functional.linear) as linear:
                    out = packed(x)
                    self.assertTrue(linear.call_args.args[1].t().is_contiguous())
                torch.testing.assert_close(out, layer(x))
        x = torch.randn(1, 8, 32, requires_grad=True)
        packed(x).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(packed.weight.grad)

    def test_decoder_caches_rows_only_for_mixed_frame_lengths(self):
        model = nn.Module()
        model.encoder = nn.Sequential(nn.Linear(560, 1536))
        model.decoder = nn.Sequential(
            nn.Linear(512, 512), nn.Linear(512, 1024), nn.Linear(512, 2048),
            nn.Linear(512, 384), nn.Linear(512, 512, bias=False), nn.Linear(512, 512).double(),
        )
        model.eval()
        values = {name: weight.clone() for name, weight in model.state_dict().items()}
        with patch.object(cpu, "_linear_matches_native", return_value=True):
            self.assertEqual(cpu.optimize_encoder_linears(model), 1)
            self.assertEqual(cpu.optimize_decoder_linears(model), 3)
            self.assertEqual(cpu.optimize_decoder_linears(model), 0)
        self.assertIsNone(model.encoder[0]._native)
        self.assertIsNotNone(model.decoder[0]._native)
        self.assertIsNone(model.decoder[1]._native)
        self.assertIsNotNone(model.decoder[2]._native)
        self.assertEqual(model.state_dict().keys(), values.keys())
        for name, weight in model.state_dict().items():
            self.assertTrue(torch.equal(weight, values[name]))

    def test_cached_rows_follow_training_reloads_and_parameter_replacement(self):
        layer = nn.Linear(32, 48).eval()
        packed = cpu._StreamingLinear(layer, cache_native=True)
        x = torch.randn(1, 1, 32)
        with torch.inference_mode(), patch.object(nn.functional, "linear", wraps=nn.functional.linear) as linear:
            y = packed(x)
            self.assertIs(linear.call_args.args[1], packed._native)
            self.assertTrue(torch.equal(y, layer(x)))
        with torch.no_grad():
            layer.weight.fill_(0.125)
            packed.load_state_dict(layer.state_dict())
            self.assertTrue(torch.equal(packed(x), layer(x)))
            other = nn.Linear(32, 48).eval()
            packed.weight = other.weight
            packed.bias = other.bias
            self.assertTrue(torch.equal(packed(x), other(x)))
        packed.train()
        packed(x).sum().backward()
        self.assertIsNotNone(packed.weight.grad)

    def test_numeric_probe_is_reproducible_and_does_not_modify_rng(self):
        layer = nn.Linear(16, 32).eval()
        rng = torch.get_rng_state()
        ok = cpu._linear_matches_native(layer)
        self.assertEqual(cpu._linear_matches_native(layer), ok)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        with patch.object(cpu._StreamingLinear, "forward", return_value=torch.zeros(1)):
            self.assertFalse(cpu._linear_matches_native(layer))


if __name__ == "__main__":
    unittest.main()
