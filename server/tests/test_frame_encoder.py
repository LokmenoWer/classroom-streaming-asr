"""The single-window encoder must never treat padding as speech."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acoustic_reader import _encode
import paraformer_cpu as cpu


class SenseVoiceEncoderSmall:
    __module__ = "funasr.models.sense_voice.model"
    training = False

    def __init__(self):
        self.padded = Mock(return_value=("native", 0))
        self.embed = Mock(side_effect=lambda x: x + 1)
        self.encoders0 = [Mock(side_effect=lambda x, mask: (x * 2, mask))]
        self.encoders = [Mock(side_effect=lambda x, mask: (x + 3, mask))]
        self.after_norm = Mock(side_effect=lambda x: x * 5)
        self.tp_encoders = [Mock(side_effect=lambda x, mask: (x + 7, mask))]
        self.tp_norm = Mock(side_effect=lambda x: x * 11)

    def output_size(self):
        return 4

    def __call__(self, x, n):
        return self.padded(x, n)


class FrameEncoderTests(unittest.TestCase):
    def test_full_window_retains_both_norms_and_all_layers(self):
        enc = SenseVoiceEncoderSmall()
        frames = torch.ones(1, 3, 4)
        actual = _encode(enc, frames, torch.tensor([3]))
        self.assertTrue(torch.all(actual == (((2 + 1) * 2 + 3) * 5 + 7) * 11))
        for layer in enc.encoders0 + enc.encoders + enc.tp_encoders:
            self.assertIsNone(layer.call_args.args[1])
        enc.padded.assert_not_called()
        self.assertTrue(torch.all(frames == 1))

    def test_nonstandard_windows_use_native_padding_and_batching(self):
        enc = SenseVoiceEncoderSmall()
        x = torch.ones(1, 4, 4)
        self.assertEqual(_encode(enc, x, torch.tensor([3])), "native")
        self.assertEqual(_encode(enc, x.expand(2, -1, -1), torch.tensor([4, 4])), "native")
        enc.training = True
        self.assertEqual(_encode(enc, x, torch.tensor([4])), "native")
        enc.embed.assert_not_called()
        unknown = Mock(return_value=("other", 1))
        self.assertEqual(_encode(unknown, x, torch.tensor([4])), "other")

    @torch.inference_mode()
    def test_only_checked_lengths_use_the_fast_kernel(self):
        native = nn.Conv1d(512, 512, 11, groups=512, bias=False).eval()
        short, long = cpu._StreamingFilter(native), cpu._StreamingFilter(native, 23)
        with patch.object(cpu, "_filter", wraps=cpu._filter) as kernel:
            x = torch.randn(1, 512, 33)
            self.assertTrue(torch.equal(short(x), native(x)))
            kernel.assert_not_called()
            long(x)
            kernel.assert_called_once()
            long(torch.randn(1, 512, 34))
            kernel.assert_called_once()


if __name__ == "__main__":
    unittest.main()
