"""Exercise spectral frames on any CPU, and mel parity on MLX installations."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx_features


def signal(n):
    x = np.random.default_rng(785).standard_normal(n).astype(np.float32)
    x[:n // 2] *= 1e-5
    x[[0, n // 2, -1]] = [.5, -.75, 1.]
    return x


class SpectrogramTests(unittest.TestCase):
    def test_all_frames_and_boundaries_match_scalar_periodic_hann(self):
        window = np.hanning(401)[:400].astype("f")
        for n in (160, 319, 320, 1001, 40959, 40960, 40961, 83360):
            x = signal(n)
            padded = np.pad(x, 200, mode="reflect")
            spectrum = np.empty((201, n // 160), dtype="complex64")
            for k in range(n // 160):
                frame = padded[k * 160:k * 160 + 400]
                spectrum[:, k] = np.fft.rfft(window * frame)
            with self.subTest(n=n):
                x.setflags(write=False)
                result = mlx_features._power(x)
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_array_equal(result, np.abs(spectrum) ** 2)

    def test_filter_groups_keep_overlap_empty_bands_and_the_final_frequency(self):
        weights = np.zeros((15, 201), dtype="f")
        weights[0, :3] = [.5, .25, .125]
        weights[3, 1:5] = [1., .5, .25, .125]
        weights[8, 10:12] = [.75, .5]
        weights[14, -1] = 1.
        power = np.arange(201 * 16, dtype="f").reshape(201, 16)

        def factory():
            return weights

        self.addCleanup(mlx_features._filters.cache_clear)
        for x in (power, power[:, :9]):
            np.testing.assert_array_equal(mlx_features._project(x, factory), weights @ x)

    def test_peak_scaling_matches_model_frontend_if_installed(self):
        try:
            from qwen3_asr_mlx import audio
        except ImportError:
            self.skipTest("Requires qwen3-asr-mlx")
        for x in (signal(16037), signal(16 * 16000 + 480), np.zeros(19200, "f")):
            actual = mlx_features.log_mel_spectrogram(x)
            expected = audio.log_mel_spectrogram(x)
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_unknown_frontend_uses_library(self):
        from types import ModuleType

        backend = ModuleType("mlx")
        backend.core = ModuleType("mlx.core")
        module = ModuleType("qwen3_asr_mlx")
        module.audio = ModuleType("qwen3_asr_mlx.audio")
        module.audio.log_mel_spectrogram = lambda x: x
        x = signal(5000)
        with patch.dict(sys.modules, {"qwen3_asr_mlx": module, "mlx": backend, "mlx.core": backend.core}):
            self.assertIs(mlx_features.log_mel_spectrogram(x), x)
