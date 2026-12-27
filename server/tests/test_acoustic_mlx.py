"""CPU-only contract checks for the optional MLX frame encoder."""
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_mlx
import acoustic_reader
from acoustic_reader import AcousticWorker, FrameReader

try:
    import torch
except ImportError:
    torch = None


class FrameSetupTests(unittest.TestCase):
    def test_creation_and_inference_share_the_worker_not_the_callers_thread(self):
        events = []
        reader = SimpleNamespace(
            prepare=lambda: events.append(threading.get_ident()),
            read=lambda _: events.append(threading.get_ident()) or "frame",
        )
        with patch.object(acoustic_reader, "model_folder", return_value=Mock()), \
             patch.object(acoustic_reader, "FrameReader", return_value=reader):
            worker = AcousticWorker.open_local()
        self.addCleanup(worker.close, True)
        self.assertEqual(worker.submit(SimpleNamespace(size=200)).result(3), "frame")
        self.assertEqual(events, [events[0], events[0]])
        self.assertNotEqual(events[0], threading.get_ident())

    def test_optional_accelerator_failure_keeps_the_model(self):
        reader = Mock()
        reader.prepare.side_effect = RuntimeError("unexpected backend")
        reader.read.return_value = "cpu"
        with patch.object(acoustic_reader, "model_folder", return_value=Mock()), \
             patch.object(acoustic_reader, "FrameReader", return_value=reader), \
             self.assertLogs(level="ERROR"):
            worker = AcousticWorker.open_local()
        self.addCleanup(worker.close, True)
        self.assertEqual(worker.submit(SimpleNamespace(size=100)).result(2), "cpu")


@unittest.skipIf(torch is None, "requires torch")
class FrameAccuracyTests(unittest.TestCase):
    def test_probe_cannot_change_top_word_even_at_a_close_tie(self):
        expected = torch.tensor([[2., 2.0001], [-2., 1.]])
        self.assertTrue(acoustic_mlx._matches(expected.clone(), expected))
        self.assertFalse(acoustic_mlx._matches(expected + .01, expected))
        self.assertFalse(acoustic_mlx._matches(expected.flip(1)[:1], expected[:1]))
        self.assertFalse(acoustic_mlx._matches(expected[:1], expected))
        self.assertFalse(acoustic_mlx._matches(expected.double(), expected))
        self.assertFalse(acoustic_mlx._matches(expected * float("nan"), expected))

    def test_same_nonfinite_logits_do_not_pass_self_check(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            logits = torch.tensor([[value, 2.5]])
            self.assertFalse(acoustic_mlx._matches(logits.clone(), logits))

    def test_runtime_failure_retries_current_window_once_and_stays_on_cpu(self):
        reader = FrameReader.__new__(FrameReader)
        reader._cpu = Mock(return_value=torch.tensor([11]))
        fast = reader.accelerated = Mock(side_effect=RuntimeError("device unavailable"))
        args = torch.zeros(1, 10, 560), torch.tensor([10]), 4
        with self.assertLogs(level="ERROR"):
            self.assertEqual(reader._logits(*args).item(), 11)
        self.assertEqual(reader._logits(*args).item(), 11)
        self.assertEqual(fast.call_count, 1)
        self.assertEqual(reader._cpu.call_count, 2)
        self.assertIsNone(reader.accelerated)

    def test_padded_inputs_never_use_unmasked_attention(self):
        reader = FrameReader.__new__(FrameReader)
        reader._cpu = Mock(return_value=0)
        reader.accelerated = Mock(return_value=1)
        self.assertEqual(reader._logits(torch.zeros(1, 11, 560), torch.tensor([10]), 4), 0)
        self.assertEqual(reader._logits(torch.zeros(2, 11, 560), torch.tensor([11, 11]), 4), 0)
        self.assertEqual(reader._logits(torch.zeros(1, 11, 560), torch.tensor([11]), 4), 1)
        self.assertEqual(reader.accelerated.call_count, 1)

    def test_mlx_precision_override_does_not_leak_to_qwen(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed")
        if not hasattr(mx, "config") or not mx.metal.is_available():
            self.skipTest("No supported GPU")
        start, finish = threading.Event(), threading.Event()

        def stop_on_layer(_):
            self.assertEqual(mx.config.get("MLX_ENABLE_TF32", 1), 0)
            start.set()
            self.assertTrue(finish.wait(3))
            raise ValueError("test stop")

        def run():
            enc = acoustic_mlx._Encoder.__new__(acoustic_mlx._Encoder)
            enc.mx = mx
            enc.stream = mx.new_stream(mx.gpu)
            enc.position = lambda x: x
            enc.layers = [stop_on_layer]
            previous = mx.config.get("MLX_ENABLE_TF32", 1)
            with self.assertRaisesRegex(ValueError, "test stop"):
                enc(torch.zeros(1, 5, 560), 4)
            self.assertEqual(mx.config.get("MLX_ENABLE_TF32", 1), previous)

        with ThreadPoolExecutor(max_workers=1) as pool, mx.config.scoped_update(MLX_ENABLE_TF32=1):
            task = pool.submit(run)
            try:
                self.assertTrue(start.wait(3))
                self.assertEqual(mx.config.get("MLX_ENABLE_TF32", 1), 1)
            finally:
                finish.set()
            task.result(timeout=5)


if __name__ == "__main__":
    unittest.main()
