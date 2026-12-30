import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr_server


class BackendSelectionTests(unittest.TestCase):
    def test_apple_silicon_auto_selects_mlx(self):
        self.assertEqual(asr_server.select_qwen_backend({}, "darwin", "arm64"), "mlx")

    def test_intel_mac_auto_selects_pytorch(self):
        self.assertEqual(asr_server.select_qwen_backend({}, "darwin", "x86_64"), "pytorch")

    def test_windows_auto_selects_pytorch(self):
        self.assertEqual(asr_server.select_qwen_backend({}, "win32", "AMD64"), "pytorch")

    def test_explicit_backend_is_preserved(self):
        self.assertEqual(asr_server.select_qwen_backend({"qwen_backend": "pytorch"}, "darwin", "arm64"), "pytorch")
        self.assertEqual(asr_server.select_qwen_backend({"qwen_backend": "mlx"}, "darwin", "arm64"), "mlx")

    def test_unknown_backend_fails_early(self):
        with self.assertRaisesRegex(ValueError, "未知 qwen_backend"):
            asr_server.select_qwen_backend({"qwen_backend": "cuda"})

    def test_remote_mlx_model_id_is_not_rewritten_as_local_path(self):
        with patch.object(asr_server, "MLXQwenCorrector") as factory:
            asr_server.create_corrector({
                "qwen_backend": "mlx",
                "mlx_model": "mlx-community/Qwen3-ASR-1.7B-bf16",
                "context": "课堂",
            })
        factory.assert_called_once_with("mlx-community/Qwen3-ASR-1.7B-bf16", "课堂", int8=True)

    def test_optional_acoustics_need_both_switches(self):
        for settings in ({}, {"acoustic_coverage": False}, {"mlx_speculative": False}):
            with self.subTest(settings=settings), patch.object(asr_server, "MLXQwenCorrector") as factory:
                asr_server.create_corrector(dict(settings, qwen_backend="mlx"))
                self.assertEqual(factory.return_value.enable_coverage.call_count, int(not settings))

    def test_startup_failure_closes_all_workers(self):
        with patch.object(asr_server, "create_corrector") as create, \
                patch.object(asr_server, "StreamingRecognizer", side_effect=RuntimeError("bad model")):
            with self.assertRaisesRegex(RuntimeError, "bad model"):
                asr_server.AsrServer({"model": "test"})
        create.return_value.close.assert_called_once_with(wait=True)

    def test_local_mlx_model_path_is_resolved_from_project_root(self):
        with patch.object(asr_server, "MLXQwenCorrector") as factory:
            asr_server.create_corrector({
                "qwen_backend": "mlx",
                "mlx_model": "server/models/Qwen3-ASR-MLX",
            })
        expected = str((asr_server.ROOT.parent / "server/models/Qwen3-ASR-MLX").resolve())
        self.assertEqual(factory.call_args.args[0], expected)

    def test_windows_keeps_cuda_and_auto_detects_language(self):
        torch, qwen = Mock(), Mock()
        torch.cuda.is_available.return_value = True
        model = qwen.Qwen3ASRModel.from_pretrained.return_value
        model.transcribe.return_value = [SimpleNamespace(text=" English ")]
        with patch.dict(sys.modules, torch=torch, qwen_asr=qwen), patch.object(sys, "platform", "win32"):
            corrector = asr_server.create_corrector({"context": "课堂"})
            self.assertEqual(corrector.device, "cuda:0")
            self.assertEqual(corrector.correct(asr_server.Session(final_text="上文"), bytes(16000)), "English")
        self.assertIsNone(model.transcribe.call_args.kwargs["language"])
        self.assertIn("上文", model.transcribe.call_args.kwargs["context"])
        # A V2 draft includes the very phrase being checked and possibly later cuts.
        lecture = asr_server.LectureSession(
            "prompt", Mock(), asr_server.LectureDocument("prompt"), asr_server.AudioBuffer()
        )
        lecture.doc.update_draft("seg_0001", 0, 8000, "错误草稿")
        corrector.correct(lecture, bytes(16000), context_hint="导数")
        self.assertEqual(model.transcribe.call_args.kwargs["context"], "课堂\n导数")


class MLXCorrectorTests(unittest.TestCase):
    def make_corrector(self, context="", loader=None):
        self.model = Mock()
        module = Mock()
        factory = module.Qwen3ASR.from_pretrained
        factory.return_value = self.model
        factory.side_effect = loader
        with patch.dict(sys.modules, qwen3_asr_mlx=module):
            corrector = asr_server.MLXQwenCorrector("model", context)
        self.addCleanup(corrector.executor.shutdown)
        factory.assert_called_once_with("model")
        return corrector

    def test_mlx_load_and_inference_share_a_single_thread(self):
        threads = []

        def load(path):
            threads.append(threading.current_thread())
            return self.model

        def transcribe(*args, **kwargs):
            threads.append(threading.current_thread())
            return SimpleNamespace(text="校正")

        corrector = self.make_corrector(loader=load)
        self.model.transcribe.side_effect = transcribe
        with ThreadPoolExecutor(max_workers=3) as clients:
            calls = [clients.submit(corrector.correct, asr_server.Session(), bytes(16000))
                     for _ in range(6)]
            self.assertEqual([call.result(timeout=5) for call in calls], ["校正"] * 6)
        self.assertEqual(len(threads), 7)
        self.assertEqual(len(set(threads)), 1)
        self.assertIsNot(threads[0], threading.current_thread())

    def test_pcm_is_normalized_and_context_is_forwarded(self):
        corrector = self.make_corrector("基础上下文")
        self.model.transcribe.return_value = SimpleNamespace(text="  校正文字  ")
        session = asr_server.Session(final_text="前一段")
        pcm = np.full(8000, 16384, dtype="<i2").tobytes()
        self.assertEqual(corrector.correct(session, pcm), "校正文字")
        args, kwargs = self.model.transcribe.call_args
        self.assertEqual(kwargs, dict(language=None, max_tokens=128, context="基础上下文",
                                      repetition_penalty=1.0))
        self.assertEqual(args[0].dtype, np.float32)
        np.testing.assert_array_equal(args[0], np.full(8000, 0.5))
        corrector.correct(session, pcm * 16)
        self.assertEqual(self.model.transcribe.call_args.kwargs["max_tokens"], 128)
        corrector.correct(session, pcm * 40)
        self.assertEqual(self.model.transcribe.call_args.kwargs["max_tokens"], 256)

    def test_real_repetitions_are_kept_without_a_second_pass(self):
        corrector = self.make_corrector()
        text = "别别别，先看第一定律。第一定律指的是什么？"
        self.model.transcribe.return_value = SimpleNamespace(text=text)
        self.assertEqual(corrector.correct(None, bytes(16000)), text)
        self.model.transcribe.assert_called_once()

    def test_cpu_start_failure_does_not_disable_mlx_or_enter_the_prompt(self):
        corrector = self.make_corrector("课堂")
        corrector._verify_enabled = True
        worker = Mock()
        worker.submit.side_effect = RuntimeError("closed")
        corrector.acoustic = worker
        with patch("mlx_decode.transcribe", return_value="继续上课。") as verify:
            with self.assertLogs(level="ERROR"):
                text, echo = corrector._infer_with_status(bytes(16000), None, "继续")
        self.assertTrue(corrector._verify_enabled)
        self.assertEqual((text, echo), ("继续上课。", False))
        self.assertIsNone(verify.call_args.kwargs["acoustic"])
        self.assertEqual(verify.call_args.args[2:4], ("课堂", "继续"))
        self.model.transcribe.assert_not_called()
        asr_server.close_corrector(corrector, wait=False)
        worker.close.assert_called_once_with(False)

    def test_verification_failure_disables_adapter_and_retries_native(self):
        corrector = self.make_corrector("课堂")
        corrector._verify_enabled = True
        self.model.transcribe.return_value = SimpleNamespace(text="继续上课。")
        with patch("mlx_decode.transcribe", side_effect=RuntimeError("incompatible cache")) as verify:
            with self.assertLogs(level="ERROR"):
                result = corrector._infer_with_status(bytes(16000), None, "继续")
            self.assertEqual(result, ("继续上课。", False))
            self.assertEqual(corrector._infer_with_status(bytes(16000), None, "草稿"), result)
        verify.assert_called_once()
        self.assertEqual(self.model.transcribe.call_count, 2)
        self.assertEqual(self.model.transcribe.call_args.kwargs["context"], "课堂")

    def test_boundary_verifier_cannot_bias_prompt_or_disable_first_pass(self):
        corrector = self.make_corrector("通用课堂")
        corrector._verify_enabled = corrector._boundary_enabled = True
        self.model.transcribe.return_value = SimpleNamespace(text="按原声复听。")
        pcm = bytes(16000)
        with patch("mlx_decode.transcribe", side_effect=ValueError("bad cache")) as verify:
            with self.assertLogs(level="ERROR"):
                result = corrector._infer_with_status(pcm, boundary_text="前一段。后一段。")
            self.assertEqual(result, ("按原声复听。", False))
            self.assertEqual(corrector._infer_with_status(pcm, boundary_text="另一段"), result)
        verify.assert_called_once()
        self.assertEqual(verify.call_args.args[2:4], ("通用课堂", "前一段。后一段。"))
        self.assertTrue(verify.call_args.kwargs["relisten"])
        self.assertTrue(corrector._verify_enabled)
        self.assertFalse(corrector._boundary_enabled)
        self.assertEqual(self.model.transcribe.call_count, 2)
        self.assertEqual(self.model.transcribe.call_args.kwargs["context"], "通用课堂")

    def test_boundary_relisten_requires_a_clean_single_window_and_checks_echo(self):
        corrector = self.make_corrector("通用课堂")
        corrector._boundary_enabled = True
        self.model.transcribe.return_value = SimpleNamespace(text="复听。")
        pcm = bytes(16000)
        with patch("mlx_decode.transcribe", return_value="通用课堂") as verify:
            self.assertEqual(corrector._infer_with_status(pcm, boundary_text="前后"), ("", True))
            self.assertEqual(corrector._infer_with_status(pcm, "定理", boundary_text="前后"), ("复听。", False))
            self.assertEqual(corrector._infer_with_status(pcm * 61, boundary_text="前后"), ("复听。", False))
        verify.assert_called_once()
        self.assertEqual(self.model.transcribe.call_count, 2)

    def test_verified_draft_still_checks_echo_and_decode_loop(self):
        corrector = self.make_corrector("课堂讲义")
        corrector._verify_enabled = True
        self.model.transcribe.return_value = SimpleNamespace(text="重新开始。")
        with patch("mlx_decode.transcribe", side_effect=["课堂讲义", "今天学习" * 8]) as verify:
            self.assertEqual(corrector._infer_with_status(bytes(16000), None, "今天"), ("", True))
            self.assertEqual(corrector._infer_with_status(bytes(16000), None, "今天"), ("重新开始。", False))
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(verify.call_args.args[2:4], ("课堂讲义", "今天"))
        self.model.transcribe.assert_called_once()
        self.assertEqual(self.model.transcribe.call_args.kwargs["repetition_penalty"], 1.2)

    def test_decode_loop_retries_once_with_same_audio_and_hint(self):
        corrector = self.make_corrector("物理课")
        self.model.transcribe.side_effect = [
            SimpleNamespace(text="今天我们讲什么，" * 8), SimpleNamespace(text="今天我们讲动量。")
        ]
        self.assertEqual(corrector.correct(None, bytes(16000), "动量"), "今天我们讲动量。")
        first, retry = self.model.transcribe.call_args_list
        self.assertIs(first.args[0], retry.args[0])
        self.assertEqual(first.kwargs["repetition_penalty"], 1.0)
        self.assertEqual(retry.kwargs, first.kwargs | {"repetition_penalty": 1.2})
        self.assertEqual(retry.kwargs["context"], "物理课\n动量")

    def test_bad_retry_allows_draft_fallback(self):
        for retry in ("啊" * 60, "中文课堂准确转写老师原话"):
            with self.subTest(retry=retry):
                corrector = self.make_corrector("中文课堂，准确转写老师原话")
                self.model.transcribe.side_effect = [
                    SimpleNamespace(text="然后，" * 30), SimpleNamespace(text=retry)
                ]
                self.assertEqual(corrector.correct(None, bytes(16000)), "")
                self.assertEqual(self.model.transcribe.call_count, 2)

    def test_prompt_echo_falls_back_to_draft(self):
        corrector = self.make_corrector("中文课堂，准确转写老师原话")
        self.model.transcribe.return_value = SimpleNamespace(text="中文课堂。准确转写老师原话。")
        self.assertEqual(corrector.correct(asr_server.Session(), bytes(16000)), "")

    def test_short_audio_skips_inference(self):
        corrector = self.make_corrector()
        self.assertEqual(corrector.correct(asr_server.Session(), bytes(2000)), "")
        self.model.transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
