"""Test streaming state and model selection without ONNX weights or a runtime."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sherpa_recognizer as sherpa
from audio import AudioBuffer, SAMPLE_RATE


class SherpaRecognizerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(sherpa, "_ROOT", root))
        self.directory = root / "model"
        self.directory.mkdir()
        for name in ("tokens.txt", "encoder-99.onnx", "encoder-99.int8.onnx",
                     "decoder.onnx", "joiner.int8.onnx", "model.int8.onnx"):
            (self.directory / name).touch()
        self.factory = Mock()
        module = SimpleNamespace(OnlineRecognizer=self.factory)
        self.enterContext(patch.dict(sys.modules, sherpa_onnx=module))

    def make(self, **kwargs):
        return sherpa.SherpaRecognizer({"model": "model", **kwargs})

    def test_transducer_prefers_int8_encoder_joiner_and_float_decoder(self):
        (self.directory / "decoder.int8.onnx").touch()
        recognizer = self.make()
        self.assertEqual((recognizer.backend, recognizer.device), ("sherpa-onnx", "cpu"))
        self.assertTrue(recognizer.returns_full_text)
        self.factory.from_transducer.assert_called_once_with(
            tokens=str(self.directory / "tokens.txt"), encoder=str(self.directory / "encoder-99.int8.onnx"),
            decoder=str(self.directory / "decoder.onnx"), joiner=str(self.directory / "joiner.int8.onnx"),
            provider="cpu", num_threads=1, decoding_method="greedy_search", enable_endpoint_detection=False,
        )

    def test_explicit_overrides_and_model_families(self):
        (self.directory / "words.txt").touch()
        self.make(model=str(self.directory), sherpa_model_type="paraformer",
                  sherpa_tokens="words.txt", sherpa_encoder="encoder-99.onnx", draft_threads=3)
        opts = self.factory.from_paraformer.call_args.kwargs
        self.assertEqual(opts["encoder"], str(self.directory / "encoder-99.onnx"))
        self.assertEqual(opts["tokens"], str(self.directory / "words.txt"))
        self.assertEqual(opts["num_threads"], 3)
        self.assertNotIn("joiner", opts)
        self.make(sherpa_model_type="zipformer2_ctc")
        opts = self.factory.from_zipformer2_ctc.call_args.kwargs
        self.assertEqual(opts["model"], str(self.directory / "model.int8.onnx"))
        self.assertNotIn("encoder", opts)

    def test_rejects_ambiguous_or_missing_files_before_loading(self):
        for opts in ({"draft_threads": 0}, {"draft_threads": True}, {"streaming_device": "cuda"},
                     {"sherpa_model_type": "offline"}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.make(**opts)
        with self.assertRaises(FileNotFoundError):
            self.make(model="missing")
        with self.assertRaisesRegex(FileNotFoundError, "sherpa_decoder"):
            self.make(sherpa_decoder="missing.onnx")
        (self.directory / "encoder-2.int8.onnx").touch()
        with self.assertRaisesRegex(ValueError, "sherpa_encoder"):
            self.make()
        self.factory.from_transducer.assert_not_called()
        self.make(sherpa_encoder="encoder-99.int8.onnx")

    def test_optional_runtime_error_explains_installation(self):
        with patch.dict(sys.modules, sherpa_onnx=None), self.assertRaisesRegex(
            ImportError, "requirements-sherpa.txt"
        ):
            self.make()

    def test_failed_final_decode_releases_only_its_stream(self):
        recognizer = self.make()
        model = recognizer.model
        model.is_ready.return_value = True
        model.decode_stream.side_effect = RuntimeError("decode failed")
        session = SimpleNamespace(cache={"other": 1})
        with self.assertRaisesRegex(RuntimeError, "decode failed"):
            recognizer.recognize(session, b"", is_final=True)
        self.assertEqual(session.cache, {"other": 1})

    def test_revisions_and_session_cache_lifetime(self):
        recognizer = self.make()
        model = recognizer.model
        a, b = SimpleNamespace(cache={}), SimpleNamespace(cache={})
        one, two, three = Mock(), Mock(), Mock()
        model.create_stream.side_effect = [one, two, three]
        model.is_ready.return_value = False
        model.get_result.side_effect = ["倒数", "物理", "导数", "", "物理课", "再来"]
        pcm = b"\x00\x80\x00\x40"
        results = [recognizer.recognize(s, pcm) for s in (a, b, a, a)]
        self.assertEqual(results, ["倒数", "物理", "导数", ""])
        a.cache.clear()
        self.assertEqual(recognizer.recognize(b, b"", True), "物理课")
        self.assertEqual(recognizer.recognize(a, pcm), "再来")
        self.assertEqual(model.get_result.call_args_list, [call(s) for s in (one, two, one, one, two, three)])
        self.assertFalse(b.cache)
        rate, samples = one.accept_waveform.call_args.args
        self.assertEqual(rate, SAMPLE_RATE)
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_array_equal(samples, [-1, .5])
        one.input_finished.assert_not_called()
        two.input_finished.assert_called_once_with()

    def test_final_packet_drains_decoder_without_changing_audio(self):
        for reason in ("silence", "max_duration", "finalize"):
            with self.subTest(reason=reason):
                recognizer = self.make()
                model = recognizer.model
                model.reset_mock()
                stream = Mock()
                model.create_stream.return_value = stream
                model.is_ready.side_effect = [False, True, True, False]
                model.get_result.side_effect = ["结", "结束"]
                config = {"min_segment_seconds": .2, "max_segment_seconds": .45}
                audio = AudioBuffer(config)
                pcm = b"\x00\x40" * 4800
                if reason == "silence":
                    pcm += bytes(4160)
                if reason == "max_duration":
                    pcm += b"\x00\x40" * 2400
                session = SimpleNamespace(cache={})
                results = []
                for block, segment in audio.feed(pcm, final=True):
                    results.append(recognizer.recognize(session, block, segment is not None))
                self.assertEqual(audio.last_cut_info.cut_reason, reason)
                self.assertEqual(segment, pcm)
                self.assertEqual(results, ["结", "结束"])
                self.assertFalse(session.cache)
                self.assertEqual(model.decode_stream.call_args_list, [call(stream), call(stream)])
                stream.input_finished.assert_called_once_with()
                samples = np.concatenate([c.args[1] for c in stream.accept_waveform.call_args_list])
                np.testing.assert_array_equal(samples[:len(pcm) // 2] * 32768, np.frombuffer(pcm, "<i2"))
                np.testing.assert_array_equal(samples[len(pcm) // 2:], np.zeros(SAMPLE_RATE))
