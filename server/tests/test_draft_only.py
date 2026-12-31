"""Exercise the original Android protocol without downloading either ASR model."""
import asyncio
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr_server as asr
import sherpa_recognizer

PCM = b"\x01\x10" * 7680  # 480 ms
START = dict(type="start", channels=1, sample_rate=16000)


class Socket:
    request = SimpleNamespace(path="/ws?token=test")
    remote_address = ("127.0.0.1", 12345)

    def __init__(self, messages):
        self.messages = messages
        self.sent = []

    async def __aiter__(self):
        for msg in self.messages:
            yield msg if isinstance(msg, bytes) else json.dumps(msg)

    async def send(self, raw):
        self.sent.append(json.loads(raw))


class ServerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(asr, "RECORDINGS", self.root))
        self.recognizer = SimpleNamespace(
            backend="sherpa-onnx", device="cpu", returns_full_text=True, recognize=Mock(),
        )
        self.enterContext(patch.object(sherpa_recognizer, "SherpaRecognizer", return_value=self.recognizer))
        self.config = dict(token="test", model="local", streaming_backend="sherpa-onnx",
                           qwen_backend="none", max_segment_seconds=1.44)
        with patch.dict(sys.modules, {"funasr": None, "torch": None, "qwen_asr": None}):
            self.app = asr.AsrServer(self.config)
        self.assertIsNone(self.app.corrector)

    async def exchange(self, *messages):
        ws = Socket([START, *messages])
        await asyncio.wait_for(self.app.handle(ws), timeout=3)
        self.assertEqual(ws.sent[0], {"type": "ready"})
        return ws.sent[1:]

    def audio_calls(self):
        return [call.args[1:] for call in self.recognizer.recognize.call_args_list]

    async def test_revisions_commit_once_at_cut_and_keep_pause_edits(self):
        self.recognizer.recognize.side_effect = ["甲", "乙", "乙丙", "后", "后半"]
        packets = await self.exchange(PCM, PCM, PCM, {"type": "pause"},
                                      {"type": "resume", "text": "手改。"}, PCM, {"type": "pause"},
                                      {"type": "save", "text": "手改。后半。"})
        self.assertEqual(self.audio_calls(), [(PCM, False), (PCM, False), (PCM, True), (PCM, False), (b"", True)])
        self.assertEqual([m["transcript"] for m in packets if m["type"] == "paused"], ["乙丙", "手改。后半"])
        # RecordingService appends corrected.text and replaces the two live fields.
        text = [m for m in packets if m["type"] == "text"]
        self.assertEqual([m["draft_text"] for m in text], ["甲", "乙", "", "后", ""])
        self.assertEqual([m["text"] for m in text if m["stage"] == "corrected"], ["乙丙", "后半"])
        self.assertTrue(all(not m["pending_text"] for m in text))
        done = packets[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["transcript"], "手改。后半。")
        path = self.root / done["recording"]
        self.assertEqual(path.with_suffix(".txt").read_text(encoding="utf-8"), done["transcript"])
        with wave.open(str(path.with_suffix(".wav")), "rb") as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), PCM * 4)

    async def test_retract_to_empty_and_no_extra_flush_after_silence_cut(self):
        self.config.update(min_segment_seconds=0.9, silence_seconds=0.48)
        self.recognizer.recognize.side_effect = ["误识", "", ""]
        quiet = bytes(len(PCM))
        packets = await self.exchange(PCM, PCM, quiet, {"type": "stop"})
        self.assertEqual([p["draft_text"] for p in packets if p["type"] == "text"], ["误识", "", ""])
        self.assertEqual(packets[-1]["transcript"], "")
        self.assertEqual(self.audio_calls(), [(PCM, False), (PCM, False), (quiet, True)])

    async def test_save_before_pause_preserves_unflushed_audio(self):
        self.recognizer.recognize.side_effect = ["当", "当前"]
        packets = await self.exchange(PCM, {"type": "save"})
        self.assertEqual(packets[-1]["transcript"], "当前")
        self.assertEqual(packets[-2]["stage"], "corrected")

    async def test_save_with_explicit_full_text_does_not_append_the_tail(self):
        self.recognizer.recognize.side_effect = ["当", "当前"]
        packets = await self.exchange(PCM, {"type": "save", "text": "当前。"})
        self.assertEqual(packets[-1]["transcript"], "当前。")

    async def test_disconnect_flushes_once_to_disk(self):
        self.recognizer.recognize.side_effect = ["开", "开始"]
        await self.exchange(PCM)
        self.assertEqual(self.audio_calls(), [(PCM, False), (b"", True)])
        self.assertEqual(next(self.root.glob("*.txt")).read_text(encoding="utf-8"), "开始")

    async def test_flush_failure_keeps_draft_and_never_claims_success(self):
        self.recognizer.recognize.side_effect = ["保留", RuntimeError("decoder failed")]
        with self.assertLogs("classroom-asr", "ERROR"):
            packets = await self.exchange(PCM, {"type": "stop"})
        self.assertEqual(packets[-1]["type"], "error")
        self.assertFalse(any(m["type"] == "done" for m in packets))
        self.assertEqual(next(self.root.glob("*.txt")).read_text(encoding="utf-8"), "保留")

    async def test_stream_failure_preserves_text_without_reusing_failed_decoder(self):
        self.recognizer.recognize.side_effect = ["前文", RuntimeError("stream failed")]
        with self.assertLogs("classroom-asr", "ERROR"):
            packets = await self.exchange(PCM, PCM)
        self.assertEqual(packets[-1]["type"], "error")
        self.assertEqual(len(self.audio_calls()), 2)
        self.assertEqual(next(self.root.glob("*.txt")).read_text(encoding="utf-8"), "前文")

    async def test_fun_asr_without_qwen_commits_incremental_tokens_at_cut(self):
        with patch.object(asr, "StreamingRecognizer") as factory:
            self.app = asr.AsrServer(dict(self.config, streaming_backend="funasr"))
        factory.return_value.returns_full_text = False
        factory.return_value.recognize.side_effect = ["甲", "乙", "丙"]
        packets = await self.exchange(PCM, PCM, PCM, {"type": "stop"})
        self.assertEqual(packets[-1]["transcript"], "甲乙丙")
        self.assertEqual(packets[-2]["stage"], "corrected")
        self.assertEqual(factory.return_value.recognize.call_args.args[1:], (PCM, True))

    async def test_sherpa_with_qwen_corrects_original_pcm_and_falls_back_on_empty(self):
        with patch.object(asr, "QwenCorrector") as factory:
            self.app = asr.AsrServer(dict(self.config, qwen_backend="pytorch"))
        correct = factory.return_value.correct
        correct.side_effect = ["校正", ""]
        self.recognizer.recognize.side_effect = ["甲", "乙", "乙丙", "尾", "尾段"]
        packets = await self.exchange(PCM, PCM, PCM, PCM, {"type": "stop"})
        self.assertEqual([c.args[1] for c in correct.call_args_list], [PCM * 3, PCM])
        self.assertEqual(packets[-1]["transcript"], "校正尾段")
        self.assertEqual([m["text"] for m in packets if m.get("stage") == "corrected"], ["校正", "尾段"])

    async def test_legacy_defaults_keep_incremental_drafts_and_qwen(self):
        with patch.object(asr, "StreamingRecognizer") as factory, patch.object(asr, "QwenCorrector") as qwen:
            self.app = asr.AsrServer({"model": "original", "token": "test"})
        factory.assert_called_once_with("original", "cpu")
        factory.return_value.recognize.side_effect = ["上", "下", ""]
        qwen.return_value.correct.return_value = "上下。"
        packets = await self.exchange(PCM, PCM, {"type": "stop"})
        self.assertEqual([p["draft_text"] for p in packets if p.get("stage") == "draft"], ["上", "上下"])
        self.assertEqual(qwen.return_value.correct.call_args.args[1], PCM * 2)
        self.assertEqual(packets[-1]["transcript"], "上下。")

    async def test_health_and_invalid_settings(self):
        connection = Mock()
        await self.app.health_request(connection, SimpleNamespace(path="/health"))
        health = json.loads(connection.respond.call_args.args[1])
        self.assertEqual(health["streaming_backend"], "sherpa-onnx")
        self.assertEqual(health["corrector_backend"], "none")
        self.assertEqual(health["corrector"], "none")
        with self.assertRaisesRegex(ValueError, "streaming_backend"):
            asr.create_recognizer({"streaming_backend": "unknown"})
        with self.assertRaisesRegex(ValueError, "qwen_backend"):
            asr.create_corrector({"qwen_backend": "unknown"})
