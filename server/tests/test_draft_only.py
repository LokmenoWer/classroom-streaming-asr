"""Exercise both protocols with revisable streaming hypotheses and no Qwen."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asr_server as asr
import sherpa_recognizer

PCM = b"\x10\x27" * 4800  # one 300 ms draft update


class DraftOnlyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.files = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(asr, "RECORDINGS", self.files))
        self.enterContext(patch.object(asr, "CONFIG_PATH", self.files / "config.json"))
        self.factory = self.enterContext(patch.object(sherpa_recognizer, "SherpaRecognizer"))
        self.recognizer = SimpleNamespace(device="cpu", returns_full_text=True, recognize=Mock())
        self.factory.return_value = self.recognizer
        config = dict(qwen_backend="none", streaming_backend="sherpa-onnx", model="test",
                      min_segment_seconds=0.8, max_segment_seconds=0.8, long_silence_seconds=0.2)
        with patch.dict(sys.modules, {"funasr": None, "torch": None, "qwen_asr": None}):
            self.app = asr.AsrServer(config)
        self.assertIsNone(self.app.corrector)
        self.packets = []

    async def send(self, raw):
        self.packets.append(json.loads(raw))

    async def start(self):
        lecture, gen = await self.app._v2_handle_start(self, {
            "lecture_id": "light", "sample_rate": 16000, "channels": 1, "report_progress": True,
        })
        self.assertIsNone(lecture.engine)
        self.assertIsNone(lecture.correction_task)
        self.addCleanup(lecture.storage.close)
        self.addAsyncCleanup(self.app._v2_stop_workers, lecture)
        return lecture, gen

    async def feed(self, lecture, gen, pcm):
        frame = b"ASR2" + struct.pack("<Q", lecture.storage.acked_audio_samples) + pcm
        await self.app._v2_handle_binary(lecture, gen, frame)
        await lecture.audio_queue.join()

    async def test_health_and_idle_reload_keep_streaming_backend(self):
        connection = Mock()
        connection.respond.return_value.headers = {"Content-Type": "text/plain"}
        await self.app.health_request(connection, SimpleNamespace(path="/health"))
        status = json.loads(connection.respond.call_args.args[1])
        self.assertEqual(status["streaming_backend"], "sherpa-onnx")
        self.assertEqual(status["draft_threads"], 1)
        self.assertEqual(status["corrector_backend"], "none")
        self.assertEqual(status["corrector"], "none")
        self.assertFalse(status["acoustic_coverage"])
        new = dict(self.app.config, draft_threads=2)
        asr.CONFIG_PATH.write_text(json.dumps(new))
        await self.app.reload_tuning()
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(self.factory.call_args.args[0]["draft_threads"], 2)
        with self.assertRaisesRegex(ValueError, "streaming_backend"):
            asr.create_recognizer({"streaming_backend": "unknown"})

    async def test_v1_revisions_and_final_flush_do_not_duplicate_words(self):
        self.recognizer.recognize.side_effect = ["甲", "乙", "乙丙"]
        session = asr.Session(compact_text=True, audio_queued_bytes=asr.DRAFT_BACKLOG_BYTES + 1)
        await self.app.process_audio(self, session, PCM * 2)
        await self.app.process_audio(self, session, b"", final=True)
        self.assertEqual([p["draft_text"] for p in self.packets], ["甲", "乙", ""])
        self.assertEqual(self.packets[-1]["stage"], "corrected")
        self.assertEqual(self.packets[-1]["text"], "乙丙")
        self.assertEqual(session.combined_text(), "乙丙")
        self.assertTrue(session.correction_queue.empty())

    async def test_v1_failed_flush_reports_error_and_keeps_last_hypothesis(self):
        self.recognizer.recognize.side_effect = ["草稿", RuntimeError("failed flush")]
        session = asr.Session()
        with self.assertLogs("classroom-asr", level="ERROR"):
            await self.app.process_audio(self, session, PCM, final=True)
        await self.app.finish(self, session)
        self.assertEqual(self.packets[1]["code"], "draft_failed")
        self.assertEqual(self.packets[-1]["transcript"], "草稿")
        self.assertFalse(self.packets[-1]["complete"])

    async def test_v2_final_hypothesis_preserves_edit_progress_and_saved_history(self):
        self.recognizer.recognize.side_effect = ["甲倒数", "求倒数", "求倒数。", "下一段"]
        lecture, gen = await self.start()
        await self.feed(lecture, gen, PCM * 2)
        self.assertEqual(lecture.final_text, "求倒数")
        await self.app._v2_handle_json(lecture, gen, {
            "type": "edit", "edit_id": "fix", "base_version": lecture.doc.doc_version,
            "ops": [{"start": 1, "end": 3, "old_text": "倒数", "new_text": "导数",
                     "left_context": "求", "right_context": ""}],
        })
        self.assertEqual(self.packets[-1]["status"], "applied")
        await self.app._v2_handle_json(lecture, gen, {"type": "pause", "event_id": "pause1"})
        self.assertEqual(lecture.recognized_samples, 9600)
        self.assertEqual(lecture.final_text, "求导数。")
        await self.app._v2_handle_json(lecture, gen, {"type": "resume", "event_id": "resume1"})
        await self.feed(lecture, gen, PCM[:3200])
        await self.app._v2_save(lecture, 11200, force=False)
        done = self.packets[-1]
        self.assertTrue(done["complete"], done["issues"])
        self.assertEqual(done["transcript"], "求导数。下一段")
        self.assertEqual(set(lecture.progress().values()), {11200})
        self.assertEqual([s["state"] for s in done["segments"]], ["finalized", "finalized"])
        self.assertNotIn("pending_correction", str(self.packets))
        self.assertEqual((self.files / "light.txt").read_text(encoding="utf-8"), done["transcript"])
        await self.app._v2_on_disconnect(lecture, gen)
        history = json.loads(await self.app._history_reply({
            "type": "history", "protocol_version": 2, "op": "read", "lecture_id": "light",
        }, False))
        self.assertTrue(history["item"]["complete"])
        self.assertTrue(history["segments"][0]["edited"])
        self.assertEqual("".join(s["text"] for s in history["segments"]), done["transcript"])

    async def test_v2_burst_keeps_incremental_frames_even_when_behind(self):
        self.recognizer.returns_full_text = False
        self.recognizer.recognize.side_effect = lambda session, block, final: "" if final else "甲"
        lecture, gen = await self.start()
        await self.feed(lecture, gen, PCM * 16)  # 4.8 seconds delivered at once
        await self.app._v2_save(lecture, 76800, force=False)
        self.assertEqual(self.packets[-1]["transcript"], "甲" * 12)
        self.assertTrue(self.packets[-1]["complete"])
        self.assertTrue(lecture.correction_queue.empty())

    async def test_v2_restart_replays_only_uncommitted_audio(self):
        self.recognizer.recognize.side_effect = ["甲", "甲乙", "甲乙", "丙", "丙", "丁"]
        lecture, gen = await self.start()
        await self.feed(lecture, gen, PCM * 3 + PCM[:6400])  # 0.8s closed and 0.3s draft
        self.assertEqual(lecture.final_text, "甲乙丙")
        await self.app._v2_on_disconnect(lecture, gen)
        await self.app._v2_stop_workers(lecture)
        self.app.lectures.clear()
        restored, _ = await self.start()
        await self.app._v2_save(restored, 17600, force=False)
        self.assertEqual(self.packets[-1]["transcript"], "甲乙丁")
        self.assertTrue(self.packets[-1]["complete"])
        self.assertEqual(restored.contiguous_recognized_samples, 17600)

    async def test_v2_silence_and_retraction_to_empty(self):
        self.recognizer.recognize.side_effect = ["幻听", "", ""]
        lecture, gen = await self.start()
        await self.feed(lecture, gen, bytes(19200))
        await self.app._v2_save(lecture, 9600, force=False)
        self.assertEqual(lecture.final_text, "")
        self.assertEqual(lecture.handled_silence_ranges, [[0, 9600]])
        self.assertEqual(lecture.contiguous_recognized_samples, 9600)
        self.assertTrue(lecture.correction_queue.empty())
        self.assertTrue(self.packets[-1]["complete"])

    async def test_v2_decoder_error_keeps_text_and_marks_missing_coverage(self):
        self.recognizer.recognize.side_effect = ["保留", RuntimeError("stream failed")]
        lecture, gen = await self.start()
        await self.feed(lecture, gen, PCM)
        with self.assertLogs("classroom-asr", level="WARNING"):
            await self.app._v2_save(lecture, 4800, force=False)
        done = self.packets[-1]
        self.assertFalse(done["complete"])
        self.assertEqual(done["transcript"], "保留")
        self.assertEqual(done["recognized_samples"], 0)
        self.assertIn("failed_segments:1", done["issues"])
        self.assertIn("uncovered_audio:4800", done["issues"])
