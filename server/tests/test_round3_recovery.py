import asyncio
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr_server
from document import LectureDocument
from storage import LectureStorage


def pack_asr2(start_sample: int, pcm: bytes) -> bytes:
    return b"ASR2" + struct.pack("<Q", start_sample) + pcm


class Round3RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.files = Path(temp)
        self.enterContext(patch.object(asr_server, "RECORDINGS", self.files))
        self.enterContext(patch.object(asr_server, "CONFIG_PATH", self.files / "config.json"))
        self.config = dict(
            token="r3-token",
            model="local",
            min_segment_seconds=0.5,
            max_segment_seconds=0.5,
            silence_seconds=0.1,
            long_silence_seconds=0.6,
        )
        with patch.object(asr_server, "StreamingRecognizer"), patch.object(asr_server, "create_corrector"):
            self.app = asr_server.AsrServer(self.config)
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "草稿"
        self.app.corrector.correct.return_value = "校正。"
        self.server = await serve(self.app.handle, "127.0.0.1", 0, ping_interval=None)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()

    def uri(self):
        return f"ws://127.0.0.1:{self.port}/ws?token=r3-token"

    async def recv(self, ws, timeout=3.0):
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        return json.loads(raw)

    async def recv_until(self, ws, msg_type, *, predicate=None, max_msgs=50):
        seen = []
        for _ in range(max_msgs):
            data = await self.recv(ws)
            seen.append(data)
            if data.get("type") == msg_type and (predicate is None or predicate(data)):
                return data, seen
        self.fail(f"Expected {msg_type}, saw: {seen}")

    async def start_v2(self, ws, lecture_id, **extra):
        payload = {
            "type": "start",
            "protocol_version": 2,
            "lecture_id": lecture_id,
            "sample_rate": 16000,
            "channels": 1,
            "encoding": "pcm16",
            "compact_text": True,
            "report_progress": True,
            **extra,
        }
        await ws.send(json.dumps(payload))
        ready, _ = await self.recv_until(ws, "ready")
        return ready

    async def test_pending_correction_replay_on_restart(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        st = LectureStorage(self.files, "lec_replay_pc")
        st.append_pcm(0, pcm)
        doc = LectureDocument("lec_replay_pc")
        doc.update_draft("seg_0001", 0, 8000, "待校正草稿内容")
        doc.mark_pending_correction("seg_0001", 8000)
        st.save_state({
            "protocol_version": 2,
            "lecture_id": "lec_replay_pc",
            "state": "paused",
            "acked_audio_samples": 8000,
            "recognized_samples": 0,
            "processed_samples": 8000,
            "document": doc.to_dict(),
        }, transcript="待校正草稿内容")
        st.close()

        self.app.corrector.correct.return_value = "重启后成功校正。"
        async with connect(self.uri()) as ws:
            ready = await self.start_v2(ws, "lec_replay_pc", sync_only=True)
            self.assertEqual(ready["recognized_samples"], 8000)
            self.assertEqual(ready["snapshot"]["transcript"], "重启后成功校正。")
            self.assertEqual(ready["snapshot"]["segments"][0]["state"], "provisional")

            await ws.send(json.dumps({"type": "save", "lecture_id": "lec_replay_pc", "final_audio_samples": 8000}))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["saved"])
            self.assertTrue(done["complete"])
            self.assertEqual(done["issues"], [])
            self.assertEqual(done["transcript"], "重启后成功校正。")

    async def test_draft_recognizer_exception_still_cuts_and_corrects(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = RuntimeError("paraformer boom")
        self.app.corrector.correct.return_value = "Qwen依然完成校正。"

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_draft_exc")
            await ws.send(pack_asr2(0, pcm))
            await self.recv_until(ws, "audio_ack")
            await ws.send(json.dumps({"type": "save", "lecture_id": "lec_draft_exc", "final_audio_samples": 8000}))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["saved"])
            self.assertTrue(done["complete"])
            self.assertEqual(done["transcript"], "Qwen依然完成校正。")

    async def test_write_before_edit_ack_rolls_back_on_persist_failure(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "求倒数"
        self.app.corrector.correct.return_value = "求倒数。"

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_persist_fail")
            await ws.send(pack_asr2(0, pcm[:9600]))
            p1, _ = await self.recv_until(ws, "doc_patch")
            base_ver = p1["doc_version"]

            with patch.object(LectureStorage, "save_state", side_effect=OSError("disk full")):
                await ws.send(json.dumps({
                    "type": "edit",
                    "lecture_id": "lec_persist_fail",
                    "edit_id": "e_fail_1",
                    "base_version": base_ver,
                    "ops": [{"start": 1, "end": 3, "old_text": "倒数", "new_text": "导数", "left_context": "求", "right_context": ""}],
                }))
                ack, seen = await self.recv_until(ws, "edit_ack")
                self.assertEqual(ack["status"], "persist_failed")
                self.assertFalse(
                    any(m.get("type") == "doc_patch" and "e_fail_1" in m.get("acked_edit_ids", []) for m in seen)
                )

            lecture = self.app.lectures["lec_persist_fail"]
            self.assertEqual(lecture.doc.rendered_text(), "求倒数")
            self.assertNotIn("e_fail_1", lecture.doc.applied_edit_ids)

            # Retry once disk is healthy -> applies and acks cleanly!
            await ws.send(json.dumps({
                "type": "edit",
                "lecture_id": "lec_persist_fail",
                "edit_id": "e_fail_1",
                "base_version": base_ver,
                "ops": [{"start": 1, "end": 3, "old_text": "倒数", "new_text": "导数", "left_context": "求", "right_context": ""}],
            }))
            patch_ok, _ = await self.recv_until(ws, "doc_patch", predicate=lambda m: "e_fail_1" in m.get("acked_edit_ids", []))
            self.assertEqual(patch_ok["segments"][0]["text"], "求导数")
            ack_ok, _ = await self.recv_until(ws, "edit_ack")
            self.assertEqual(ack_ok["status"], "applied")

    async def test_delayed_audio_ack_connection_takeover_dedups_and_preserves_tail(self):
        c1 = np.full(8000, 1500, dtype="<i2").tobytes()
        c2 = np.full(8000, 1600, dtype="<i2").tobytes()
        drafts = iter(["第一句", "第二句"])
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else next(drafts, "")
        qwen_outs = iter(["第一句。", "第二句。"])
        self.app.corrector.correct.side_effect = lambda s, p, context_hint=None: next(qwen_outs, "第二句。")

        ws1 = await connect(self.uri())
        ws2 = await connect(self.uri())
        try:
            await self.start_v2(ws1, "lec_takeover")
            await ws1.send(pack_asr2(0, c1))
            await self.recv_until(ws1, "audio_ack")

            # ws2 takes over while ws1 might still have stale frames / delayed acks.
            ready2 = await self.start_v2(ws2, "lec_takeover")
            self.assertLessEqual(ready2["recognized_samples"], ready2["acked_audio_samples"])
            self.assertEqual(ready2["acked_audio_samples"], 8000)

            # ws2 replays overlapping chunk [4000, 16000) -> dedups [4000, 8000), feeds [8000, 16000).
            await ws2.send(pack_asr2(4000, c1[8000:] + c2))
            ack2, _ = await self.recv_until(ws2, "audio_ack")
            self.assertEqual(ack2["acked_audio_samples"], 16000)

            await ws2.send(json.dumps({"type": "save", "lecture_id": "lec_takeover", "final_audio_samples": 16000}))
            done, _ = await self.recv_until(ws2, "done")
            self.assertTrue(done["saved"])
            self.assertTrue(done["complete"])
            self.assertLessEqual(done["recognized_samples"], done["acked_audio_samples"])
            self.assertEqual(done["transcript"], "第一句。第二句。")
        finally:
            await ws1.close()
            await ws2.close()

    async def test_idempotent_save_after_reconnect_reports_saved_state(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        self.app.corrector.correct.return_value = "保存完成。"
        async with connect(self.uri()) as ws1:
            await self.start_v2(ws1, "lec_idem_save")
            await ws1.send(pack_asr2(0, pcm))
            await self.recv_until(ws1, "audio_ack")
            await ws1.send(json.dumps({"type": "save", "lecture_id": "lec_idem_save", "final_audio_samples": 8000}))
            done1, _ = await self.recv_until(ws1, "done")
            self.assertTrue(done1["saved"])
            self.assertTrue(done1["complete"])

        # Simulate server restart by clearing in-memory lecture cache.
        self.app.lectures.pop("lec_idem_save", None)
        async with connect(self.uri()) as ws2:
            ready = await self.start_v2(ws2, "lec_idem_save", sync_only=True)
            self.assertEqual(ready["state"], "saved")
            await ws2.send(json.dumps({"type": "save", "lecture_id": "lec_idem_save", "final_audio_samples": 8000}))
            done2, _ = await self.recv_until(ws2, "done")
            self.assertTrue(done2["saved"])
            self.assertTrue(done2["complete"])
            self.assertEqual(done2["issues"], done1["issues"])
            self.assertEqual(done2["transcript"], done1["transcript"])

    async def test_after_pause_marker_survives_silent_cut_and_paused_pre_seg_id_persists(self):
        speech = np.full(8000, 1500, dtype="<i2").tobytes()
        silence = np.zeros(8000, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "如果这个函数"
        qwen_outs = iter(["如果这个函数", "", "在零点连续。"])
        self.app.corrector.correct.side_effect = lambda s, p, context_hint=None: next(qwen_outs, "在零点连续。")

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_pause_persist")
            await ws.send(pack_asr2(0, speech))
            await self.recv_until(ws, "audio_ack")
            await ws.send(json.dumps({
                "type": "pause",
                "lecture_id": "lec_pause_persist",
                "event_id": "ev_p",
                "sample_offset": 8000,
                "reason": "manual",
            }))
            await self.recv_until(ws, "paused")

            # Verify paused_pre_seg_id persisted in state.json!
            state_on_disk = json.loads((self.files / "lec_pause_persist.state.json").read_text(encoding="utf-8"))
            self.assertEqual(state_on_disk["paused_pre_seg_id"], "seg_0001")

        # Simulate full restart: paused_pre_seg_id MUST restore cleanly!
        self.app.lectures.pop("lec_pause_persist", None)
        self.app.recognizer.recognize.side_effect = lambda s, p, final: ""
        async with connect(self.uri()) as ws2:
            ready = await self.start_v2(ws2, "lec_pause_persist")
            self.assertEqual(ready["state"], "paused")
            lecture = self.app.lectures["lec_pause_persist"]
            if hasattr(lecture.engine, "get_pause_state"):
                self.assertEqual(lecture.engine.get_pause_state().get("paused_pre_seg_id"), "seg_0001")

            await ws2.send(json.dumps({
                "type": "resume",
                "lecture_id": "lec_pause_persist",
                "event_id": "ev_r",
                "sample_offset": 8000,
            }))
            await self.recv_until(ws2, "ready")

            # Send a pure silence cut -> after_pause_marker must survive!
            await ws2.send(pack_asr2(8000, silence))
            await self.recv_until(ws2, "audio_ack")
            await asyncio.sleep(0.1)
            self.assertTrue(lecture.after_pause_marker)

            # Now send actual post-pause continuation speech.
            self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "在零点连续"
            await ws2.send(pack_asr2(16000, speech))
            await ws2.send(json.dumps({"type": "save", "lecture_id": "lec_pause_persist", "final_audio_samples": 24000}))
            done, _ = await self.recv_until(ws2, "done")
            self.assertTrue(done["saved"])
            self.assertIn("如果这个函数在零点连续", done["transcript"])

    async def test_strict_save_completeness_checks_all_issues(self):
        st = LectureStorage(self.files, "lec_strict_save")
        st.append_pcm(0, np.full(32000, 1000, dtype="<i2").tobytes())
        doc = LectureDocument("lec_strict_save")
        doc.update_draft("seg_0001", 0, 8000, "冲突句")
        doc.segments[0].state = "provisional"
        doc.segments[0].edit_conflict = True
        doc.pending_edits.append({
            "edit_id": "e_pend",
            "base_version": 5,
            "ops": [{"start": 0, "end": 1, "old_text": "x", "new_text": "y"}],
        })
        doc.update_draft("seg_0002", 8000, 16000, "未处理草稿")
        doc.segments[1].state = "draft"
        st.save_state({
            "protocol_version": 2,
            "lecture_id": "lec_strict_save",
            "state": "paused",
            "acked_audio_samples": 32000,
            "recognized_samples": 0,
            "processed_samples": 32000,
            "document": doc.to_dict(),
        }, transcript=doc.rendered_text())
        st.close()

        lecture = self.app._get_or_restore_lecture("lec_strict_save")
        issues = self.app._compute_save_issues(lecture, 32000, [])
        self.assertTrue(any(i.startswith("edit_conflicts:") for i in issues), issues)
        self.assertTrue(any(i.startswith("pending_edits:") for i in issues), issues)
        self.assertTrue(any(i.startswith("unprocessed_segments:") for i in issues), issues)
        self.assertTrue(any(i.startswith("uncovered_audio:") for i in issues), issues)

    async def test_restart_before_first_word_replays_even_a_short_processed_tail(self):
        # Paraformer consumed the first window without emitting text. No cut or
        # model cache was persisted. These samples still need to reach Qwen.
        pcm = np.full(4800, 1700, dtype="<i2").tobytes()
        st = LectureStorage(self.files, "before_word")
        st.append_pcm(0, pcm)
        st.save_state({"state": "recording", "processed_samples": 4800, "recognized_samples": 0})
        st.close()
        self.app.recognizer.recognize.side_effect = lambda *args: ""
        self.app.corrector.correct.return_value = "七。"
        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "before_word")
            await ws.send(json.dumps({"type": "save", "final_audio_samples": 4800}))
            done, _ = await self.recv_until(ws, "done")
        self.assertEqual(done["transcript"], "七。")
        self.assertEqual(done["recognized_samples"], 4800)
        self.assertTrue(done["complete"])
        self.assertEqual(self.app.corrector.correct.call_args.args[1], pcm)

    async def test_reconnect_preserves_partial_frame_and_draft_cache(self):
        self.app.recognizer.recognize.side_effect = lambda *args: ""
        first = np.full(5101, 1700, dtype="<i2").tobytes()
        second = np.full(2899, 2000, dtype="<i2").tobytes()
        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "partial")
            await ws.send(pack_asr2(0, first))
            await self.recv_until(ws, "audio_ack")
        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "partial")
            await ws.send(pack_asr2(5101, second))
            await ws.send(json.dumps({"type": "save", "final_audio_samples": 8000}))
            done, _ = await self.recv_until(ws, "done")
        self.assertTrue(done["complete"])
        self.assertEqual(done["recognized_samples"], 8000)
        self.assertEqual(self.app.corrector.correct.call_count, 1)
        self.assertEqual(self.app.corrector.correct.call_args.args[1], first + second)
        self.assertEqual(self.app.recognizer.recognize.call_count, 2)

    async def test_recovery_reads_bounded_wav_chunks_and_keeps_speech_bursts(self):
        self.config.update(min_segment_seconds=5, max_segment_seconds=5)
        # The average over the whole pending cut is below the silence floor.
        pcm = bytes(32000) + np.full(1600, 600, dtype="<i2").tobytes() + bytes(40000)
        st = LectureStorage(self.files, "burst")
        st.append_pcm(0, pcm)
        doc = LectureDocument("burst")
        doc.update_draft("seg_0001", 0, len(pcm) // 2, "")
        doc.mark_pending_correction("seg_0001", len(pcm) // 2)
        st.save_state({"state": "paused", "document": doc.to_dict()})
        st.close()
        self.app.corrector.correct.return_value = "对。"
        async with connect(self.uri()) as ws:
            ready = await self.start_v2(ws, "burst", sync_only=True)
            self.assertEqual(ready["snapshot"]["transcript"].rstrip("。"), "对")
            self.assertEqual(ready["recognized_samples"], len(pcm) // 2)

        st = LectureStorage(self.files, "bounded")
        st.append_pcm(0, bytes(16000 * 2 * 12))
        st.close()
        lecture = self.app._get_or_restore_lecture("bounded")
        self.app.recognizer.recognize.side_effect = lambda *args: ""
        with patch.object(lecture.storage, "read_pcm", wraps=lecture.storage.read_pcm) as reads:
            await self.app._catch_up_wav(lecture)
        self.assertLessEqual(max(e - s for (s, e), _ in reads.call_args_list), 5 * 16000)
        self.assertEqual(lecture.recognized_samples, 12 * 16000)

    async def test_unprocessed_subsecond_audio_blocks_complete_save(self):
        lecture = self.app._get_or_restore_lecture("missing_tail")
        lecture.storage.append_pcm(0, bytes(9600))
        self.addCleanup(lecture.storage.close)
        self.assertIn("uncovered_audio:4800", self.app._compute_save_issues(lecture, 4800, []))

    async def test_audio_gap_splits_an_open_draft_before_continuing(self):
        pcm1 = np.full(4800, 1700, dtype="<i2").tobytes()
        pcm2 = np.full(4800, 1800, dtype="<i2").tobytes()
        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "barrier")
            await ws.send(pack_asr2(0, pcm1))
            await ws.send(json.dumps({"type": "audio_gap", "event_id": "gap",
                                      "sample_offset": 4800, "duration_ms": 500}))
            await self.recv_until(ws, "event_ack")
            await ws.send(pack_asr2(4800, pcm2))
            await ws.send(json.dumps({"type": "save", "final_audio_samples": 9600}))
            done, _ = await self.recv_until(ws, "done")
        self.assertEqual([c.args[1] for c in self.app.corrector.correct.call_args_list], [pcm1, pcm2])
        self.assertEqual(done["issues"], ["audio_gaps:1"])

    async def test_burst_upload_coalesces_overflow_and_replays_exact_pcm(self):
        self.config.update(min_segment_seconds=10, max_segment_seconds=10)
        lecture = self.app._get_or_restore_lecture("burst_upload")
        self.addCleanup(lecture.storage.close)
        self.addAsyncCleanup(self.app._v2_stop_workers, lecture)
        expected = b"".join(np.full(1600, 1000 + i, dtype="<i2").tobytes() for i in range(80))
        # Hold the worker until every packet is durable. Only 3s of PCM and
        # one pointer to the rest of the WAV should be queued in memory.
        with patch.object(self.app, "_ensure_v2_workers"):
            for offset in range(0, len(expected), 3200):
                frame = pack_asr2(offset // 2, expected[offset:offset + 3200])
                await self.app._v2_handle_binary(lecture, 0, frame)
            self.assertEqual(lecture.audio_queue.qsize(), 31)
            self.assertEqual(lecture.queued_wav_end, 8 * 16000)
        self.app._ensure_v2_workers(lecture)
        await self.app._v2_drain_pipeline(lecture, final_flush=True)
        self.assertEqual(lecture.audio_queued_bytes, 0)
        self.assertIsNone(lecture.queued_wav_end)
        self.assertEqual(lecture.recognized_samples, 8 * 16000)
        self.assertEqual(self.app.corrector.correct.call_count, 1)
        self.assertEqual(self.app.corrector.correct.call_args.args[1], expected)

    async def test_saved_disconnect_releases_session_and_can_reload_receipt(self):
        lecture = self.app._get_or_restore_lecture("released")
        await self.app._v2_handle_json(lecture, 0, {"type": "save", "final_audio_samples": 0})
        await self.app._v2_on_disconnect(lecture, 0)
        self.assertNotIn("released", self.app.lectures)
        restored = self.app._get_or_restore_lecture("released")
        self.assertEqual(restored.state, "saved")
        self.assertTrue(restored.final_complete)

    async def test_retry_after_final_write_failure_really_saves(self):
        lecture = self.app._get_or_restore_lecture("save_retry")
        save = {"type": "save", "final_audio_samples": 0}
        with patch.object(lecture.storage, "save_state", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                await self.app._v2_handle_json(lecture, 0, save)
        self.assertNotEqual(lecture.state, "saved")
        await self.app._v2_handle_json(lecture, 0, save)
        self.assertEqual(lecture.storage.load_state()["state"], "saved")
        self.assertTrue(lecture.storage.txt_path.exists())
        # A subsequent save asking about extra samples cannot claim coverage.
        with patch.object(self.app, "_send_v2") as send:
            await self.app._v2_handle_json(lecture, 0, {"type": "save", "final_audio_samples": 320})
            receipt = send.await_args.args[1]
            self.assertTrue(receipt["saved"])
            self.assertFalse(receipt["complete"])
            self.assertIn("missing_audio:0<320", receipt["issues"])


if __name__ == "__main__":
    unittest.main()
