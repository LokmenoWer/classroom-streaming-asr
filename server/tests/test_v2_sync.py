import asyncio
import json
import struct
import sys
import tempfile
import unittest
import wave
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


class ProtocolV2SyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.files = Path(temp)
        self.enterContext(patch.object(asr_server, "RECORDINGS", self.files))
        self.enterContext(patch.object(asr_server, "CONFIG_PATH", self.files / "config.json"))
        self.config = dict(
            token="v2-token",
            model="local",
            min_segment_seconds=0.5,
            max_segment_seconds=0.5,
            silence_seconds=0.1,
            long_silence_seconds=0.6,
        )
        with patch.object(asr_server, "StreamingRecognizer"), patch.object(asr_server, "create_corrector"):
            self.app = asr_server.AsrServer(self.config)
        self.app.recognizer.recognize.side_effect = lambda session, pcm, final: "" if final else "草稿"
        self.app.corrector.correct.return_value = "校正。"
        self.server = await serve(self.app.handle, "127.0.0.1", 0, ping_interval=None)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()

    def uri(self, token="v2-token"):
        return f"ws://127.0.0.1:{self.port}/ws?token={token}"

    async def recv(self, ws, timeout=3.0):
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        return json.loads(raw)

    async def recv_until(self, ws, msg_type, *, predicate=None, max_msgs=40):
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
        self.assertEqual(ready["protocol_version"], 2)
        self.assertEqual(ready["lecture_id"], lecture_id)
        return ready

    async def test_edit_draft_then_qwen_refine_and_atomic_acked_edit_ids(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        draft_seq = iter(["求这个函数的倒数", ""])
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else next(draft_seq, "")
        self.app.corrector.correct.return_value = "求这个函数在零点处的倒数。"

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_edit_refine")
            # Send 300ms first so draft appears before cut!
            await ws.send(pack_asr2(0, pcm[:9600]))
            ack1, _ = await self.recv_until(ws, "audio_ack")
            self.assertEqual(ack1["acked_audio_samples"], 4800)
            patch_msg, _ = await self.recv_until(ws, "doc_patch")
            self.assertEqual(patch_msg["segments"][0]["text"], "求这个函数的倒数")

            # Edit draft word while segment is still draft!
            await ws.send(json.dumps({
                "type": "edit",
                "lecture_id": "lec_edit_refine",
                "edit_id": "e_1",
                "base_version": patch_msg["doc_version"],
                "ops": [{
                    "start": 6,
                    "end": 8,
                    "old_text": "倒数",
                    "new_text": "导数",
                    "left_context": "求这个函数的",
                    "right_context": "",
                }],
            }))
            edit_patch, _ = await self.recv_until(ws, "doc_patch")
            self.assertEqual(edit_patch["acked_edit_ids"], ["e_1"])
            self.assertEqual(edit_patch["segments"][0]["text"], "求这个函数的导数")
            edit_ack, _ = await self.recv_until(ws, "edit_ack")
            self.assertEqual(edit_ack["status"], "applied")

            # Duplicate edit_id is idempotent.
            await ws.send(json.dumps({
                "type": "edit",
                "lecture_id": "lec_edit_refine",
                "edit_id": "e_1",
                "base_version": patch_msg["doc_version"],
                "ops": [{"start": 6, "end": 8, "old_text": "倒数", "new_text": "导数", "left_context": "", "right_context": ""}],
            }))
            dup_ack, _ = await self.recv_until(ws, "edit_ack")
            self.assertEqual(dup_ack["status"], "duplicate")

            # Finish segment cut -> Qwen returns "求这个函数在零点处的倒数。", edit survives!
            await ws.send(pack_asr2(4800, pcm[9600:]))
            await ws.send(json.dumps({"type": "save", "lecture_id": "lec_edit_refine", "final_audio_samples": 8000}))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["complete"])
            self.assertEqual(done["transcript"], "求这个函数在零点处的导数。")

    async def test_deletion_tombstone_and_later_repeat_over_ws(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        drafts = iter(["这个这个函数", "这个"])
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else next(drafts, "")
        qwen_outs = iter(["这个这个函数。", "这个。"])
        self.app.corrector.correct.side_effect = lambda s, p, context_hint=None: next(qwen_outs, "这个。")

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_tomb")
            await ws.send(pack_asr2(0, pcm[:9600]))
            p1, _ = await self.recv_until(ws, "doc_patch")
            await ws.send(json.dumps({
                "type": "edit",
                "lecture_id": "lec_tomb",
                "edit_id": "del_1",
                "base_version": p1["doc_version"],
                "ops": [{"start": 0, "end": 2, "old_text": "这个", "new_text": "", "left_context": "", "right_context": "这个函数"}],
            }))
            await self.recv_until(ws, "edit_ack")
            await ws.send(pack_asr2(4800, pcm[9600:]))
            # Second segment speaks "这个".
            await ws.send(pack_asr2(8000, pcm))
            await ws.send(json.dumps({"type": "save", "lecture_id": "lec_tomb", "final_audio_samples": 16000}))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["complete"])
            self.assertEqual(done["transcript"], "这个函数。这个。")

    async def test_disconnect_recovery_duplicate_replay_and_single_wav(self):
        c1 = np.full(8000, 1200, dtype="<i2").tobytes()
        c2 = np.full(8000, 1400, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "第一段"
        qwen_outs = iter(["第一段。", "第二段。"])
        self.app.corrector.correct.side_effect = lambda s, p, context_hint=None: next(qwen_outs, "第二段。")

        # Connection 1: send first chunk and drop WITHOUT save (unexpected disconnect).
        async with connect(self.uri()) as ws1:
            await self.start_v2(ws1, "lec_disc")
            await ws1.send(pack_asr2(0, c1))
            ack, _ = await self.recv_until(ws1, "audio_ack")
            self.assertEqual(ack["acked_audio_samples"], 8000)

        # Verify state is resumable on disk (NOT saved).
        lecture = self.app.lectures["lec_disc"]
        self.assertNotEqual(lecture.state, "saved")

        # Connection 2: reconnect to SAME lecture_id, replay duplicate c1 + overlap + c2, then save.
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "第二段"
        async with connect(self.uri()) as ws2:
            ready = await self.start_v2(ws2, "lec_disc")
            self.assertEqual(ready["acked_audio_samples"], 8000)
            # Full duplicate frame
            await ws2.send(pack_asr2(0, c1))
            ack_dup, _ = await self.recv_until(ws2, "audio_ack")
            self.assertEqual(ack_dup["acked_audio_samples"], 8000)
            # Partial overlap frame (4000..16000)
            await ws2.send(pack_asr2(4000, c1[8000:] + c2))
            ack_trim, _ = await self.recv_until(ws2, "audio_ack")
            self.assertEqual(ack_trim["acked_audio_samples"], 16000)
            await ws2.send(json.dumps({"type": "save", "lecture_id": "lec_disc", "final_audio_samples": 16000}))
            done, _ = await self.recv_until(ws2, "done")
            self.assertTrue(done["complete"])

        with wave.open(str(self.files / "lec_disc.wav"), "rb") as wf:
            self.assertEqual(wf.getnframes(), 16000)
            self.assertEqual(wf.readframes(16000), c1 + c2)

    async def test_wav_catch_up_after_restart_when_recognized_lt_acked(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        # Pre-seed durable WAV + state.json simulating crash after write before recognition.
        st = LectureStorage(self.files, "lec_catchup")
        st.append_pcm(0, pcm)
        doc = LectureDocument("lec_catchup")
        st.save_state({
            "protocol_version": 2,
            "lecture_id": "lec_catchup",
            "state": "paused",
            "acked_audio_samples": 8000,
            "recognized_samples": 0,
            "document": doc.to_dict(),
        }, transcript="")
        st.close()

        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "恢复内容"
        self.app.corrector.correct.return_value = "恢复内容。"

        async with connect(self.uri()) as ws:
            ready = await self.start_v2(ws, "lec_catchup", sync_only=True)
            self.assertEqual(ready["acked_audio_samples"], 8000)
            self.assertEqual(ready["recognized_samples"], 8000)
            self.assertEqual(ready["snapshot"]["transcript"], "恢复内容。")

    async def test_wav_catch_up_reuses_persisted_open_draft_segment(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        st = LectureStorage(self.files, "lec_catchup_draft")
        st.append_pcm(0, pcm)
        doc = LectureDocument("lec_catchup_draft")
        doc.update_draft("seg_0001", 0, 4800, "旧草稿")
        st.save_state({
            "protocol_version": 2,
            "lecture_id": "lec_catchup_draft",
            "state": "paused",
            "acked_audio_samples": 8000,
            "recognized_samples": 0,
            "document": doc.to_dict(),
        }, transcript="旧草稿")
        st.close()

        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "恢复内容"
        self.app.corrector.correct.return_value = "恢复内容。"

        async with connect(self.uri()) as ws:
            ready = await self.start_v2(ws, "lec_catchup_draft", sync_only=True)
            segs = ready["snapshot"]["segments"]
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0]["id"], "seg_0001")
            self.assertEqual(ready["snapshot"]["transcript"], "恢复内容。")

    async def test_connection_superseding_protects_active_lecture(self):
        c1 = np.full(8000, 1200, dtype="<i2").tobytes()
        c2 = np.full(8000, 1600, dtype="<i2").tobytes()
        ws1 = await connect(self.uri())
        ws2 = await connect(self.uri())
        try:
            await self.start_v2(ws1, "lec_super")
            await ws1.send(pack_asr2(0, c1))
            await self.recv_until(ws1, "audio_ack")

            # New WS supersedes ws1.
            ready2 = await self.start_v2(ws2, "lec_super")
            self.assertEqual(ready2["acked_audio_samples"], 8000)

            # Closing old WS MUST NOT detach ws2 or close WAV.
            await ws1.close()
            await asyncio.sleep(0.05)

            lecture = self.app.lectures["lec_super"]
            self.assertIsNotNone(lecture.websocket)
            self.assertEqual(lecture.connection_gen, 2)

            # Late binary frame from ws1 (if sent before close) wouldn't mutate state;
            # ws2 continues seamlessly.
            await ws2.send(pack_asr2(8000, c2))
            ack2, _ = await self.recv_until(ws2, "audio_ack")
            self.assertEqual(ack2["acked_audio_samples"], 16000)

            await ws2.send(json.dumps({"type": "save", "lecture_id": "lec_super", "final_audio_samples": 16000}))
            done, _ = await self.recv_until(ws2, "done")
            self.assertTrue(done["complete"])
        finally:
            await ws1.close()
            await ws2.close()

    async def test_integrated_offline_edit_pause_resume_finish_and_duplicate_replay(self):
        c1 = np.full(8000, 1500, dtype="<i2").tobytes()
        c2 = np.full(8000, 1500, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "如果这个函数"
        qwen_outs = iter(["如果这个函数", "接下来我们看第二题。"])
        self.app.corrector.correct.side_effect = lambda s, p, context_hint=None: next(qwen_outs, "接下来我们看第二题。")

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_int")
            await ws.send(pack_asr2(0, c1))
            p1, _ = await self.recv_until(ws, "doc_patch")
            # Edit before pause + replay pause & resume.
            await ws.send(json.dumps({
                "type": "edit",
                "lecture_id": "lec_int",
                "edit_id": "e_int_1",
                "base_version": p1["doc_version"],
                "ops": [{"start": 0, "end": 2, "old_text": "如果", "new_text": "假如", "left_context": "", "right_context": "这个函数"}],
            }))
            await self.recv_until(ws, "edit_ack")

            await ws.send(json.dumps({
                "type": "pause",
                "lecture_id": "lec_int",
                "event_id": "ev_p1",
                "sample_offset": 8000,
                "reason": "manual",
                "replay": True,
            }))
            ev_ack, _ = await self.recv_until(ws, "event_ack", predicate=lambda m: m["event_id"] == "ev_p1")
            self.assertEqual(ev_ack["status"], "applied")
            await self.recv_until(ws, "paused")

            # Duplicate pause event replay -> duplicate ack, no double break.
            await ws.send(json.dumps({
                "type": "pause",
                "lecture_id": "lec_int",
                "event_id": "ev_p1",
                "sample_offset": 8000,
                "reason": "manual",
                "replay": True,
            }))
            ev_dup, _ = await self.recv_until(ws, "event_ack", predicate=lambda m: m["event_id"] == "ev_p1")
            self.assertEqual(ev_dup["status"], "duplicate")

            await ws.send(json.dumps({
                "type": "resume",
                "lecture_id": "lec_int",
                "event_id": "ev_r1",
                "sample_offset": 8000,
                "replay": True,
            }))
            await self.recv_until(ws, "ready")

            # Topic shift after pause inserts paragraph break instead of merging.
            self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "接下来我们看第二题"
            await ws.send(pack_asr2(8000, c2))
            await ws.send(json.dumps({"type": "save", "lecture_id": "lec_int", "final_audio_samples": 16000}))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["complete"])
            self.assertIn("假如这个函数", done["transcript"])
            self.assertIn("\n", done["transcript"])
            self.assertIn("接下来我们看第2题", done["transcript"])

    async def test_incomplete_save_reports_gaps_and_failed_segments(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "重要草稿"
        self.app.corrector.correct.side_effect = RuntimeError("qwen boom")

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_inc")
            await ws.send(pack_asr2(0, pcm))
            await self.recv_until(ws, "audio_ack")
            await ws.send(json.dumps({
                "type": "audio_gap",
                "lecture_id": "lec_inc",
                "event_id": "gap_1",
                "sample_offset": 8000,
                "duration_ms": 500,
                "reason": "mic_error",
            }))
            gap_ack, _ = await self.recv_until(ws, "event_ack", predicate=lambda m: m["event_id"] == "gap_1")
            self.assertEqual(gap_ack["status"], "applied")

            # Force save claiming final_audio_samples > acked, plus gap + failed Qwen segment!
            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_inc",
                "final_audio_samples": 16000,
                "force": True,
            }))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["saved"])
            self.assertFalse(done["complete"])
            self.assertEqual(len(done["gaps"]), 1)
            self.assertGreaterEqual(len(done["failed_segments"]), 1)
            self.assertTrue(any("missing_audio" in i for i in done["issues"]))
            self.assertIn("重要草稿", done["transcript"])

    async def test_invalid_lecture_id_rejected(self):
        async with connect(self.uri()) as ws:
            await ws.send(json.dumps({
                "type": "start",
                "protocol_version": 2,
                "lecture_id": "../escape",
                "sample_rate": 16000,
                "channels": 1,
                "encoding": "pcm16",
            }))
            err, _ = await self.recv_until(ws, "error")
            self.assertEqual(err["code"], "invalid_lecture_id")

    async def test_save_missing_audio_keeps_lecture_open_until_complete_retry(self):
        c1 = np.full(8000, 1500, dtype="<i2").tobytes()
        c2 = np.full(8000, 1500, dtype="<i2").tobytes()
        drafts = iter(["前半句", "后半句"])
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else next(drafts, "")
        qwen_outs = iter(["前半句。", "后半句。"])
        self.app.corrector.correct.side_effect = lambda s, p, context_hint=None: next(qwen_outs, "后半句。")

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_missing_retry")
            await ws.send(pack_asr2(0, c1))
            await self.recv_until(ws, "audio_ack")

            # Request non-forced save before c2 has been uploaded.
            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_missing_retry",
                "final_audio_samples": 16000,
            }))
            done_deferred, _ = await self.recv_until(ws, "done")
            self.assertFalse(done_deferred["saved"])
            self.assertFalse(done_deferred["complete"])
            self.assertTrue(any("missing_audio" in i for i in done_deferred["issues"]))
            # Lecture MUST remain open (not saved, WAV still writable).
            self.assertNotEqual(self.app.lectures["lec_missing_retry"].state, "saved")

            # Now upload missing audio and retry save.
            await ws.send(pack_asr2(8000, c2))
            ack2, _ = await self.recv_until(ws, "audio_ack", predicate=lambda m: m["acked_audio_samples"] == 16000)
            self.assertEqual(ack2["acked_audio_samples"], 16000)

            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_missing_retry",
                "final_audio_samples": 16000,
            }))
            done_ok, _ = await self.recv_until(ws, "done")
            self.assertTrue(done_ok["saved"])
            self.assertTrue(done_ok["complete"])
            self.assertEqual(done_ok["issues"], [])
            self.assertEqual(self.app.lectures["lec_missing_retry"].state, "saved")

            # Repeat save on already-saved lecture returns saved=True, complete=True.
            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_missing_retry",
                "final_audio_samples": 16000,
            }))
            done_repeat, _ = await self.recv_until(ws, "done")
            self.assertTrue(done_repeat["saved"])
            self.assertTrue(done_repeat["complete"])

    async def test_save_with_failed_segment_returns_saved_true_complete_false(self):
        pcm = np.full(8000, 1500, dtype="<i2").tobytes()
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else "保留草稿"
        self.app.corrector.correct.side_effect = RuntimeError("qwen failed")

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_save_fail")
            await ws.send(pack_asr2(0, pcm))
            await self.recv_until(ws, "audio_ack")
            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_save_fail",
                "final_audio_samples": 8000,
            }))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["saved"])
            self.assertFalse(done["complete"])
            self.assertGreaterEqual(len(done["failed_segments"]), 1)
            self.assertTrue(any("failed_segments" in i for i in done["issues"]))
            self.assertIn("保留草稿", done["transcript"])
            self.assertEqual(self.app.lectures["lec_save_fail"].state, "saved")

            # Repeat save keeps saved=True, complete=False.
            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_save_fail",
                "final_audio_samples": 8000,
            }))
            done2, _ = await self.recv_until(ws, "done")
            self.assertTrue(done2["saved"])
            self.assertFalse(done2["complete"])

    async def test_draft_updates_do_not_persist_while_cut_edit_pause_save_do(self):
        # 300ms chunks (4800 samples = 9600 bytes) with min_segment=1.5s so multiple drafts occur before cut.
        self.config["min_segment_seconds"] = 1.5
        self.config["max_segment_seconds"] = 1.5
        draft_seq = iter(["一", "一二", "一二三", "一二三四"])
        self.app.recognizer.recognize.side_effect = lambda s, p, final: "" if final else next(draft_seq, "")
        self.app.corrector.correct.return_value = "一二三四。"
        chunk = np.full(4800, 1500, dtype="<i2").tobytes()

        with patch.object(LectureStorage, "save_state", autospec=True, wraps=LectureStorage.save_state) as save_spy:
            async with connect(self.uri()) as ws:
                await self.start_v2(ws, "lec_no_draft_fsync")
                baseline_calls = save_spy.call_count

                # Send 4 draft chunks (1.2s total, no cut yet!).
                for i in range(4):
                    await ws.send(pack_asr2(i * 4800, chunk))
                    await self.recv_until(ws, "doc_patch")
                self.assertEqual(save_spy.call_count, baseline_calls)

                # User edit triggers persistence.
                snap_ver = self.app.lectures["lec_no_draft_fsync"].doc.doc_version
                await ws.send(json.dumps({
                    "type": "edit",
                    "lecture_id": "lec_no_draft_fsync",
                    "edit_id": "e_p",
                    "base_version": snap_ver,
                    "ops": [{"start": 0, "end": 1, "old_text": "一", "new_text": "壹", "left_context": "", "right_context": "二"}],
                }))
                await self.recv_until(ws, "edit_ack")
                after_edit_calls = save_spy.call_count
                self.assertGreater(after_edit_calls, baseline_calls)

                # 5th chunk triggers segment cut (1.5s) -> persists!
                await ws.send(pack_asr2(4 * 4800, chunk))
                await asyncio.sleep(0.15)
                after_cut_calls = save_spy.call_count
                self.assertGreater(after_cut_calls, after_edit_calls)

                # Pause triggers persistence.
                await ws.send(json.dumps({
                    "type": "pause",
                    "lecture_id": "lec_no_draft_fsync",
                    "event_id": "p_1",
                    "sample_offset": 5 * 4800,
                }))
                await self.recv_until(ws, "paused")
                after_pause_calls = save_spy.call_count
                self.assertGreater(after_pause_calls, after_cut_calls)

                # Save triggers final synchronous persistence.
                await ws.send(json.dumps({
                    "type": "save",
                    "lecture_id": "lec_no_draft_fsync",
                    "final_audio_samples": 5 * 4800,
                }))
                done, _ = await self.recv_until(ws, "done")
                self.assertTrue(done["saved"])
                self.assertTrue(done["complete"])
                self.assertGreater(save_spy.call_count, after_pause_calls)

    async def test_unbounded_correction_queue_never_blocks_live_drafts(self):
        gate = asyncio.Event()
        first_entered = asyncio.Event()

        def slow_correct(lecture, pcm, context_hint=None):
            if not first_entered.is_set():
                first_entered.set()
            # Block until test releases gate.
            import time
            deadline = time.monotonic() + 5.0
            while not gate.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            return "慢速校正。"

        self.app.corrector.correct.side_effect = slow_correct
        seg_idx = {"n": 0}

        def rec_fn(lecture, pcm, final):
            if final:
                return ""
            seg_idx["n"] += 1
            return f"段{seg_idx['n']}"

        self.app.recognizer.recognize.side_effect = rec_fn
        seg_pcm = np.full(8000, 1500, dtype="<i2").tobytes()  # 0.5s = 1 cut

        async with connect(self.uri()) as ws:
            await self.start_v2(ws, "lec_unbounded")
            # Send 7 full segments (far beyond old maxsize=4) while Qwen is stalled on segment 1.
            for i in range(7):
                await ws.send(pack_asr2(i * 8000, seg_pcm))
                # Live draft for every single segment (including 6 and 7) MUST arrive promptly!
                await self.recv_until(ws, "doc_patch", predicate=lambda m: any(s["state"] == "draft" for s in m["segments"]))
            self.assertTrue(first_entered.is_set())
            lecture = self.app.lectures["lec_unbounded"]
            self.assertEqual(lecture.correction_queue.maxsize, 0)
            self.assertGreaterEqual(lecture.correction_queue.qsize(), 5)
            # Verify queued items carry lightweight metadata (no raw PCM bytes).
            for item in list(lecture.correction_queue._queue):
                if item[0] == "cut":
                    self.assertIsInstance(item[2], int)
                    self.assertIsInstance(item[3], int)
                    self.assertFalse(any(isinstance(x, (bytes, bytearray)) for x in item))

            gate.set()
            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_unbounded",
                "final_audio_samples": 7 * 8000,
            }))
            done, _ = await self.recv_until(ws, "done")
            self.assertTrue(done["saved"])
            self.assertTrue(done["complete"])

    async def test_strict_contiguous_doc_patch_order_under_concurrent_draft_and_correction(self):
        # Force Qwen corrections to finish concurrently with incoming live draft updates and edits.
        self.config["min_segment_seconds"] = 0.5
        self.config["max_segment_seconds"] = 0.5
        counter = {"k": 0}

        def rec_fn(lecture, pcm, final):
            if final:
                return ""
            counter["k"] += 1
            return f"草稿内容{counter['k']}"

        def qwen_fn(lecture, pcm, context_hint=None):
            import time
            time.sleep(0.02)
            return "校正结果。"

        self.app.recognizer.recognize.side_effect = rec_fn
        self.app.corrector.correct.side_effect = qwen_fn
        chunk = np.full(4800, 1500, dtype="<i2").tobytes()  # 300ms

        received_patches = []
        async with connect(self.uri()) as ws:
            ready = await self.start_v2(ws, "lec_order")
            last_ver = ready["doc_version"]
            total = 0
            for i in range(10):
                await ws.send(pack_asr2(total, chunk))
                total += 4800
                # Briefly let draft and correction race concurrently.
                await asyncio.sleep(0.005)
                if i == 3:
                    await ws.send(json.dumps({
                        "type": "edit",
                        "lecture_id": "lec_order",
                        "edit_id": "e_race",
                        "base_version": 0,
                        "ops": [{"start": 0, "end": 0, "old_text": "", "new_text": "前", "left_context": "", "right_context": ""}],
                    }))

            await ws.send(json.dumps({
                "type": "save",
                "lecture_id": "lec_order",
                "final_audio_samples": total,
            }))
            while True:
                msg = await self.recv(ws)
                if msg["type"] == "doc_patch":
                    received_patches.append(msg)
                elif msg["type"] == "done":
                    self.assertTrue(msg["saved"])
                    self.assertTrue(msg["complete"])
                    break

        self.assertGreater(len(received_patches), 5)
        for p in received_patches:
            self.assertEqual(p["base_version"], last_ver, f"Out-of-order/gap patch: expected base {last_ver}, got {p}")
            self.assertGreater(p["doc_version"], p["base_version"])
            last_ver = p["doc_version"]


if __name__ == "__main__":
    unittest.main()
