import asyncio
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr_server


class ProtocolIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.files = Path(temp)
        self.enterContext(patch.object(asr_server, "RECORDINGS", self.files))
        self.enterContext(patch.object(asr_server, "CONFIG_PATH", self.files / "config.json"))
        config = dict(token="integration-token", model="local", min_segment_seconds=0.5,
                      max_segment_seconds=0.5, silence_seconds=0.1)
        with patch.object(asr_server, "StreamingRecognizer"), patch.object(asr_server, "create_corrector"):
            self.app = asr_server.AsrServer(config)
        self.app.recognizer.recognize.side_effect = lambda session, pcm, final: "" if final else "草稿"
        self.app.corrector.correct.return_value = "校正"
        self.server = await serve(self.app.handle, "127.0.0.1", 0, ping_interval=None)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()

    def uri(self, token="integration-token"):
        return f"ws://127.0.0.1:{self.port}/ws?token={token}"

    async def start(self, ws, **options):
        await ws.send(json.dumps(dict(type="start", sample_rate=16000, channels=1,
                                      encoding="pcm16", **options)))
        self.assertEqual(await self.receive(ws), {"type": "ready"})

    async def receive(self, websocket):
        message = await asyncio.wait_for(websocket.recv(), timeout=2)
        return json.loads(message)

    async def receive_until(self, websocket, message_type, stage=None):
        for _ in range(20):
            data = await self.receive(websocket)
            if data.get("type") == message_type and (stage is None or data.get("stage") == stage):
                return data
        self.fail(f"未收到消息 type={message_type}, stage={stage}")

    async def test_full_capture_pause_resume_and_save_protocol(self):
        pcm = np.full(8000, 100, dtype="<i2").tobytes()
        async with connect(self.uri()) as websocket:
            await self.start(websocket)
            await websocket.send(pcm)
            draft = await self.receive_until(websocket, "text", "draft")
            self.assertEqual(draft["text"], "草稿")
            corrected = await self.receive_until(websocket, "text", "corrected")
            self.assertEqual(corrected["text"], "校正")
            self.assertEqual(corrected["transcript"], "校正")

            await websocket.send(json.dumps({"type": "pause"}))
            paused = await self.receive_until(websocket, "paused")
            self.assertEqual(paused["transcript"], "校正")
            recording = paused["recording"]

            self.app.corrector.correct.return_value = "第六章"
            await websocket.send(json.dumps({"type": "resume", "text": "人工保留第五章，"}))
            self.assertEqual(await self.receive(websocket), {"type": "ready"})
            await websocket.send(pcm)
            corrected = await self.receive_until(websocket, "text", "corrected")
            self.assertEqual(corrected["text"], "第6章")
            self.assertEqual(corrected["transcript"], "人工保留第五章，第6章")

            await websocket.send(json.dumps({"type": "pause"}))
            await self.receive_until(websocket, "paused")
            await websocket.send(json.dumps({"type": "save", "text": "最终文字"}))
            done = await self.receive_until(websocket, "done")
            self.assertEqual(done["transcript"], "最终文字")
            self.assertEqual(done["recording"], recording)

        self.assertEqual((self.files / f"{recording}.txt").read_text(encoding="utf-8"), "最终文字")
        with wave.open(str(self.files / f"{recording}.wav"), "rb") as recording_wav:
            self.assertEqual(recording_wav.getnchannels(), 1)
            self.assertEqual(recording_wav.getsampwidth(), 2)
            self.assertEqual(recording_wav.getframerate(), 16000)
            self.assertEqual(recording_wav.readframes(16000), pcm + pcm)
            self.assertEqual(recording_wav.getnframes(), 16000)

    async def test_compact_updates_keep_full_pause_and_save(self):
        async with connect(self.uri()) as ws:
            await self.start(ws, compact_text=True)
            await ws.send(bytes(16000))
            draft = await self.receive_until(ws, "text", "draft")
            self.assertNotIn("transcript", draft)
            self.assertNotIn("processed_samples", draft)
            self.assertEqual(draft["draft_text"], "草稿")
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertNotIn("transcript", corrected)
            self.assertEqual(corrected["text"], "校正")
            await ws.send('{"type":"pause"}')
            self.assertEqual((await self.receive_until(ws, "paused"))["transcript"], "校正")
            await ws.send('{"type":"save"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "校正")

    async def test_progress_counts_real_audio_through_cuts_pause_and_resume(self):
        async with connect(self.uri()) as ws:
            await self.start(ws, compact_text=True, report_progress=True)
            # One packet crosses a 500 ms cut. The first 300 ms result must
            # not claim the remainder or any zero padding used by the model.
            await ws.send(bytes(32000))
            positions = []
            await ws.send('{"type":"pause"}')
            while True:
                packet = await self.receive(ws)
                if packet["type"] == "paused":
                    break
                if packet.get("stage") == "draft":
                    positions.append(packet["processed_samples"])
            self.assertEqual(positions, [4800, 12800])
            await ws.send('{"type":"resume"}')
            await self.receive_until(ws, "ready")
            await ws.send(bytes(9600))
            self.assertEqual((await self.receive_until(ws, "text", "draft"))["processed_samples"], 20800)
            await ws.send('{"type":"stop"}')
            await self.receive_until(ws, "done")

    async def test_silent_progress_never_replaces_text(self):
        self.app.config.update(min_segment_seconds=10, max_segment_seconds=20)
        self.app.recognizer.recognize.return_value = ""
        self.app.recognizer.recognize.side_effect = None
        async with connect(self.uri()) as ws:
            await self.start(ws, report_progress=True)
            await ws.send(bytes(38400))
            self.assertEqual(await self.receive(ws), {"type": "progress", "processed_samples": 19200})
            await ws.send('{"type":"stop"}')
            await self.receive_until(ws, "done")

    async def test_save_without_edit_waits_for_partial_window(self):
        async with connect(self.uri()) as ws:
            await self.start(ws, compact_text=True)
            await ws.send(bytes(8000))
            await ws.send('{"type":"save"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "校正")
        self.assertEqual(self.app.corrector.correct.call_args.args[1], bytes(8000))

    async def test_backpressure_preserves_fifo(self):
        session = asr_server.Session()
        for i in range(4):
            await self.app.queue_correction(session, bytes([i, 0]))
        blocked = asyncio.create_task(self.app.queue_correction(session, bytes([4, 0])))
        await asyncio.sleep(0)
        self.assertFalse(blocked.done())
        for i in range(5):
            pcm, _ = await asyncio.wait_for(session.correction_queue.get(), 1)
            self.assertEqual(pcm, bytes([i, 0]))
            session.correction_queue.task_done()
        await blocked

    def test_small_packets_flush_without_loss_or_duplication(self):
        audio = asr_server.AudioBuffer()
        pcm = np.arange(17023, dtype="<i2").tobytes()
        blocks = [block for i in range(0, len(pcm), 2730)
                  for block, _ in audio.feed(pcm[i:i+2730])]
        self.assertEqual([len(b) for b in blocks], [9600] * 3)
        (tail, segment), = audio.feed(b"", final=True)
        self.assertEqual(b"".join(blocks) + tail, pcm + bytes(16000))
        self.assertEqual(segment, pcm)
        self.assertFalse(list(audio.feed(b"", final=True)))

    async def test_first_draft_and_exact_cut_stop(self):
        def recognize(session, pcm, is_final=False):
            return "重复尾字" if is_final else "草稿"

        self.app.recognizer.recognize = recognize
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(9600))
            draft = await self.receive_until(ws, "text", "draft")
            self.assertEqual(draft["text"], "草稿")
            await ws.send(bytes(6400))
            await ws.send('{"type":"stop"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "校正")

    def test_cuts_are_independent_of_packet_size(self):
        speech = np.full(16000, 3000, dtype="<i2").tobytes()
        quiet = np.full(16000, 100, dtype="<i2").tobytes()
        audio = speech * 9 + quiet + speech * 20 + speech[:500]
        for size in (274, 2730, len(audio)):
            buffer = asr_server.AudioBuffer()
            blocks = [pair for i in range(0, len(audio), size)
                      for pair in buffer.feed(audio[i:i+size])]
            blocks.extend(buffer.feed(b"", final=True))
            self.assertEqual([seg for _, seg in blocks if seg],
                             [speech * 9 + quiet, speech * 20, speech[:500]])
            self.assertEqual(b"".join(b[:-16000] if seg else b for b, seg in blocks), audio)

    def test_short_pause_does_not_cut(self):
        speech = np.full(32000, 3000, dtype="<i2").tobytes()
        audio = speech * 5 + bytes(8000) + speech + bytes(32000)
        segment = next(seg for _, seg in asr_server.AudioBuffer().feed(audio) if seg)
        self.assertTrue(len(audio) - 32000 < len(segment) < len(audio))

    def test_short_gap_accepted_near_deadline(self):
        speech = np.full(16000 * 18, 3000, dtype="<i2").tobytes()
        segment = next(seg for _, seg in asr_server.AudioBuffer().feed(speech + bytes(8000)) if seg)
        self.assertGreater(len(segment), len(speech))

    async def test_punctuation_only_falls_back_to_complete_draft(self):
        self.app.corrector.correct = lambda session, pcm: "。。"
        self.app.recognizer.recognize = lambda session, pcm, final: "尾" if final else "开头"
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(32000))
            await ws.send('{"type":"stop"}')
            done = await self.receive_until(ws, "done")
            self.assertEqual(done["transcript"], "开头尾开头尾")

    async def test_invalid_token_closes_with_4401(self):
        async with connect(self.uri("wrong-token")) as websocket:
            with self.assertRaises(ConnectionClosedError) as caught:
                await websocket.recv()
            self.assertEqual(caught.exception.rcvd.code, 4401)

    async def test_correction_worker_survives_format_transcript_exception(self):
        calls = []

        def flaky_format(text):
            calls.append(text)
            if len(calls) == 1:
                raise RuntimeError("boom")
            return text

        self.app.corrector.correct.side_effect = ["第一段", "第二段"]
        with patch.object(asr_server, "format_transcript", side_effect=flaky_format):
            async with connect(self.uri()) as ws:
                await self.start(ws)
                await ws.send(bytes(16000))
                await ws.send(bytes(16000))
                corrected = await self.receive_until(ws, "text", "corrected")
                self.assertEqual(corrected["text"], "第二段")
                self.assertEqual(corrected["pending_text"], "")
                await ws.send('{"type":"stop"}')
                done = await self.receive_until(ws, "done")
                self.assertEqual(done["transcript"], "第二段")

    async def test_correct_with_status_fallback_preserves_short_draft_and_empty_commits_empty(self):
        # Use a real MLXQwenCorrector instance (with a mocked model) to exercise
        # the thread-safe correct_with_status_async path without any shared last_echo.
        from types import SimpleNamespace
        from unittest.mock import Mock

        module = Mock()
        model = Mock()
        module.Qwen3ASR.from_pretrained.return_value = model
        with patch.dict(sys.modules, qwen3_asr_mlx=module):
            corrector = asr_server.MLXQwenCorrector("model", "中文课堂，准确转写老师原话")
        self.addCleanup(corrector.executor.shutdown)
        self.assertFalse(hasattr(corrector, "last_echo"))
        self.app.corrector = corrector

        # 1. Prompt echo with <=3 char draft falls back to draft.
        model.transcribe.return_value = SimpleNamespace(text="中文课堂。准确转写老师原话。")
        self.app.recognizer.recognize = lambda session, pcm, final: "" if final else "嗯"
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(16000))
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertEqual(corrected["text"], "嗯")
            await ws.send('{"type":"stop"}')
            await self.receive_until(ws, "done")

        # 2. Empty Qwen output with <=3 char valid draft preserves draft.
        model.transcribe.return_value = SimpleNamespace(text="")
        self.app.recognizer.recognize = lambda session, pcm, final: "啊" if final else "嗯"
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(16000))
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertEqual(corrected["text"], "嗯啊")
            self.assertEqual(corrected["pending_text"], "")
            await ws.send('{"type":"stop"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "嗯啊")

        # 3. Punctuation-only Qwen output with <=3 char draft preserves draft.
        model.transcribe.return_value = SimpleNamespace(text="。。")
        self.app.recognizer.recognize = lambda session, pcm, final: "" if final else "好"
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(16000))
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertEqual(corrected["text"], "好")
            await ws.send('{"type":"stop"}')
            await self.receive_until(ws, "done")

        # 4. Empty draft + empty Qwen output still commits "".
        model.transcribe.return_value = SimpleNamespace(text="")
        self.app.recognizer.recognize = lambda session, pcm, final: ""
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(16000))
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertEqual(corrected["text"], "")
            self.assertEqual(corrected["pending_text"], "")
            await ws.send('{"type":"stop"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "")

        # 5. Corrector exception with <=3 char draft falls back to draft.
        model.transcribe.side_effect = RuntimeError("qwen failed")
        self.app.recognizer.recognize = lambda session, pcm, final: "" if final else "啊"
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(16000))
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertEqual(corrected["text"], "啊")
            await ws.send('{"type":"stop"}')
            await self.receive_until(ws, "done")

    async def test_save_while_unpaused_preserves_tail_corrected_during_drain(self):
        gate = asyncio.Event()
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        responses = iter(["前段", "尾段"])

        def slow_correct(session, pcm):
            value = next(responses)
            if value == "尾段":
                loop.call_soon_threadsafe(entered.set)
                asyncio.run_coroutine_threadsafe(gate.wait(), loop).result(timeout=2)
            return value

        self.app.corrector.correct.side_effect = slow_correct
        async with connect(self.uri()) as ws:
            await self.start(ws)
            await ws.send(bytes(16000))
            first = await self.receive_until(ws, "text", "corrected")
            self.assertEqual(first["transcript"], "前段")
            await ws.send(bytes(8000))
            await ws.send(json.dumps({"type": "save", "text": "人工修改前段"}))
            await asyncio.wait_for(entered.wait(), timeout=2)
            gate.set()
            done = await self.receive_until(ws, "done")
            self.assertEqual(done["transcript"], "人工修改前段尾段")

    async def test_audio_queue_sheds_stale_non_final_drafts_without_loss(self):
        import threading

        block_first = threading.Event()
        first_started = threading.Event()
        active_session = []
        recognize_calls = []
        corrected_segments = []

        def slow_recognize(session, pcm, is_final=False):
            recognize_calls.append((is_final, len(pcm)))
            if len(recognize_calls) == 1:
                active_session.append(session)
                first_started.set()
                block_first.wait(timeout=2)
            return "终" if is_final else "草稿"

        def collect_correct(session, pcm):
            corrected_segments.append(pcm)
            return "正"

        self.app.recognizer.recognize = slow_recognize
        self.app.corrector.correct = collect_correct
        # 6 seconds of audio in 0.5s chunks (each chunk = 16000 bytes).
        chunks = [bytes([i % 251]) * 16000 for i in range(12)]
        async with connect(self.uri()) as ws:
            await self.start(ws, compact_text=True, report_progress=True)
            await ws.send(chunks[0])
            await asyncio.to_thread(first_started.wait, 2)
            # Queue 11 more chunks (5.5s > 3s backlog) while first recognize is blocked.
            for chunk in chunks[1:]:
                await ws.send(chunk)
            deadline = asyncio.get_running_loop().time() + 2
            while active_session[0].audio_queued_bytes < 11 * 16000:
                self.assertLess(asyncio.get_running_loop().time(), deadline)
                await asyncio.sleep(0.005)
            block_first.set()
            await ws.send('{"type":"pause"}')
            paused = None
            for _ in range(60):
                data = await self.receive(ws)
                if data.get("type") == "paused":
                    paused = data
                    break
            self.assertIsNotNone(paused)
            recording = paused["recording"]
            self.assertEqual(len(corrected_segments), 12)
            self.assertEqual(b"".join(corrected_segments), b"".join(chunks))
            # Verify non-final drafts were shed under >3s backlog while every final ran.
            self.assertEqual(sum(1 for is_final, _ in recognize_calls if is_final), 12)
            self.assertLess(sum(1 for is_final, _ in recognize_calls if not is_final), 12)

            await ws.send(json.dumps({"type": "resume", "text": "续"}))
            self.assertEqual(await self.receive(ws), {"type": "ready"})
            await ws.send(chunks[0])
            await ws.send('{"type":"stop"}')
            done = await self.receive_until(ws, "done")
            self.assertEqual(done["transcript"], "续正")

        with wave.open(str(self.files / f"{recording}.wav"), "rb") as recording_wav:
            self.assertEqual(recording_wav.readframes(16000 * 13), b"".join(chunks) + chunks[0])

    async def test_health_endpoint_returns_json_without_error_log(self):
        import logging

        self.app.recognizer.device = "cpu"
        self.app.corrector.device = "mlx"
        self.app.corrector.backend = "mlx"
        ws_logger = logging.getLogger("websockets.server")
        asr_server._install_health_filter(ws_logger)
        async with serve(
            self.app.handle,
            "127.0.0.1",
            0,
            process_request=self.app.health_request,
            compression=None,
            max_queue=64,
            logger=ws_logger,
        ) as health_server:
            port = health_server.sockets[0].getsockname()[1]
            with self.assertNoLogs("websockets.server", level="ERROR"):
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                await writer.drain()
                raw = await asyncio.wait_for(reader.read(), timeout=2)
                writer.close()
                await writer.wait_closed()
        header_bytes, body_bytes = raw.split(b"\r\n\r\n", 1)
        headers = header_bytes.decode("latin1").split("\r\n")
        self.assertEqual(headers[0], "HTTP/1.1 200 OK")
        content_types = [h for h in headers if h.lower().startswith("content-type:")]
        self.assertEqual(content_types, ["Content-Type: application/json; charset=utf-8"])
        payload = json.loads(body_bytes.decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["corrector_backend"], "mlx")


if __name__ == "__main__":
    unittest.main()
