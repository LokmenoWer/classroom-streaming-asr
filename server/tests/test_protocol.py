import asyncio
import json
import shutil
import sys
import unittest
from unittest.mock import AsyncMock
import wave
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR))

import asr_server

TEST_FILES = SERVER_DIR.parent / "tools" / "protocol-test-recordings"


class FakeRecognizer:
    device = "cpu"

    def recognize(self, session, pcm, is_final=False):
        return "" if is_final else "草稿"


class FakeCorrector:
    backend = "mlx"
    device = "mlx"

    def correct(self, session, pcm):
        return "校正"


class ProtocolIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        shutil.rmtree(TEST_FILES, ignore_errors=True)
        TEST_FILES.mkdir(parents=True)
        self.old_recordings = asr_server.RECORDINGS
        asr_server.RECORDINGS = TEST_FILES
        self.app = object.__new__(asr_server.AsrServer)
        self.app.config = {
            "token": "integration-token",
            "silence_threshold": 0.006,
            "min_segment_seconds": 0.5,
            "max_segment_seconds": 0.5,
            "silence_seconds": 0.1,
        }
        self.app.reload_lock = asyncio.Lock()
        self.app.clients = 0
        self.app.reload_tuning = AsyncMock()
        self.app.recognizer = FakeRecognizer()
        self.app.corrector = FakeCorrector()
        self.server = await serve(self.app.handle, "127.0.0.1", 0, ping_interval=None)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        asr_server.RECORDINGS = self.old_recordings
        shutil.rmtree(TEST_FILES, ignore_errors=True)

    def uri(self, token="integration-token"):
        return f"ws://127.0.0.1:{self.port}/ws?token={token}"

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
            await websocket.send(json.dumps({
                "type": "start", "sample_rate": 16000, "channels": 1, "encoding": "pcm16",
            }))
            self.assertEqual(await self.receive(websocket), {"type": "ready"})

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

            await websocket.send(json.dumps({"type": "resume", "text": "人工修改"}))
            self.assertEqual(await self.receive(websocket), {"type": "ready"})
            await websocket.send(pcm)
            await self.receive_until(websocket, "text", "corrected")

            await websocket.send(json.dumps({"type": "pause"}))
            await self.receive_until(websocket, "paused")
            await websocket.send(json.dumps({"type": "save", "text": "最终文字"}))
            done = await self.receive_until(websocket, "done")
            self.assertEqual(done["transcript"], "最终文字")
            self.assertEqual(done["recording"], recording)

        self.assertEqual((TEST_FILES / f"{recording}.txt").read_text(encoding="utf-8"), "最终文字")
        with wave.open(str(TEST_FILES / f"{recording}.wav"), "rb") as recording_wav:
            self.assertEqual(recording_wav.getnchannels(), 1)
            self.assertEqual(recording_wav.getsampwidth(), 2)
            self.assertEqual(recording_wav.getframerate(), 16000)
            self.assertEqual(recording_wav.getnframes(), 16000)

    async def test_compact_updates_keep_full_pause_and_save(self):
        async with connect(self.uri()) as ws:
            await ws.send(json.dumps({"type": "start", "sample_rate": 16000,
                                      "channels": 1, "compact_text": True}))
            await self.receive_until(ws, "ready")
            await ws.send(bytes(16000))
            draft = await self.receive_until(ws, "text", "draft")
            self.assertNotIn("transcript", draft)
            self.assertEqual(draft["draft_text"], "草稿")
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertNotIn("transcript", corrected)
            self.assertEqual(corrected["text"], "校正")
            await ws.send('{"type":"pause"}')
            self.assertEqual((await self.receive_until(ws, "paused"))["transcript"], "校正")
            await ws.send('{"type":"save"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "校正")

    async def test_backpressure_preserves_fifo(self):
        session = asr_server.Session()
        for i in range(4):
            session.segment_audio.extend(bytes([i, 0]))
            await self.app.queue_correction(session)
        session.segment_audio.extend(bytes([4, 0]))
        blocked = asyncio.create_task(self.app.queue_correction(session))
        await asyncio.sleep(0)
        self.assertFalse(blocked.done())
        for i in range(5):
            pcm, _ = await asyncio.wait_for(session.correction_queue.get(), 1)
            self.assertEqual(pcm, bytes([i, 0]))
            session.correction_queue.task_done()
        await blocked

    def test_small_packets_flush_without_loss_or_duplication(self):
        session = asr_server.Session()
        pcm = np.arange(17023, dtype="<i2").tobytes()
        blocks = [session.draft_input(pcm[i:i+2730]) for i in range(0, len(pcm), 2730)]
        self.assertEqual([len(b) for b in blocks if b], [9600] * 3)
        blocks.append(session.draft_input(bytes(16000), final=True))
        self.assertEqual(b"".join(blocks), pcm + bytes(16000))
        self.assertFalse(session.draft_pcm)

    async def test_first_draft_and_exact_cut_stop(self):
        def recognize(session, pcm, is_final=False):
            return "重复尾字" if is_final else "草稿"

        self.app.recognizer.recognize = recognize
        async with connect(self.uri()) as ws:
            await ws.send('{"type":"start","sample_rate":16000,"channels":1}')
            await self.receive_until(ws, "ready")
            await ws.send(bytes(9600))
            draft = await self.receive_until(ws, "text", "draft")
            self.assertEqual(draft["text"], "草稿")
            await ws.send(bytes(6400))
            await ws.send('{"type":"stop"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "校正")

    async def test_cuts_are_independent_of_packet_size(self):
        self.app.config = {}
        speech = np.full(16000, 3000, dtype="<i2").tobytes()
        quiet = np.full(16000, 100, dtype="<i2").tobytes()
        audio = speech * 9 + quiet + speech * 20 + speech[:500]
        for size in (274, 2730, len(audio)):
            session = asr_server.Session()
            segments = []
            drafts = []
            for i in range(0, len(audio), size):
                for part, cut in self.app.audio_parts(session, audio[i:i+size]):
                    drafts.append(part)
                    if cut:
                        await self.app.queue_correction(session)
                        segments.append(session.correction_queue.get_nowait()[0])
            self.assertEqual(segments, [speech * 9 + quiet, speech * 20])
            self.assertEqual(session.segment_audio, speech[:500])
            self.assertEqual(b"".join(drafts), audio)

    async def test_short_pause_does_not_cut(self):
        self.app.config = {}
        speech = np.full(32000, 3000, dtype="<i2").tobytes()
        audio = speech * 5 + bytes(8000) + speech + bytes(32000)
        part, cut = next(self.app.audio_parts(asr_server.Session(), audio))
        self.assertTrue(cut)
        self.assertTrue(len(audio) - 32000 < len(part) < len(audio))

    async def test_short_gap_accepted_near_deadline(self):
        self.app.config = {}
        speech = np.full(16000 * 18, 3000, dtype="<i2").tobytes()
        part, cut = next(self.app.audio_parts(asr_server.Session(), speech + bytes(8000)))
        self.assertTrue(cut)
        self.assertGreater(len(part), len(speech))

    async def test_punctuation_only_falls_back_to_complete_draft(self):
        self.app.corrector.correct = lambda session, pcm: "。。"
        self.app.recognizer.recognize = lambda session, pcm, final: "尾" if final else "开头"
        async with connect(self.uri()) as ws:
            await ws.send('{"type":"start","sample_rate":16000,"channels":1}')
            await self.receive_until(ws, "ready")
            await ws.send(bytes(32000))
            await ws.send('{"type":"stop"}')
            done = await self.receive_until(ws, "done")
            self.assertEqual(done["transcript"], "开头尾开头尾")

    async def test_invalid_token_closes_with_4401(self):
        async with connect(self.uri("wrong-token")) as websocket:
            with self.assertRaises(ConnectionClosedError) as caught:
                await websocket.recv()
            self.assertEqual(caught.exception.rcvd.code, 4401)


if __name__ == "__main__":
    unittest.main()
