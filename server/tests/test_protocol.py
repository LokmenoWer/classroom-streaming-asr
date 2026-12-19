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

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR))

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
            self.assertEqual(draft["draft_text"], "草稿")
            corrected = await self.receive_until(ws, "text", "corrected")
            self.assertNotIn("transcript", corrected)
            self.assertEqual(corrected["text"], "校正")
            await ws.send('{"type":"pause"}')
            self.assertEqual((await self.receive_until(ws, "paused"))["transcript"], "校正")
            await ws.send('{"type":"save"}')
            self.assertEqual((await self.receive_until(ws, "done"))["transcript"], "校正")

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


if __name__ == "__main__":
    unittest.main()
