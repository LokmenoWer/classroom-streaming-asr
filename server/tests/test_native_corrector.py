"""Exercise real pipes without downloading a model or requiring a C compiler."""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr_server as asr
import native_corrector

PCM = b"\x00\x80\xff\x7f" * 2000

# A separate interpreter also catches encoding, framing and flushing errors
# which mocks of individual .read() calls would miss.
WORKER = r"""
import base64, json, struct, sys, time
r, w = sys.stdin.buffer, sys.stdout.buffer
speech = sys.argv[1] == "worker"
if speech:
    print(json.dumps(dict(type="ready", protocol=4, model=dict(
        architecture="qwen3-asr", name="Qwen3-ASR-0.6B", weight_type="Q8_0",
        device="CPU", options=[dict(name="draft"), dict(name="prompt")]))), flush=True)
else:
    w.write(b"QASR1 0.6B\n")
    w.flush()
while True:
    draft = ""
    if speech:
        line = r.readline()
        if not line: break
        chunk, request = json.loads(line), json.loads(r.readline())
        assert chunk["type"] == "chunk" and chunk["seq"] == 0
        assert request["type"] == "transcribe" and request["sample_rate"] == 16000
        assert request["id"] == chunk["id"]
        key = request["id"]
        pcm = base64.b64decode(chunk["pcm"], validate=True)
        prompt, draft = request["prompt"], request.get("draft", "")
    else:
        header = r.read(8)
        if not header: break
        p, n = struct.unpack("<II", header)
        prompt, pcm = r.read(p).decode(), r.read(n)
    assert pcm == b"\x00\x80\xff\x7f" * 2000
    mode = prompt.split("\n")[-1]
    if mode == "hang": time.sleep(20)
    if mode == "crash": sys.exit(2)
    text = "识别" + prompt + "|" + draft
    if mode == "echo": text = prompt
    if mode == "loop": text = "一二三四"*8
    if mode == "blank": text = ""
    if speech:
        print(json.dumps(dict(type="progress", id=key, done=0.5)), flush=True)
        print(json.dumps(dict(type="end", id=key if mode != "stale" else "old", text=text,
                              stop="model_limit" if mode == "limit" else "complete")), flush=True)
    else:
        raw = text.encode()
        w.write(struct.pack("<I", len(raw) if mode != "size" else 2**31) + raw)
        w.flush()
"""


class NativeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(native_corrector, "_ROOT", self.root))
        for name in ("vocab.json", "merges.txt", "local.gguf"):
            (self.root / name).touch()
        popen = subprocess.Popen
        self.processes = []

        def start(command, **kwargs):
            process = popen([sys.executable, "-c", WORKER, *command[1:]], **kwargs)
            self.processes.append(process)
            return process

        self.spawn = self.enterContext(patch.object(subprocess, "Popen", side_effect=start))

    def make(self, backend="antirez", **options):
        config = dict(qwen_backend=backend, context="课堂", qwen_worker=sys.executable,
                      qwen_model="local.gguf" if backend == "speech.cpp" else ".", qwen_threads=2)
        corrector = asr.create_corrector(config | options)
        self.addCleanup(asr.close_corrector, corrector)
        return corrector

    async def test_isolated_requests_share_one_model(self):
        for backend in ("antirez", "speech.cpp"):
            with self.subTest(backend=backend):
                c = self.make(backend)
                proc = c.process
                hints = ["  数学  ", "物理", None, "导数\n微分", "English"]
                results = await asyncio.gather(*(c.correct_with_status_async(PCM, h) for h in hints))
                self.assertEqual(results, [("识别课堂" + ("\n" + h.strip() if h else "") + "|", False) for h in hints])
                self.assertIs(c.process, proc)
                self.assertNotIn("课堂", str(c.command))
                self.assertIn(str(self.root), str(c.command))
                self.assertEqual(c.correct(asr.Session(final_text="不拼入草稿"), PCM), "识别课堂|")
                self.assertEqual(await c.correct_with_status_async(PCM, "echo"), ("", True))
                for hint in ("loop", "blank"):
                    self.assertEqual(await c.correct_with_status_async(PCM, hint), ("", False))
                c.close()
                c.close()
                self.assertEqual(proc.returncode, 0)
                with self.assertRaises(RuntimeError):
                    c.correct(None, PCM)

    async def test_failed_worker_does_not_poison_another_request(self):
        for backend, hint in [("antirez", "size"), ("antirez", "crash"), ("speech.cpp", "stale")]:
            c = self.make(backend)
            old = c.process
            server = object.__new__(asr.AsrServer)
            server.corrector = c
            correct = server._make_correct_fn(SimpleNamespace(lecture_id="test"))
            with self.assertLogs("classroom-asr", level="WARNING"):
                self.assertEqual(await correct(PCM, hint), ("", False, True))
            self.assertIsNotNone(old.returncode)
            self.assertEqual(await correct(PCM), ("识别课堂|", False, False))
            self.assertIsNot(c.process, old)

    async def test_timeout_resets_pipe_and_kills_hung_worker(self):
        c = self.make()
        old = c.process
        c.timeout = 0.1
        with self.assertRaises(TimeoutError):
            await c.correct_with_status_async(PCM, "hang")
        self.assertIsNotNone(old.returncode)
        c.timeout = 5
        self.assertEqual(c.correct(None, PCM), "识别课堂|")

    async def test_shutdown_interrupts_running_decode_and_cancels_queue(self):
        c = self.make()
        proc = c.process
        first = asyncio.create_task(c.correct_with_status_async(PCM, "hang"))
        async with asyncio.timeout(2):
            while not c.lock.locked():
                await asyncio.sleep(.005)
        queued = asyncio.create_task(c.correct_with_status_async(PCM))
        await asyncio.sleep(0)
        await asyncio.wait_for(asyncio.to_thread(c.close, wait=False), timeout=2)
        with self.assertRaises((RuntimeError, OSError)):
            await first
        with self.assertRaises(asyncio.CancelledError):
            await queued
        self.assertIsNotNone(proc.returncode)
        self.spawn.assert_called_once()

    async def test_health_reports_loaded_model_and_device(self):
        app = object.__new__(asr.AsrServer)
        app.config = {}
        app.clients = app.history_clients = 0
        app.recognizer = SimpleNamespace(device="cpu")
        for backend, label in (("antirez", "Qwen3-ASR-0.6B cpu"), ("speech.cpp", "Qwen3-ASR-0.6B Q8_0 CPU")):
            app.corrector = self.make(backend)
            connection = Mock()
            connection.respond.return_value.headers = {"Content-Type": "text/plain"}
            await app.health_request(connection, SimpleNamespace(path="/health"))
            status = json.loads(connection.respond.call_args.args[1])
            self.assertEqual(status["corrector_backend"], backend)
            self.assertEqual(status["corrector"], label)
            self.assertFalse(status["acoustic_coverage"])

    async def test_draft_is_a_separate_option_and_model_limit_is_failure(self):
        c = self.make("speech.cpp")
        server = object.__new__(asr.AsrServer)
        server.corrector = c
        server.config = dict(qwen_backend="speech.cpp", mlx_speculative=False)
        lecture = SimpleNamespace(doc=Mock(), storage=Mock())
        engine = server._build_engine(lecture)
        for verify in (engine.verify_draft_fn, engine.verify_boundary_fn):
            self.assertEqual(await verify(PCM, "原草稿"), ("识别课堂|原草稿", False, False))
        self.assertIsNone(engine.read_context_fn)
        self.assertIsNone(engine.review_empty_fn)
        server.config["speech_cpp_speculative"] = False
        self.assertIsNone(server._build_engine(lecture).verify_draft_fn)
        process = c.process
        with self.assertRaises(RuntimeError):
            await c.correct_with_status_async(PCM, "limit")
        self.assertIs(c.process, process)
        self.assertEqual(c.correct(None, PCM), "识别课堂|")

    def test_invalid_inputs_do_not_reach_worker(self):
        for opts in ({"qwen_threads": 0}, {"qwen_threads": 17}, {"qwen_timeout_seconds": float("nan")}):
            with self.assertRaises(ValueError):
                self.make(**opts)
        with self.assertRaises(FileNotFoundError):
            self.make("speech.cpp", qwen_model="missing.gguf")
        self.spawn.assert_not_called()
        c = self.make()
        self.assertEqual(c.correct(None, PCM[:-2]), "")
        self.assertEqual(c.correct(None, bytes(32000)), "")
        with self.assertRaises(ValueError):
            c.correct(None, PCM[:-1])
        with self.assertRaises(ValueError):
            c.correct(None, PCM, "bad\0prompt")
        self.assertEqual(c.correct(None, PCM), "识别课堂|")
        self.spawn.assert_called_once()

    def test_failed_handshake_leaves_no_process(self):
        with patch(__name__ + ".WORKER", 'print("unknown protocol", flush=True)'):
            with self.assertRaisesRegex(RuntimeError, "antirez"):
                self.make()
        self.assertIsNotNone(self.processes[-1].returncode)
