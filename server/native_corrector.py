"""Keep one local ASR worker per server. The model never sees another cut's audio."""
import asyncio
import base64
import json
import logging
import math
import os
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from .audio import SAMPLE_RATE
    from .qwen_common import QwenPrompt, has_decode_loop
else:
    from audio import SAMPLE_RATE
    from qwen_common import QwenPrompt, has_decode_loop


_ROOT = Path(__file__).resolve().parents[1]
_MAX_REPLY = 1 << 20


class NativeQwenCorrector(QwenPrompt):
    def __init__(self, config, context):
        self.context = context
        self.lock = threading.Lock()
        self.closed = False
        self.process = None
        self.timeout = float(config.get("qwen_timeout_seconds", 60))
        if not math.isfinite(self.timeout) or not 0 < self.timeout <= threading.TIMEOUT_MAX:
            raise ValueError("qwen_timeout_seconds 超出有效范围")
        threads = config.get("qwen_threads", min(4, os.cpu_count() or 1))
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError("qwen_threads 必须是 1 到 16 的整数")
        model = (_ROOT / config.get("qwen_model", "server/models/Qwen3-ASR-1.7B")).resolve()
        worker = (_ROOT / config.get("qwen_worker", self.default_worker)).resolve()
        self.command = self._command(worker, model, threads, config)
        if not worker.is_file() or not os.access(worker, os.X_OK):
            raise FileNotFoundError(f"请先安装 {self.backend} 并检查 qwen_worker 可执行文件：{worker}")
        self._start()
        # Keep queued lectures off the shared pool used by drafts and disk I/O.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self.backend)

    def _start(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        with self._transaction() as proc:
            if self.closed:
                raise RuntimeError("校正进程已关闭")
            self._ready(proc.stdout)
        logging.info("已加载 %s，后端 %s，设备 %s", self.model_name, self.backend, self.device)

    @contextmanager
    def _transaction(self):
        # Cover blocked writes as well as reads, including progress-only replies.
        proc = self.process
        expired = threading.Event()

        def expire():
            expired.set()
            proc.kill()

        watchdog = threading.Timer(self.timeout, expire)
        watchdog.start()
        try:
            try:
                yield proc
            finally:
                watchdog.cancel()
                watchdog.join()
                if expired.is_set():
                    raise TimeoutError(f"{self.backend} 超时，已结束校正进程")
        except BaseException:
            # Discard the whole stream on framing errors. Never consume a late
            # response as a different session's transcription.
            self._stop(wait=False)
            raise

    def _stop(self, wait):
        proc, self.process = self.process, None
        if proc is None:
            return
        if not wait:
            proc.kill()
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        proc.stdout.close()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def close(self, wait=True):
        self.closed = True
        self.executor.shutdown(wait=wait, cancel_futures=True)
        proc = self.process
        if not wait and proc is not None:
            proc.kill()  # Interrupt a blocked read before waiting for its lock.
        with self.lock:
            self._stop(wait)

    def _infer(self, pcm, hint, draft=""):
        if len(pcm) % 2 or len(pcm) > 120 * SAMPLE_RATE * 2:
            raise ValueError("校正音频必须是最长 120 秒的单声道 PCM16")
        # A prompted decode can invent speech on exact digital silence.
        if len(pcm) < SAMPLE_RATE // 2 or not pcm.strip(b"\x00"):
            return "", False
        prompt = self._combine_context(hint)
        if "\x00" in prompt or len(prompt.encode()) > 65536:
            raise ValueError("校正提示词包含空字符或超过 64 KiB")
        with self.lock:
            if self.closed:
                raise RuntimeError("校正进程已关闭")
            if self.process is None or self.process.poll() is not None:
                self._stop(wait=False)
                self._start()
            with self._transaction() as proc:
                text = self._transcribe(proc, pcm, prompt, draft)
        if text is None:
            raise RuntimeError(f"{self.backend} 未能完整解码")
        text = text.strip()
        if self._is_prompt_echo(text, hint):
            return "", True
        return ("" if has_decode_loop(text) else text), False

    def correct(self, session, pcm, context_hint=None):
        return self._infer(pcm, context_hint)[0]

    async def correct_with_status_async(self, pcm, context_hint=None):
        return await asyncio.get_running_loop().run_in_executor(self.executor, self._infer, pcm, context_hint)


class AntirezCorrector(NativeQwenCorrector):
    backend = "antirez"
    device = "cpu"
    default_worker = "tools/qwen_asr_worker"

    def _command(self, worker, model, threads, config):
        if not all((model / name).is_file() for name in ("vocab.json", "merges.txt")):
            raise FileNotFoundError(f"请将 qwen_model 设为含 vocab.json 和 merges.txt 的官方模型目录：{model}")
        return [worker, model, str(threads)]

    def _ready(self, stream):
        ready = stream.readline(64)
        if ready not in (b"QASR1 0.6B\n", b"QASR1 1.7B\n"):
            raise RuntimeError("antirez 初始化失败，请检查编译版本和原版 BF16 权重")
        self.model_name = "Qwen3-ASR-" + ready.split()[1].decode()

    def _transcribe(self, proc, pcm, prompt, draft):
        encoded = prompt.encode()
        proc.stdin.write(struct.pack("<II", len(encoded), len(pcm)) + encoded)
        proc.stdin.write(pcm)
        proc.stdin.flush()
        header = proc.stdout.read(4)
        if len(header) != 4:
            raise RuntimeError("antirez 进程中断")
        size, = struct.unpack("<I", header)
        if size > _MAX_REPLY or len(data := proc.stdout.read(size)) != size:
            raise RuntimeError("antirez 返回长度异常")
        return data.decode()


class SpeechCppCorrector(NativeQwenCorrector):
    backend = "speech.cpp"
    default_worker = "tools/speech/speech.exe" if os.name == "nt" else "tools/speech/speech"
    sequence = 0

    def _command(self, worker, model, threads, config):
        if not model.is_file() or model.suffix.lower() != ".gguf":
            raise FileNotFoundError(f"请将 qwen_model 设为本地 Qwen3-ASR GGUF 文件：{model}")
        return [worker, "worker", model, "--threads", str(threads),
                "--device", config.get("qwen_device", "cpu")]

    @staticmethod
    def _read(stream):
        line = stream.readline(_MAX_REPLY)
        if not line.endswith(b"\n"):
            raise RuntimeError("speech.cpp 进程中断或返回过长")
        message = json.loads(line)
        if not isinstance(message, dict):
            raise RuntimeError("speech.cpp 消息格式错误")
        return message

    def _ready(self, stream):
        ready = self._read(stream)
        model = ready.get("model") or {}
        if (ready.get("type") != "ready" or ready.get("protocol") != 4
                or model.get("architecture") != "qwen3-asr"):
            raise RuntimeError("speech.cpp 需要 worker 协议 4 和 Qwen3-ASR 模型")
        self.model_name = model["name"] + " " + model["weight_type"]
        self.device = model["device"]
        self.supports_draft = any(opt["name"] == "draft" for opt in model["options"])

    def _transcribe(self, proc, pcm, prompt, draft):
        self.sequence += 1
        key = str(self.sequence)
        chunk = dict(type="chunk", id=key, seq=0, pcm=base64.b64encode(pcm).decode("ascii"))
        request = dict(type="transcribe", id=key, sample_rate=SAMPLE_RATE, prompt=prompt)
        if draft and self.supports_draft:
            request["draft"] = draft
        for message in (chunk, request):
            proc.stdin.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
        proc.stdin.flush()
        while True:
            result = self._read(proc.stdout)
            if result.get("id") != key:
                raise RuntimeError("speech.cpp 请求编号不匹配")
            if result.get("type") == "progress":
                continue
            if result.get("type") != "end" or not isinstance(result.get("text"), str):
                raise RuntimeError("speech.cpp 校正失败")
            return result["text"] if result.get("stop") == "complete" else None

    async def verify_draft_async(self, pcm, draft_text):
        text, echo = await asyncio.get_running_loop().run_in_executor(
            self.executor, self._infer, pcm, None, draft_text
        )
        return text, echo, False

    verify_boundary_async = verify_draft_async
