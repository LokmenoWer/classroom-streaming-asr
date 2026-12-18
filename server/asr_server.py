import asyncio
import json
import logging
import os
import platform
import secrets
import struct
import sys
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import websockets
from websockets.asyncio.server import serve

if __package__:
    from .transcript_format import format_transcript, segment_delta
else:
    from transcript_format import format_transcript, segment_delta

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
CONFIG_PATH = ROOT.parent / "config.json"
SAMPLE_RATE = 16000
DRAFT_WINDOWS = {300: [0, 5, 3], 360: [0, 6, 3], 480: [0, 8, 4]}
DEFAULT_THREADS = 1 if sys.platform == "darwin" and platform.machine() == "arm64" else 4
FRAME_BYTES = SAMPLE_RATE // 100 * 2  # 10 ms of mono PCM16
SEGMENT_DEFAULTS = {
    "min_segment_seconds": 10.0,
    "max_segment_seconds": 20.0,
    "silence_seconds": 0.65,
    "silence_threshold": 0.006,
}
os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / "models"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("classroom-asr")


def pcm_float(pcm: bytes) -> np.ndarray:
    return np.multiply(np.frombuffer(pcm, dtype="<i2"), 1 / 32768, dtype=np.float32)


def load_config():
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = {
        "host": "0.0.0.0",
        "port": 14514,
        "serverUrl": "ws://127.0.0.1:14514/ws",
        "token": secrets.token_urlsafe(24),
        "streaming_device": "cpu",
        "model": "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online",
        "qwen_model": str(ROOT / "models" / "Qwen3-ASR-1.7B"),
        "qwen_backend": "auto",
        "mlx_int8": True,
        "mlx_model": "mlx-community/Qwen3-ASR-1.7B-bf16",
        "context": "中文大学课堂，准确记录老师原话，注意数字、日期和学科术语。",
        "draft_ms": 300,
        **SEGMENT_DEFAULTS,
    }
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


class AppendWave:
    def __init__(self, path: Path):
        self.path = path
        self.file = path.open("ab")

    def writeframesraw(self, pcm: bytes):
        self.file.write(pcm)

    def close(self):
        self.file.close()
        size = self.path.stat().st_size
        with self.path.open("r+b") as file:
            file.seek(4)
            file.write(struct.pack("<I", size - 8))
            file.seek(40)
            file.write(struct.pack("<I", size - 44))


@dataclass
class Session:
    cache: dict = field(default_factory=dict)
    wav: wave.Wave_write | AppendWave | None = None
    text_path: Path | None = None
    transcript: str = ""
    final_text: str = ""
    pending_text: str = ""
    draft_text: str = ""
    draft_ms: int = 300
    draft_pcm: bytearray = field(default_factory=bytearray)
    segment_audio: bytearray = field(default_factory=bytearray)
    # Backpressure instead of retaining an entire lecture if inference falls behind.
    correction_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=4))
    compact_text: bool = False
    correction_task: asyncio.Task | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    silence_samples: int = 0
    samples: int = 0
    started: bool = False
    paused: bool = False
    finished: bool = False
    send_messages: bool = True

    def draft_input(self, packet: bytes, *, final: bool = False) -> bytes:
        # Paraformer consumes 960 samples per chunk unit, regardless of tap size.
        stride = DRAFT_WINDOWS[self.draft_ms][1] * 960 * 2
        if not self.draft_pcm and (final or len(packet) % stride == 0):
            return packet
        self.draft_pcm.extend(packet)
        size = len(self.draft_pcm)
        if not final:
            size -= size % stride
        if not size:
            return b""
        ready = bytes(memoryview(self.draft_pcm)[:size])
        del self.draft_pcm[:size]
        return ready

    def combined_text(self) -> str:
        return self.final_text + self.pending_text + self.draft_text


class StreamingRecognizer:
    def __init__(self, model_name: str, device: str, threads: int = DEFAULT_THREADS):
        from funasr import AutoModel

        self.device = device
        self.lock = threading.Lock()
        log.info("正在加载快速草稿模型，device=%s，threads=%d", device, threads)
        cached = Path(os.environ["MODELSCOPE_CACHE"]) / "models" / model_name
        if not Path(model_name).exists() and all(
            (cached / name).is_file() for name in ("configuration.json", "config.yaml", "model.pt")
        ):
            model_name = str(cached.resolve())
        self.model = AutoModel(
            ncpu=threads,
            model=model_name,
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
        log.info("快速草稿模型加载完成")

    def recognize(self, session: Session, pcm: bytes, is_final: bool = False) -> str:
        audio = pcm_float(pcm)
        with self.lock:
            result = self.model.generate(
                input=audio,
                cache=session.cache,
                is_final=is_final,
                chunk_size=DRAFT_WINDOWS[session.draft_ms],
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
        if not result:
            return ""
        return result[0].get("text", "").strip()


class QwenCorrector:
    backend = "pytorch"

    def __init__(self, model_path: str, context: str, device: str | None = None):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.context = context
        self.lock = threading.Lock()
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda:0"
        elif sys.platform == "darwin" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        if self.device.startswith("cuda"):
            dtype = torch.bfloat16
        elif self.device == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32
        log.info("正在加载 Qwen3-ASR 高精度校正模型，backend=pytorch，device=%s", self.device)
        self.model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=self.device,
            max_inference_batch_size=1,
            max_new_tokens=256,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        log.info("Qwen3-ASR 高精度校正模型加载完成")

    def correct(self, session: Session, pcm: bytes) -> str:
        audio = pcm_float(pcm)
        if audio.size < SAMPLE_RATE // 4:
            return ""
        context = self.context
        if session.final_text:
            context += "\n前一段课堂内容：" + session.final_text[-120:]
        with self.lock:
            result = self.model.transcribe(
                audio=(audio, SAMPLE_RATE),
                language=None,
                context=context,
            )
        return result[0].text.strip()


class MLXQwenCorrector:
    backend = "mlx"
    device = "mlx"

    def __init__(self, model_path: str, context: str, *, int8: bool = False):
        self.context = context
        # MLX streams are thread-local. Import, load and infer on one persistent thread.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-asr")
        try:
            self.model = self.executor.submit(self._load, model_path, int8).result()
        except BaseException:
            self.executor.shutdown()
            raise

    @staticmethod
    def _load(model_path, int8):
        from qwen3_asr_mlx import Qwen3ASR

        log.info("正在加载 Qwen3-ASR 高精度校正模型，backend=mlx，model=%s", model_path)
        model = Qwen3ASR.from_pretrained(model_path)
        if int8:
            import mlx.core as mx
            import mlx.nn as nn

            # qwen3-asr-mlx 0.3.0 ties output logits to the embedding weight.
            # Quantize decoder projections only, keeping embeddings and encoder intact.
            decoder = getattr(model, "_decoder", None)
            if isinstance(decoder, nn.Module):
                nn.quantize(decoder, bits=8, group_size=64,
                            class_predicate=lambda _, layer: isinstance(layer, nn.Linear))
                mx.eval(decoder.parameters())
                mx.clear_cache()
                mx.set_cache_limit(256 * 1024**2)
                log.info("MLX 解码器已启用 8 位线性层，缓存上限 256 MiB")
            else:
                log.warning("未找到兼容的 MLX 解码器，沿用原始精度")
        log.info("Qwen3-ASR MLX 高精度校正模型加载完成")
        return model

    def correct(self, session: Session, pcm: bytes) -> str:
        return self.executor.submit(self._infer, pcm).result()

    async def correct_async(self, pcm: bytes) -> str:
        return await asyncio.get_running_loop().run_in_executor(self.executor, self._infer, pcm)

    def _infer(self, pcm: bytes) -> str:
        audio = pcm_float(pcm)
        if audio.size < SAMPLE_RATE // 4:
            return ""
        # Feeding previous transcripts back into short or silent clips causes echoes.
        context = self.context
        result = self.model.transcribe(
            audio, language=None, context=context,
            max_tokens=256 if audio.size > 8 * SAMPLE_RATE else 128,
        )
        text = result.text.strip()
        # On silence the model can return the prompt itself, including punctuation variants.
        normalized = "".join(c for c in text if c.isalnum())
        prompt = "".join(c for c in context if c.isalnum())
        if prompt and normalized and (normalized == prompt or (len(normalized) >= 6 and normalized in prompt)):
            return ""
        return text


def select_qwen_backend(config, system: str | None = None, machine: str | None = None) -> str:
    backend = str(config.get("qwen_backend", "auto")).lower()
    if backend == "auto":
        system = system or sys.platform
        machine = machine or platform.machine()
        return "mlx" if system == "darwin" and machine == "arm64" else "pytorch"
    if backend not in {"pytorch", "mlx"}:
        raise ValueError(f"未知 qwen_backend：{backend}，可选 auto、pytorch、mlx")
    return backend


def create_corrector(config):
    backend = select_qwen_backend(config)
    context = config.get("context", "中文课堂，准确记录老师原话。")
    if backend == "mlx":
        model = str(config.get("mlx_model", "mlx-community/Qwen3-ASR-1.7B-bf16"))
        model_path = Path(model)
        if model_path.is_absolute():
            model = str(model_path)
        elif model.startswith(".") or model.startswith("server/") or (ROOT.parent / model_path).exists():
            model = str((ROOT.parent / model_path).resolve())
        return MLXQwenCorrector(model, context, int8=config.get("mlx_int8", True))

    qwen_model = Path(config.get("qwen_model", "server/models/Qwen3-ASR-1.7B"))
    if not qwen_model.is_absolute():
        qwen_model = (ROOT.parent / qwen_model).resolve()
    return QwenCorrector(str(qwen_model), context, config.get("qwen_device"))


class AsrServer:
    def __init__(self, config):
        self.config = config
        self.corrector = create_corrector(config)
        self.recognizer = StreamingRecognizer(
            config["model"], config.get("streaming_device", "cpu"),
            config.get("draft_threads", DEFAULT_THREADS))
        self.clients = 0
        self.reload_lock = asyncio.Lock()

    async def reload_tuning(self):
        # Never change shared models or cut parameters during a capture.
        if self.clients or not CONFIG_PATH.is_file():
            return
        try:
            current = load_config()
            tuning = {k: current.get(k, v) for k, v in SEGMENT_DEFAULTS.items()}
            ms = current.get("draft_ms", 300)
            threads = current.get("draft_threads", DEFAULT_THREADS)
            if ms not in DRAFT_WINDOWS or not isinstance(threads, int) or not 1 <= threads <= 64:
                raise ValueError("无效的草稿参数")
            if threads != self.config.get("draft_threads", DEFAULT_THREADS):
                self.recognizer = await asyncio.to_thread(
                    StreamingRecognizer, self.config["model"], self.recognizer.device, threads)
            self.config.update(tuning, draft_ms=ms, draft_threads=threads)
        except Exception:
            log.exception("读取调优配置失败，保留原配置")

    async def send_snapshot(self, websocket, session: Session, text: str = "",
                            final: bool = False, stage: str = "draft", send: bool = True):
        if not send or not session.send_messages:
            return
        async with session.send_lock:
            payload = {
                "type": "text", "text": text, "pending_text": session.pending_text,
                "draft_text": session.draft_text, "final": final, "stage": stage,
            }
            if not session.compact_text:
                payload["transcript"] = session.combined_text()
            try:
                await websocket.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            except websockets.ConnectionClosed:
                # Keep draining the bounded queue so disconnects can finish saving.
                session.send_messages = False

    def audio_parts(self, session: Session, pcm: bytes):
        """Yield draft input up to each cut. The caller queues and clears cut segments."""
        config = SEGMENT_DEFAULTS | self.config
        minimum = round(config["min_segment_seconds"] * SAMPLE_RATE) * 2
        maximum = round(config["max_segment_seconds"] * SAMPLE_RATE) * 2
        quiet = round(config["silence_seconds"] * SAMPLE_RATE)
        threshold = (config["silence_threshold"] * 32768) ** 2 * (FRAME_BYTES // 2)
        segment = session.segment_audio
        start = offset = 0
        while offset < len(pcm):
            end = min(len(pcm), offset + FRAME_BYTES - len(segment) % FRAME_BYTES)
            segment.extend(pcm[offset:end])
            offset = end
            if len(segment) % FRAME_BYTES:
                break
            frame = np.frombuffer(segment, dtype="<i2", count=FRAME_BYTES // 2,
                                  offset=len(segment) - FRAME_BYTES).astype(np.float32)
            if np.dot(frame, frame) < threshold:
                session.silence_samples += frame.size
            else:
                session.silence_samples = 0
            if len(segment) < min(minimum, maximum):
                continue
            # Prefer long pauses first. As the deadline approaches, accept
            # shorter gaps so a hard cut is less likely to split a word.
            remaining = (maximum - len(segment)) / max(1, maximum - minimum)
            required = min(quiet, max(SAMPLE_RATE // 8, round(quiet * remaining)))
            if len(segment) >= maximum or session.silence_samples >= required:
                yield pcm[start:end], True
                start = end
        if start < len(pcm):
            yield pcm[start:], False

    async def process_draft(self, websocket, session: Session, part: bytes, cut: bool, send=True):
        # Flush the recognizer's lookahead into the same correction as its audio.
        # Otherwise a late syllable can reappear in the next draft or fallback.
        blocks = [(session.draft_input(part), False)]
        if cut:
            blocks.append((session.draft_input(bytes(SAMPLE_RATE), final=True), True))
        for block, final in blocks:
            if not block:
                continue
            text = await asyncio.to_thread(self.recognizer.recognize, session, block, final)
            if text:
                text = segment_delta(session.draft_text, text)
                session.draft_text += text
                await self.send_snapshot(websocket, session, text, send=send)
        if cut:
            session.cache = {}
            await self.queue_correction(session)

    async def queue_correction(self, session: Session):
        if not session.segment_audio:
            return
        pcm = bytes(session.segment_audio)
        session.segment_audio.clear()
        session.silence_samples = 0
        draft = session.draft_text
        session.pending_text += draft
        session.draft_text = ""
        await session.correction_queue.put((pcm, draft))

    async def correction_worker(self, websocket, session: Session):
        while True:
            pcm, draft = await session.correction_queue.get()
            try:
                send = session.send_messages
                try:
                    if isinstance(self.corrector, MLXQwenCorrector):
                        corrected = await self.corrector.correct_async(pcm)
                    else:
                        corrected = await asyncio.to_thread(self.corrector.correct, session, pcm)
                except Exception:
                    log.exception("Qwen 校正失败，本段保留快速草稿")
                    corrected = ""
                if corrected and any(c.isalnum() for c in corrected):
                    log.info("完成一段高精度校正，本段字数=%d", len(corrected))
                else:
                    corrected = draft
                    log.info("本段沿用快速草稿，字数=%d", len(draft))
                corrected = segment_delta(session.final_text, format_transcript(corrected))
                session.final_text += corrected
                session.pending_text = session.pending_text[len(draft):]
                await self.send_snapshot(
                    websocket, session, corrected, True, "corrected", send)
            finally:
                session.correction_queue.task_done()

    async def complete_capture(self, websocket, session: Session, send: bool):
        if session.correction_task is None and session.wav is None:
            return
        try:
            if session.started and session.samples:
                # At an exact cut the queued correction already covers the tail.
                if session.segment_audio:
                    await self.process_draft(websocket, session, b"", True, send)
                if session.correction_task:
                    await session.correction_queue.join()
        finally:
            if session.correction_task:
                session.correction_task.cancel()
                try:
                    await session.correction_task
                except asyncio.CancelledError:
                    pass
                session.correction_task = None
            if session.wav:
                session.wav.close()
                session.wav = None

    async def pause(self, websocket, session: Session):
        if not session.started or session.finished or session.paused:
            return
        session.paused = True
        await self.complete_capture(websocket, session, True)
        session.transcript = session.combined_text()
        if session.text_path:
            session.text_path.write_text(session.transcript, encoding="utf-8")
        await websocket.send(json.dumps({
            "type": "paused",
            "transcript": session.transcript,
            "recording": session.text_path.stem if session.text_path else "",
        }, ensure_ascii=False))
        log.info("会话已暂停：%s", session.text_path)

    async def resume(self, websocket, session: Session, edited_text: str):
        if not session.paused or session.finished or not session.text_path:
            return
        session.final_text = edited_text
        session.pending_text = ""
        session.draft_text = ""
        session.transcript = edited_text
        session.cache = {}
        session.segment_audio.clear()
        session.draft_pcm.clear()
        session.silence_samples = 0
        session.wav = AppendWave(session.text_path.with_suffix(".wav"))
        session.paused = False
        session.send_messages = True
        session.correction_task = asyncio.create_task(
            self.correction_worker(websocket, session))
        await websocket.send(json.dumps({"type": "ready"}))
        log.info("会话继续：%s", session.text_path.stem)

    async def save(self, websocket, session: Session, edited_text: str):
        if not session.started or session.finished:
            return
        if not session.paused:
            session.paused = True
            await self.complete_capture(websocket, session, True)
        session.final_text = edited_text
        session.pending_text = ""
        session.draft_text = ""
        session.transcript = edited_text
        await self.finish(websocket, session)

    async def finish(self, websocket, session: Session, send_done: bool = True):
        if session.finished:
            return
        session.finished = True
        session.send_messages = send_done
        try:
            await self.complete_capture(websocket, session, send_done)
        except Exception:
            log.exception("结束识别失败")
        finally:
            session.transcript = session.combined_text()
            if session.text_path:
                session.text_path.write_text(session.transcript, encoding="utf-8")
            if send_done:
                await websocket.send(json.dumps({
                    "type": "done",
                    "transcript": session.transcript,
                    "recording": session.text_path.stem if session.text_path else "",
                }, ensure_ascii=False))
            log.info("会话结束，字数=%d，录音=%s", len(session.transcript), session.text_path)

    async def handle(self, websocket):
        query = parse_qs(urlparse(websocket.request.path).query)
        token = query.get("token", [""])[0]
        if not secrets.compare_digest(token, self.config["token"]):
            await websocket.close(code=4401, reason="访问令牌错误")
            return

        async with self.reload_lock:
            await self.reload_tuning()
            self.clients += 1
        try:
            await self.capture(websocket)
        finally:
            self.clients -= 1

    async def capture(self, websocket):
        session = Session(draft_ms=self.config.get("draft_ms", 300))
        remote = websocket.remote_address
        log.info("客户端已连接：%s", remote)
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    if not session.started or session.finished or session.paused:
                        continue
                    session.wav.writeframesraw(message)
                    session.samples += len(message) // 2
                    for part, cut in self.audio_parts(session, message):
                        await self.process_draft(websocket, session, part, cut)
                    continue

                data = json.loads(message)
                action = data.get("type")
                if action == "start" and not session.started:
                    if data.get("sample_rate") != SAMPLE_RATE or data.get("channels") != 1:
                        await websocket.send(json.dumps({"type": "error", "message": "仅支持 16kHz 单声道 PCM16"}))
                        continue
                    recordings = getattr(self, "recordings", RECORDINGS)
                    recordings.mkdir(exist_ok=True)
                    name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
                    session.text_path = recordings / f"{name}.txt"
                    session.wav = wave.open(str(recordings / f"{name}.wav"), "wb")
                    session.wav.setnchannels(1)
                    session.wav.setsampwidth(2)
                    session.wav.setframerate(SAMPLE_RATE)
                    session.compact_text = data.get("compact_text") is True
                    session.started = True
                    session.correction_task = asyncio.create_task(
                        self.correction_worker(websocket, session))
                    await websocket.send(json.dumps({"type": "ready"}))
                    log.info("开始录音：%s", session.text_path.stem)
                elif action == "pause":
                    await self.pause(websocket, session)
                elif action == "resume":
                    await self.resume(websocket, session, data["text"] if "text" in data else session.combined_text())
                elif action == "save":
                    await self.save(websocket, session, data["text"] if "text" in data else session.combined_text())
                elif action == "stop":
                    await self.finish(websocket, session)
        except websockets.ConnectionClosed:
            pass
        except Exception as exc:
            log.exception("会话异常")
            try:
                await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
            except websockets.ConnectionClosed:
                pass
        finally:
            await self.finish(websocket, session, send_done=False)
            log.info("客户端已断开：%s", remote)

    async def run(self):
        self.recordings = RECORDINGS
        if self.recordings.is_dir() and not os.access(self.recordings, os.W_OK):
            self.recordings = ROOT / "recordings-local"
            log.warning("原录音目录不可写，新录音将保存至 %s", self.recordings)
        self.recordings.mkdir(exist_ok=True, mode=0o700)

        async def health(connection, request):
            if request.path == "/health":
                body = json.dumps({
                    "status": "ok",
                    "draft": f"Paraformer {self.config.get('draft_ms', 300)}ms {self.recognizer.device}",
                    "draft_threads": self.config.get("draft_threads", DEFAULT_THREADS),
                    "clients": self.clients,
                    "corrector": "Qwen3-ASR-1.7B " + self.corrector.device,
                    "corrector_backend": self.corrector.backend,
                }, ensure_ascii=False)
                return connection.respond(HTTPStatus.OK, body + "\n")
            return None

        async with serve(
            self.handle,
            self.config["host"],
            self.config["port"],
            process_request=health,
            max_size=1024 * 1024,
            max_queue=8,
            ping_interval=20,
            ping_timeout=30,
        ):
            log.info("服务已启动：ws://%s:%d/ws", self.config["host"], self.config["port"])
            log.info("录音与文字保存目录：%s", self.recordings)
            await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(AsrServer(load_config()).run())
    except KeyboardInterrupt:
        pass
