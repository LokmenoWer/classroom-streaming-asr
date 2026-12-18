import asyncio
import json
import logging
import os
import secrets
import struct
import sys
import threading
import wave
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import websockets
from websockets.asyncio.server import serve

if __package__:
    from .audio import AudioBuffer, DRAFT_WINDOWS, SAMPLE_RATE, SEGMENT_DEFAULTS, pcm_float
    from .mlx_corrector import MLX_MODEL, MLXQwenCorrector, select_qwen_backend
    from .transcript_format import format_transcript, segment_delta
else:
    from audio import AudioBuffer, DRAFT_WINDOWS, SAMPLE_RATE, SEGMENT_DEFAULTS, pcm_float
    from mlx_corrector import MLX_MODEL, MLXQwenCorrector, select_qwen_backend
    from transcript_format import format_transcript, segment_delta

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
if RECORDINGS.is_dir() and not os.access(RECORDINGS, os.W_OK):
    RECORDINGS = ROOT / "recordings-local"
CONFIG_PATH = ROOT.parent / "config.json"
DEFAULT_THREADS = 1 if select_qwen_backend({}) == "mlx" else 4
os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / "models"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("classroom-asr")


def load_config():
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = json.loads((ROOT.parent / "config.example.json").read_text(encoding="utf-8"))
    config.update(serverUrl="ws://127.0.0.1:14514/ws", token=secrets.token_urlsafe(24))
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
    audio: AudioBuffer = field(default_factory=AudioBuffer)
    correction_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=4))
    compact_text: bool = False
    correction_task: asyncio.Task | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    samples: int = 0
    started: bool = False
    paused: bool = False
    finished: bool = False
    send_messages: bool = True

    def combined_text(self) -> str:
        return self.final_text + self.pending_text + self.draft_text


def local_draft_model(name):
    path = Path(name)
    if not path.is_dir():
        path = Path(os.environ["MODELSCOPE_CACHE"]) / "models" / name
    if all((path / file).is_file() for file in ("configuration.json", "config.yaml", "model.pt")):
        return str(path.resolve())


class StreamingRecognizer:
    def __init__(self, model_name: str, device: str, threads: int = DEFAULT_THREADS):
        from funasr import AutoModel

        self.device = device
        self.lock = threading.Lock()
        log.info("正在加载快速草稿模型，device=%s，threads=%d", device, threads)
        self.model = AutoModel(
            ncpu=threads,
            model=local_draft_model(model_name) or model_name,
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
                chunk_size=session.audio.chunk_size,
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
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if not device and sys.platform == "darwin" and torch.backends.mps.is_available():
            self.device = "mps"
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        if self.device == "mps":
            dtype = torch.float16
        log.info("正在加载 Qwen3-ASR 高精度校正模型，device=%s", self.device)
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


def create_corrector(config):
    context = config.get("context", "中文课堂，准确记录老师原话。")
    if select_qwen_backend(config) == "mlx":
        model = config.get("mlx_model", MLX_MODEL)
        path = ROOT.parent / model
        if model.startswith((".", "server/")) or path.exists():
            model = str(path.resolve())
        return MLXQwenCorrector(model, context, int8=config.get("mlx_int8", True))
    path = ROOT.parent / config.get("qwen_model", "server/models/Qwen3-ASR-1.7B")
    return QwenCorrector(str(path.resolve()), context, config.get("qwen_device"))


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
                "type": "text",
                "text": text,
                "pending_text": session.pending_text,
                "draft_text": session.draft_text,
                "final": final,
                "stage": stage,
            }
            if not session.compact_text:
                payload["transcript"] = session.combined_text()
            try:
                await websocket.send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            except websockets.ConnectionClosed:
                # Keep draining the bounded queue so disconnects can finish saving.
                session.send_messages = False

    async def process_audio(self, websocket, session, pcm, final=False, send=True):
        for block, segment in session.audio.feed(pcm, final):
            text = await asyncio.to_thread(
                self.recognizer.recognize, session, block, segment is not None)
            if text:
                text = segment_delta(session.draft_text, text)
                session.draft_text += text
                await self.send_snapshot(websocket, session, text, send=send)
            if segment is not None:
                session.cache.clear()
                await self.queue_correction(session, segment)

    async def queue_correction(self, session: Session, pcm: bytes):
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
                if not corrected or not any(c.isalnum() for c in corrected):
                    corrected = draft
                corrected = segment_delta(session.final_text, format_transcript(corrected))
                session.final_text += corrected
                session.pending_text = session.pending_text[len(draft):]
                await self.send_snapshot(
                    websocket, session, corrected, True, "corrected", send)
                log.info("完成一段高精度校正，本段字数=%d", len(corrected))
            finally:
                session.correction_queue.task_done()

    async def complete_capture(self, websocket, session: Session, send: bool):
        if session.correction_task is None and session.wav is None:
            return
        try:
            if session.started and session.samples:
                await self.process_audio(websocket, session, b"", final=True, send=send)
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
            session = Session(audio=AudioBuffer(self.config))
            self.clients += 1

        remote = websocket.remote_address
        log.info("客户端已连接：%s", remote)
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    if not session.started or session.finished or session.paused:
                        continue
                    session.wav.writeframesraw(message)
                    session.samples += len(message) // 2
                    await self.process_audio(websocket, session, message)
                    continue

                data = json.loads(message)
                action = data.get("type")
                if action == "start" and not session.started:
                    if data.get("sample_rate") != SAMPLE_RATE or data.get("channels") != 1:
                        await websocket.send(json.dumps({"type": "error", "message": "仅支持 16kHz 单声道 PCM16"}))
                        continue
                    RECORDINGS.mkdir(exist_ok=True)
                    name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
                    session.text_path = RECORDINGS / f"{name}.txt"
                    session.wav = wave.open(str(RECORDINGS / f"{name}.wav"), "wb")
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
                    await self.resume(websocket, session, data.get("text", session.transcript))
                elif action == "save" and "text" in data:
                    await self.save(websocket, session, data["text"])
                elif action in ("stop", "save"):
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
            try:
                await self.finish(websocket, session, send_done=False)
            finally:
                self.clients -= 1
            log.info("客户端已断开：%s", remote)

    async def run(self):
        RECORDINGS.mkdir(exist_ok=True, mode=0o700)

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
            log.info("录音与文字保存目录：%s", RECORDINGS)
            await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(AsrServer(load_config()).run())
    except KeyboardInterrupt:
        pass
