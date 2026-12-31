import asyncio
import json
import logging
import os
import secrets
import struct
import threading
import wave
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import websockets
from websockets.asyncio.server import serve

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
CONFIG_PATH = ROOT.parent / "config.json"
SAMPLE_RATE = 16000
CHUNK_SIZE = [0, 8, 4]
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
    config = {
        "host": "0.0.0.0",
        "port": 14514,
        "serverUrl": "ws://127.0.0.1:14514/ws",
        "token": secrets.token_urlsafe(24),
        "streaming_backend": "funasr",
        "streaming_device": "cpu",
        "model": "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online",
        "qwen_backend": "pytorch",
        "qwen_model": str(ROOT / "models" / "Qwen3-ASR-1.7B"),
        "context": "中文大学课堂，准确记录老师原话，注意数字、日期和学科术语。",
        "min_segment_seconds": 3.0,
        "max_segment_seconds": 12.0,
        "silence_seconds": 0.48,
        "silence_threshold": 0.006,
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
    segment_audio: bytearray = field(default_factory=bytearray)
    correction_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    correction_task: asyncio.Task | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    silence_samples: int = 0
    samples: int = 0
    started: bool = False
    paused: bool = False
    finished: bool = False
    send_messages: bool = True

    def combined_text(self) -> str:
        return self.final_text + self.pending_text + self.draft_text


class StreamingRecognizer:
    backend = "funasr"
    returns_full_text = False

    def __init__(self, model_name: str, device: str):
        from funasr import AutoModel

        self.device = device
        self.lock = threading.Lock()
        log.info("正在加载 480ms 快速草稿模型，device=%s", device)
        self.model = AutoModel(
            model=model_name,
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
        log.info("快速草稿模型加载完成")

    def recognize(self, session: Session, pcm: bytes, is_final: bool = False) -> str:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        with self.lock:
            result = self.model.generate(
                input=audio,
                cache=session.cache,
                is_final=is_final,
                chunk_size=CHUNK_SIZE,
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
        if not result:
            return ""
        return result[0].get("text", "").strip()


class QwenCorrector:
    def __init__(self, model_path: str, context: str):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.context = context
        self.lock = threading.Lock()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        log.info("正在加载 Qwen3-ASR 高精度校正模型，device=%s", self.device)
        self.model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=self.device,
            max_inference_batch_size=1,
            max_new_tokens=128,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        log.info("Qwen3-ASR 高精度校正模型加载完成")

    def correct(self, session: Session, pcm: bytes) -> str:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size < SAMPLE_RATE // 4:
            return ""
        context = self.context
        if session.final_text:
            context += "\n前一段课堂内容：" + session.final_text[-120:]
        with self.lock:
            result = self.model.transcribe(
                audio=(audio, SAMPLE_RATE),
                language="Chinese",
                context=context,
            )
        return result[0].text.strip()


def create_recognizer(config):
    backend = config.get("streaming_backend", "funasr")
    if backend == "sherpa-onnx":
        if __package__:
            from .sherpa_recognizer import SherpaRecognizer
        else:
            from sherpa_recognizer import SherpaRecognizer
        return SherpaRecognizer(config)
    if backend != "funasr":
        raise ValueError(f"未知 streaming_backend：{backend}，可选 funasr、sherpa-onnx")
    return StreamingRecognizer(config["model"], config.get("streaming_device", "cpu"))


def create_corrector(config):
    backend = config.get("qwen_backend", "pytorch")
    if backend == "none":
        return None
    if backend != "pytorch":
        raise ValueError(f"未知 qwen_backend：{backend}，可选 pytorch、none")
    path = ROOT.parent / config.get("qwen_model", "server/models/Qwen3-ASR-1.7B")
    return QwenCorrector(str(path.resolve()), config.get("context", "中文课堂，准确记录老师原话。"))


class AsrServer:
    def __init__(self, config):
        self.config = config
        self.corrector = create_corrector(config)
        self.recognizer = create_recognizer(config)

    async def send_snapshot(self, websocket, session: Session, text: str = "",
                            final: bool = False, stage: str = "draft", send: bool = True):
        if not send or not session.send_messages:
            session.transcript = session.combined_text()
            return
        async with session.send_lock:
            session.transcript = session.combined_text()
            payload = json.dumps({
                "type": "text",
                "text": text,
                "transcript": session.transcript,
                "pending_text": session.pending_text,
                "draft_text": session.draft_text,
                "final": final,
                "stage": stage,
            }, ensure_ascii=False)
            try:
                await websocket.send(payload)
            except websockets.ConnectionClosed:
                # Let the worker finish draining the pending cuts to disk.
                session.send_messages = False

    def should_correct(self, session: Session, pcm: bytes) -> bool:
        session.segment_audio.extend(pcm)
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        if rms < self.config.get("silence_threshold", 0.008):
            session.silence_samples += audio.size
        else:
            session.silence_samples = 0
        segment_seconds = len(session.segment_audio) / 2 / SAMPLE_RATE
        silence_seconds = session.silence_samples / SAMPLE_RATE
        silence_cut = (
            segment_seconds >= self.config.get("min_segment_seconds", 3.0)
            and silence_seconds >= self.config.get("silence_seconds", 0.48)
        )
        return silence_cut or segment_seconds >= self.config.get("max_segment_seconds", 12.0)

    async def process_audio(self, websocket, session: Session, pcm: bytes, *, flush=False, send=True):
        if not pcm and not (flush and session.segment_audio):
            return
        cut = flush or self.should_correct(session, pcm)
        full_text = getattr(self.recognizer, "returns_full_text", False) is True
        # FunASR normally spans cuts, while Sherpa owns a decoder per segment.
        # Without Qwen we must also flush FunASR's lookahead before committing.
        final = flush or (cut and (full_text or self.corrector is None))
        if flush and not full_text:
            pcm = bytes(SAMPLE_RATE)  # FunASR lookahead only. Never pad the WAV.
        try:
            text = await asyncio.to_thread(self.recognizer.recognize, session, pcm, final)
        except Exception as exc:
            if self.corrector is None:
                # The Android client treats an error as terminal. Preserve the
                # last good hypothesis on disk instead of retrying this flush.
                session.segment_audio.clear()
                raise RuntimeError("流式识别失败，请核对录音") from exc
            log.exception("流式草稿识别失败，保留原始音频供 Qwen 校正")
            text = session.draft_text if full_text else ""
        if final:
            session.cache.clear()
        previous = session.draft_text
        session.draft_text = text if full_text else previous + text
        if cut and self.corrector is None:
            # Android appends only corrected.text. Both live fields are snapshots.
            draft = session.draft_text
            session.final_text += draft
            session.draft_text = ""
            session.segment_audio.clear()
            session.silence_samples = 0
            await self.send_snapshot(websocket, session, draft, True, "corrected", send)
            return
        if session.draft_text != previous:
            await self.send_snapshot(websocket, session, text, send=send)
        if not cut:
            return
        audio = bytes(session.segment_audio)
        session.segment_audio.clear()
        session.silence_samples = 0
        draft = session.draft_text
        session.pending_text += draft
        session.draft_text = ""
        session.correction_queue.put_nowait((audio, draft))

    async def correction_worker(self, websocket, session: Session):
        while True:
            pcm, draft = await session.correction_queue.get()
            try:
                send = session.send_messages
                try:
                    corrected = await asyncio.to_thread(self.corrector.correct, session, pcm)
                except Exception:
                    log.exception("Qwen 校正失败，本段保留快速草稿")
                    corrected = ""
                if not corrected:
                    corrected = draft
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
                await self.process_audio(websocket, session, b"", flush=True, send=send)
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
        session.silence_samples = 0
        session.wav = AppendWave(session.text_path.with_suffix(".wav"))
        session.paused = False
        session.send_messages = True
        if self.corrector is not None:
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
            if send_done:
                send_done = False
                await websocket.send(json.dumps({
                    "type": "error", "message": "尾段识别失败，请核对录音",
                }, ensure_ascii=False))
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

        session = Session()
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
                    session.started = True
                    if self.corrector is not None:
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
            await self.finish(websocket, session, send_done=False)
            log.info("客户端已断开：%s", remote)

    async def health_request(self, connection, request):
        if request.path != "/health":
            return None
        draft = "Sherpa-ONNX" if self.recognizer.backend == "sherpa-onnx" else "Paraformer 480ms"
        body = json.dumps({
            "status": "ok",
            "draft": f"{draft} {self.recognizer.device.upper()}",
            "streaming_backend": self.recognizer.backend,
            "corrector": "none" if self.corrector is None else "Qwen3-ASR-1.7B " + self.corrector.device,
            "corrector_backend": "none" if self.corrector is None else "pytorch",
        }, ensure_ascii=False)
        return connection.respond(HTTPStatus.OK, body + "\n")

    async def run(self):
        RECORDINGS.mkdir(exist_ok=True)
        async with serve(
            self.handle,
            self.config["host"],
            self.config["port"],
            process_request=self.health_request,
            max_size=1024 * 1024,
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
