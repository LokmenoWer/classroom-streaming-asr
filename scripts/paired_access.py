"""Opt-in, per-Mac remote access for a provisioned iOS client.

The directory holds an authenticated ciphertext, never an audio stream or the
server credential. Only a V2 connection which knows this launch's token may
reach the loopback server. The phone also checks a fresh proof from this Mac.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import fcntl
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlencode
import urllib.request

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, WebSocketException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from storage import validate_lecture_id  # noqa: E402

HOME = Path.home() / "Library/Application Support/ClassroomASR/Remote"
PROFILE = HOME / "pairing.json"
CURRENT = HOME / "current.json"
DIRECTORY = "https://api.github.com/gists/"
FIELD = "endpoint.txt"
LABEL = b"ClassroomASR pairing v1"
HOST = re.compile(r"https://([a-z0-9-]{1,100}\.trycloudflare\.com)\b")
LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LOG = logging.getLogger("classroom-remote")


def write_private(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, separators=(",", ":"))
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def seal(key, data):
    nonce = os.urandom(12)
    raw = json.dumps(data, separators=(",", ":")).encode()
    return base64.b64encode(nonce + AESGCM(key).encrypt(nonce, raw, LABEL)).decode()


def publish(envelope, ident=None):
    # Never put tokens in the command line or echo a server error body.
    gh = shutil.which("gh") or "/opt/homebrew/bin/gh"
    doc = {"files": {FIELD: {"content": envelope}}}
    url = "gists"
    if ident:
        if not re.fullmatch("[0-9a-f]{32}", ident):
            raise ValueError("invalid directory identifier")
        url += "/" + ident
    else:
        doc["public"] = False
    result = subprocess.run(
        [gh, "api", "--hostname", "github.com", "--method", "PATCH" if ident else "POST",
         url, "--input", "-"],
        input=json.dumps(doc), text=True, capture_output=True, timeout=24,
    )
    if result.returncode:
        raise RuntimeError("GitHub 未更新，请检查网络和 gh auth status")
    saved = json.loads(result.stdout)
    if (saved["public"] is not False or not re.fullmatch("[0-9a-f]{32}", saved["id"])
            or saved["files"][FIELD]["content"].strip() != envelope
            or (ident and saved["id"] != ident)):
        raise ValueError("Unexpected directory response")
    return saved["id"]


def setup():
    if PROFILE.exists():
        raise SystemExit("已有配对身份，保留现有设置。")
    key = AESGCM.generate_key(bit_length=256)
    ident = publish(seal(key, {"version": 1, "offline": True}))
    write_private(PROFILE, {"serverURL": DIRECTORY + ident, "accessToken": base64.b64encode(key).decode()})
    print("已创建加密的手机配对记录。")


def health(port):
    try:
        with LOOPBACK.open(f"http://127.0.0.1:{port}/health", timeout=1.8) as response:
            data = json.load(response)
            return data.get("status") == "ok" and "corrector" in data and "draft" in data
    except (ValueError, OSError):
        return False


class Relay:
    def __init__(self, config, home=HOME):
        self.port = int(config["port"])
        # Scope belongs to the local connection, never a phone-supplied field.
        self.local = f"ws://127.0.0.1:{self.port}/ws?" + urlencode({
            "token": config["token"], "scope": "paired",
        })
        self.token = secrets.token_urlsafe(24)
        self.proof = os.urandom(32)
        self.host = ""
        self.clients = 0
        self.sessions = home / "sessions"
        self.sessions.mkdir(mode=0o700, exist_ok=True)
        self.folders = (ROOT / "server/recordings", ROOT / "server/recordings-local")

    def authorize(self, connection, request):
        try:
            headers = request.headers
            if (self.host and request.path == "/ws"
                    and headers.get("Host", "").split(":")[0].lower() == self.host
                    and headers.get("Upgrade", "").lower() == "websocket"
                    and headers.get("X-Forwarded-Proto") == "https"
                    and secrets.compare_digest(headers.get("Authorization", ""), "Bearer " + self.token)):
                if self.clients >= 5:
                    return connection.respond(503, "Retry later\n")
                return None
        except (ValueError, KeyError, TypeError, LookupError):
            pass
        return connection.respond(404, "Not found\n")

    def accepts_start(self, frame):
        if frame.get("protocol_version") != 2 or frame.get("channels") != 1 or frame.get("sample_rate") != 16000:
            return False
        ident = validate_lecture_id(frame.get("lecture_id"))
        # Only lectures created over this pairing can be reopened remotely.
        marker = self.sessions / hashlib.sha256(ident.encode()).hexdigest()
        if self.sessions.is_symlink() or marker.is_symlink():
            return False
        if marker.is_file():
            return True
        if any(os.path.lexists(folder / (ident + ext))
               for folder in self.folders for ext in (".wav", ".txt", ".state.json")):
            return False
        marker.touch(mode=0o600, exist_ok=False)
        return True

    async def to_local(self, phone, local):
        started = False
        browsing = False
        async for msg in phone:
            if isinstance(msg, str):
                data = json.loads(msg)
                if not isinstance(data, dict):
                    valid = False
                elif data.get("type") == "history":
                    # Browsing never registers a recording marker. The ASR
                    # server checks read/write access on every history request.
                    browsing = not started and data.get("protocol_version") == 2
                    valid = browsing
                elif browsing:
                    valid = False
                elif data.get("type") == "start":
                    started = self.accepts_start(data)
                    valid = started
                else:
                    valid = started
            else:
                valid = started and len(msg) >= 12 and msg[:4] == b"ASR2"
            if not valid:
                await phone.close(1008, "Use a new V2 lecture")
                return
            await local.send(msg)

    @staticmethod
    async def to_phone(local, phone):
        async for msg in local:
            await phone.send(msg)

    async def handle(self, phone):
        self.clients += 1
        try:
            challenge = await asyncio.wait_for(phone.recv(), 10)
            if not isinstance(challenge, str) or not re.fullmatch(r"[a-f0-9]{64}", challenge):
                await phone.close(1008)
                return
            async with connect(self.local, compression=None, open_timeout=4, close_timeout=2,
                               max_size=64 * 1024 * 1024) as local:
                await phone.send(base64.b64encode(hmac.digest(self.proof, challenge.encode(), "sha256")).decode())
                jobs = [asyncio.create_task(self.to_local(phone, local)),
                        asyncio.create_task(self.to_phone(local, phone))]
                try:
                    await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for job in jobs:
                        job.cancel()
                    await asyncio.gather(*jobs, return_exceptions=True)
        except (TimeoutError, ConnectionClosed, OSError, ValueError):
            await phone.close(1011)
        finally:
            self.clients -= 1

    async def register(self, profile, port, child):
        key = base64.b64decode(profile["accessToken"], validate=True)
        ident = profile["serverURL"].removeprefix(DIRECTORY)
        envelope = seal(key, {"version": 1, "url": f"wss://{self.host}/ws", "token": self.token,
                              "proof": base64.b64encode(self.proof).decode(), "issued": int(time.time())})
        await asyncio.to_thread(publish, envelope, ident)
        write_private(CURRENT, {"host": self.host, "relay": os.getpid(), "child": child.pid,
                                "localPort": port, "published": int(time.time())})
        print("已更新手机配对入口，正在验证公网连接。本机可正常使用。", flush=True)

    async def public_ready(self, logger):
        # An edge connection can be registered minutes before its hostname
        # resolves. Prove this is our own relay without starting a lecture.
        nonce = secrets.token_hex(32)
        try:
            async with connect(f"wss://{self.host}/ws", logger=logger, compression=None,
                               open_timeout=7, close_timeout=2, max_size=1024,
                               additional_headers={"Authorization": "Bearer " + self.token}) as probe:
                await probe.send(nonce)
                answer = await asyncio.wait_for(probe.recv(), 6)
                expected = base64.b64encode(hmac.digest(self.proof, nonce.encode(), "sha256"))
                return isinstance(answer, str) and secrets.compare_digest(answer.encode(), expected)
        except (OSError, TimeoutError, ValueError, WebSocketException):
            return False

    async def confirm_access(self, logger):
        # Keep this tunnel and its directory entry while DNS propagates.
        # A Mac may also be unable to reach a route the phone can already use.
        delay = 5
        while not await self.public_ready(logger):
            if delay == 10:
                print("公网连接暂未确认，域名可能仍在生效。将保留当前地址并重试，无需重启。", flush=True)
            await asyncio.sleep(delay)
            delay = min(60, delay * 2)
        print("手机自动配对已就绪。录音期间请保持联网，不要关闭此窗口。", flush=True)


async def terminate(child):
    if child is None or child.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        child.terminate()
    try:
        await asyncio.wait_for(child.wait(), 8)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            child.kill()
        await child.wait()


async def tunnel(relay, profile, stopped):
    quiet = logging.getLogger("asr-tunnel-transport")
    quiet.disabled = True
    async with serve(relay.handle, "127.0.0.1", 0, process_request=relay.authorize,
                     compression=None, open_timeout=5, close_timeout=3, max_queue=64,
                     ping_interval=15, ping_timeout=30, logger=quiet) as server:
        port = server.sockets[0].getsockname()[1]
        cloud = await asyncio.create_subprocess_exec(
            str(HOME / "cloudflared"), "tunnel", "--no-autoupdate", "--metrics", "127.0.0.1:0",
            "--edge-ip-version", "4", "--grace-period", "2s", "--protocol", "http2",
            "--url", f"http://127.0.0.1:{port}",
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )

        async def listen():
            registered = False
            while line := await cloud.stdout.readline():
                text = line.decode(errors="replace")
                if not registered and (found := HOST.search(text)):
                    relay.host = found[1]
                if not registered and relay.host and "Registered tunnel connection" in text:
                    for delay in (1, 3, 7, 15, 30):
                        try:
                            await relay.register(profile, port, cloud)
                            registered = True
                            tasks.append(asyncio.create_task(relay.confirm_access(quiet)))
                            break
                        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
                            print("正在重试更新跨网地址，本机仍可使用。", flush=True)
                            await asyncio.sleep(delay)
                    if not registered:
                        raise RuntimeError("无法更新配对入口")
            raise RuntimeError("跨网通道已断开")

        tasks = [asyncio.create_task(listen()), asyncio.create_task(stopped.wait())]
        try:
            # The confirmation task reports readiness only. It cannot end a
            # healthy tunnel, and is cancelled with the two lifetime tasks.
            done, _ = await asyncio.wait(tasks[:2], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            server.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await terminate(cloud)
            CURRENT.unlink(missing_ok=True)


async def run(local_only_if_running):
    profile = json.loads(PROFILE.read_text())
    config = json.loads((ROOT / "config.json").read_text())
    relay = Relay(config)
    stopped = asyncio.Event()
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stopped.set)
    owned = None
    if not health(relay.port):
        if local_only_if_running:
            raise SystemExit("请先启动本机转录服务。")
        env = dict(os.environ)
        if (ROOT / "server/models-local/SenseVoiceSmall").is_dir():
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("MODELSCOPE_OFFLINE", "1")
        owned = await asyncio.create_subprocess_exec(
            sys.executable, "-u", str(ROOT / "server/asr_server.py"), cwd=ROOT, env=env,
        )
    try:
        while not stopped.is_set() and not await asyncio.to_thread(health, relay.port):
            if owned is None or owned.returncode is not None:
                raise SystemExit("本机转录服务启动失败。")
            await asyncio.sleep(0.5)
        if stopped.is_set():
            return

        async def monitor():
            failures = 0
            while not stopped.is_set():
                await asyncio.sleep(4)
                if owned:
                    if owned.returncode is not None:
                        stopped.set()
                elif await asyncio.to_thread(health, relay.port):
                    failures = 0
                else:
                    failures += 1
                    if failures >= 3:
                        stopped.set()

        watch = asyncio.create_task(monitor())
        try:
            retry = 2
            while not stopped.is_set():
                try:
                    await tunnel(relay, profile, stopped)
                except (OSError, RuntimeError, subprocess.TimeoutExpired):
                    if not stopped.is_set():
                        print("跨网连接尚未就绪，正在重试。", flush=True)
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(stopped.wait(), retry)
                        retry = min(60, retry * 2)
                        relay = Relay(config)
        finally:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
    finally:
        await terminate(owned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["setup", "start", "attach"])
    args = parser.parse_args()
    os.umask(0o077)
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (HOME / "relay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("自动配对已经在运行，请保留原窗口。")
        if args.mode == "setup":
            setup()
        else:
            asyncio.run(run(args.mode == "attach"))


if __name__ == "__main__":
    main()
