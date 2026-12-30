"""Private, loopback-only history browser. Never starts an ASR model or tunnel."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import urlencode
import webbrowser

if __package__:
    from .history import AUDIO_LIMIT, MAX_FRAME, HistoryError, HistoryStore, error_json
    from .storage import _wav_header
else:
    from history import AUDIO_LIMIT, MAX_FRAME, HistoryError, HistoryStore, error_json
    from storage import _wav_header

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/desk.css": ("desk.css", "text/css; charset=utf-8"),
    "/desk.js": ("desk.js", "text/javascript; charset=utf-8"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
}
MAX_BODY = 256 * 1024


def recordings(root: Path = ROOT) -> tuple[Path, Path]:
    standard, local = root / "recordings", root / "recordings-local"
    return (local, standard) if standard.is_dir() and not os.access(standard, os.W_OK) else (standard, local)


class Source:
    """Only the current ASR server may commit edits. Local fallback is read-only."""

    def __init__(self, folder: Path, fallback: Path | None = None, config: Path | None = None):
        self.store = HistoryStore(folder, fallback=fallback, writable=False)
        self.config = config
        self._checked = 0.0
        self._target = None
        self._lock = threading.Lock()

    def _detect(self):
        if self.config is None:
            return None
        with self._lock:
            now = time.monotonic()
            if self._checked and now - self._checked < 3:
                return self._target
            self._checked, self._target = now, None
            try:
                config = json.loads(self.config.read_text("utf-8"))
                token, port = config["token"], int(config["port"])
                if (not isinstance(token, str) or not token or not 1 <= port <= 65535
                        or config.get("history_enabled", True) is not True):
                    return None
                # Don't consult OS proxy settings or follow redirects. The
                # browser never supplies the host, port or ASR credential.
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
                try:
                    connection.request("GET", "/health")
                    response = connection.getresponse()
                    if response.status != 200:
                        return None
                    state = json.loads(response.read(4096))
                finally:
                    connection.close()
                if state.get("status") == "ok" and state.get("history_version") == 1:
                    self._target = f"ws://127.0.0.1:{port}/ws?" + urlencode({"token": token})
            except (OSError, KeyError, TypeError, ValueError, AttributeError, http.client.HTTPException):
                return None
            return self._target

    def request(self, raw: dict) -> dict:
        op = raw.get("op")
        if op not in ("list", "read", "update", "edit"):
            return json.loads(error_json("invalid", "不支持的操作"))
        request = {**raw, "type": "history", "protocol_version": 2}
        target = self._detect()
        if target:
            try:
                from websockets.sync.client import connect
                with connect(target, max_size=MAX_FRAME, open_timeout=3, close_timeout=1, compression=None) as ws:
                    ws.send(json.dumps(request, ensure_ascii=False))
                    payload = ws.recv(timeout=12)
                answer = json.loads(payload)
                if answer.get("type") == "history" and answer.get("op") == op:
                    return {**answer, "desktop_mode": "connected"}
                if answer.get("type") == "error":
                    return answer
            except Exception:
                # No connection details or URIs containing credentials in logs.
                with self._lock:
                    self._target = None
            if op in ("update", "edit"):
                return json.loads(error_json("unknown", "没有收到保存确认，请先刷新查看电脑上的版本。"))
        if op in ("update", "edit"):
            return json.loads(error_json("read_only", "当前为本机只读模式，请连接新版转录服务后再保存。"))
        return {**json.loads(self.store.reply(request)), "desktop_mode": "local"}


@dataclass(frozen=True)
class AudioTicket:
    ident: str
    revision: str
    samples: int
    expires: float


def interval(value: str | None, size: int) -> tuple[int, int]:
    """Return a single half-open byte range, including suffix ranges on Safari."""
    if not value:
        return 0, size
    match = re.fullmatch(r"bytes=([0-9]{0,15})-([0-9]{0,15})", value.strip())
    if not match or not any(match.groups()):
        raise ValueError("bad range")
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(size, int(last) + 1) if last else size
    else:
        start, end = max(0, size - int(last)), size
    if not 0 <= start < end <= size:
        raise ValueError("outside file")
    return start, end


def stream_range(store: HistoryStore, ticket: AudioTicket, start: int, end: int):
    """No more than 30 seconds of PCM in memory, even for whole-course exports."""
    offset = max(0, start - 44)
    finish = max(0, end - 44)
    position = offset // 2
    header = _wav_header(ticket.samples * 2)[start:min(end, 44)]
    # Even a header-only probe must validate the current revision.
    while True:
        count = max(1, min(AUDIO_LIMIT, (finish + 1) // 2 - position))
        wav = store.handle(dict(type="history", protocol_version=2, op="audio", lecture_id=ticket.ident,
                                revision=ticket.revision, start_sample=position, samples=count))
        if not isinstance(wav, bytes) or len(wav) != count * 2 + 44:
            raise ValueError("unexpected audio length")
        lo = 44 + max(0, offset - 2 * position)
        hi = 44 + min(2 * count, finish - 2 * position)
        yield header + wav[lo:hi]
        header = b""
        position += count
        if 2 * position >= finish:
            break


class DesktopServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, source: Source):
        super().__init__(("127.0.0.1", 0), Handler)
        self.source = source
        self.host = "127.0.0.1:" + str(self.server_port)
        self.origin = "http://" + self.host
        self.key = secrets.token_urlsafe(32)
        self._media: OrderedDict[str, AudioTicket] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def url(self):
        # A fragment isn't sent in HTTP requests, referrers or access logs.
        return self.origin + "/#" + self.key

    def media(self, item: dict):
        key = secrets.token_urlsafe(24)
        ticket = AudioTicket(item["lecture_id"], item["revision"], item["audio_samples"], time.monotonic() + 21600)
        with self._lock:
            if len(self._media) >= 64:
                self._media.popitem(last=False)
            self._media[key] = ticket
        return "/audio/" + key

    def ticket(self, path: str) -> AudioTicket | None:
        with self._lock:
            value = self._media.get(path[7:])
            return value if value is not None and value.expires > time.monotonic() else None

    def handle_error(self, request, client_address):
        # Includes abandoned ranges when seeking. Never dump request URLs.
        return


class Handler(BaseHTTPRequestHandler):
    server: DesktopServer
    server_version = "Classroom"
    sys_version = ""
    timeout = 15

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        super().end_headers()

    def _allowed(self):
        return (self.headers.get_all("Host") == [self.server.host]
                and self.headers.get("Origin", self.server.origin) == self.server.origin
                and self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin"))

    def _respond(self, code=404, data=b"", mime="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD" and data:
            self.wfile.write(data)

    def do_POST(self):
        auth = self.headers.get("Authorization", "").encode("latin-1")
        if (not self._allowed() or self.path != "/api" or self.headers.get("Origin") != self.server.origin
                or not secrets.compare_digest(auth, ("Bearer " + self.server.key).encode())):
            return self._respond(403)
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            return self._respond(415)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                return self._respond(413)
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                return self._respond(400)
            answer = self.server.source.request(request)
            item = answer.get("item")
            if isinstance(item, dict) and item.get("audio_samples", 0) > 0:
                answer["media"] = self.server.media(item)
            body = json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode()
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError, OverflowError):
            return self._respond(400)
        self._respond(200, body, "application/json; charset=utf-8")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._allowed():
            return self._respond(403)
        if self.path in ASSETS:
            filename, content_type = ASSETS[self.path]
            return self._respond(200, (ROOT / "desktop" / filename).read_bytes(), content_type)
        if not self.path.startswith("/audio/"):
            return self._respond()
        ticket = self.server.ticket(self.path)
        if ticket is None:
            return self._respond()
        size = ticket.samples * 2 + 44
        requested = self.headers.get("Range")
        try:
            start, end = interval(requested, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        chunks = stream_range(self.server.source.store, ticket, start, end)
        try:
            first = next(chunks)
        except (HistoryError, OSError, ValueError, StopIteration):
            return self._respond(409)
        self.send_response(206 if requested else 200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(end - start))
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(first)
            for part in chunks:
                self.wfile.write(part)
        except (HistoryError, ValueError, OSError):
            self.close_connection = True


def main():
    parser = argparse.ArgumentParser(description="在本机浏览已保存的课堂录音和文稿。")
    parser.add_argument("--read-only", action="store_true", help="只读本地文件，不连接转录服务")
    parser.add_argument("--no-browser", action="store_true", help="只打印本机入口")
    args = parser.parse_args()
    config = None if args.read_only else ROOT.parent / "config.json"
    with DesktopServer(Source(*recordings(), config=config)) as server:
        print("历史会话仅在这台电脑上可用。请勿转发本机入口。按 Ctrl+C 关闭历史窗口服务。")
        if args.no_browser or not webbrowser.open(server.url):
            print(server.url, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
