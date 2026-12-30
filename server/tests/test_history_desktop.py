"""Exercise the real loopback HTTP boundary and byte-accurate media seeking."""
import http.client
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import history_desktop as desktop  # noqa: E402
from history import HistoryStore  # noqa: E402
if __package__:
    from .history_fixture import seed
else:
    from history_fixture import seed


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        seed(self.root)
        self.wav = (self.root / "lec_gear.wav").read_bytes()
        self.server = desktop.DesktopServer(desktop.Source(self.root))
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.server.shutdown)

    def send(self, path, *, payload=None, headers=None, method=None):
        client = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        defaults = {}
        if payload is not None:
            defaults = {"Content-Type": "application/json", "Origin": self.server.origin,
                        "Authorization": "Bearer " + self.server.key}
        try:
            client.request(method or ("GET" if payload is None else "POST"), path,
                           json.dumps(payload) if payload is not None else None, {**defaults, **(headers or {})})
            reply = client.getresponse()
            return reply.status, reply.headers, reply.read()
        finally:
            client.close()

    def request(self, op, **fields):
        status, headers, body = self.send("/api", payload=dict(op=op, **fields))
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        return json.loads(body)

    def test_host_origin_and_ephemeral_authorization(self):
        self.assertEqual(urlsplit(self.server.url).fragment, self.server.key)
        for field, value in [("Host", "example.com"), ("Origin", "http://localhost"), ("Origin", "null"),
                             ("Sec-Fetch-Site", "cross-site"), ("Authorization", "Bearer bad")]:
            status, _, body = self.send("/api", payload={"op": "list"}, headers={field: value})
            self.assertEqual((status, body), (403, b""))
        self.assertEqual(self.send("/api", payload={"op": "list"}, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.send("/api", payload=[1, 2])[0], 400)
        self.assertEqual(self.send("/api", payload={"value": "x" * desktop.MAX_BODY})[0], 413)
        self.assertEqual(self.request("start", type="start")["code"], "invalid")
        self.assertEqual(self.request("list")["total"], 4)

    def test_no_directory_or_configuration_access(self):
        for path in ("/config.json", "/../config.json", "/audio/lec_gear", "/api", "/lec_gear.txt", "/desk.js?a"):
            self.assertEqual(self.send(path)[0], 404)
        for path in desktop.ASSETS:
            code, headers, data = self.send(path)
            self.assertEqual(code, 200)
            self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
            self.assertIn("no-store", headers["Cache-Control"])
            self.assertNotIn(self.server.key.encode(), data)
            self.assertNotIn("机械设计基础".encode(), data)

    def test_no_service_is_read_only_even_with_write_request(self):
        result = self.request("read", lecture_id="lec_gear")
        self.assertEqual(result["desktop_mode"], "local")
        self.assertFalse(result["item"]["can_edit"])
        self.assertFalse(result["item"]["can_organize"])
        for op in ("update", "edit"):
            failure = self.request(op, lecture_id="lec_gear", revision=result["item"]["revision"],
                                   text="changed", changes={"trashed": True})
            self.assertEqual(failure["code"], "read_only")
        self.assertEqual(self.request("list")["total"], 4)

    def test_head_ranges_whole_audio_and_invalid_ranges(self):
        media = self.request("read", lecture_id="lec_gear")["media"]
        self.assertNotIn("lec_gear", media)
        code, headers, data = self.send(media, method="HEAD")
        self.assertEqual((code, headers["Accept-Ranges"], headers["Content-Type"], data), (200, "bytes", "audio/wav", b""))
        self.assertEqual(int(headers["Content-Length"]), len(self.wav))
        self.assertEqual(self.send(media)[2], self.wav)
        for key in ("bytes=-0", "bytes=33-12", "bytes=1-2,4-5", "bytes=999999999-", "bytes=-", "abc"):
            code, headers, data = self.send(media, headers={"Range": key})
            self.assertEqual((code, headers["Content-Range"], data), (416, f"bytes */{len(self.wav)}", b""))
        for key, wanted in [("bytes=0-1", self.wav[:2]), ("bytes=44-", self.wav[44:]),
                            ("bytes=-15", self.wav[-15:]), ("bytes=37-71", self.wav[37:72]),
                            ("bytes=1-99999999", self.wav[1:]), ("bytes=50-50", self.wav[50:51])]:
            code, headers, data = self.send(media, headers={"Range": key})
            self.assertEqual(code, 206)
            self.assertEqual(int(headers["Content-Length"]), len(wanted))
            self.assertEqual(data, wanted)
        self.assertEqual(self.send(media, headers={"Sec-Fetch-Site": "cross-site"})[0], 403)

    def test_random_odd_byte_offsets_and_multi_chunk_stream(self):
        # Distinct samples catch PCM phase errors that silence would hide.
        pcm = random.Random(259).randbytes(2_000_000)
        self.wav = desktop._wav_header(len(pcm)) + pcm
        (self.root / "lec_gear.wav").write_bytes(self.wav)
        media = self.request("read", lecture_id="lec_gear")["media"]
        ticket = self.server.ticket(media)
        rng = random.Random(47)
        for lo, hi in [(0, len(self.wav)), (43, 44), (45, len(self.wav) - 3), (39, 49),
                       (len(self.wav) - 1, len(self.wav))] + [
                            tuple(sorted(rng.sample(range(len(self.wav)), 2))) for _ in range(28)]:
            chunks = desktop.stream_range(self.server.source.store, ticket, lo, hi)
            self.assertEqual(b"".join(chunks), self.wav[lo:hi])

    def test_stale_media_tickets_are_rejected(self):
        result = self.request("read", lecture_id="lec_gear")
        HistoryStore(self.root).handle(dict(type="history", protocol_version=2, op="update", lecture_id="lec_gear",
                                            revision=result["item"]["revision"], changes={"title": "Changed"}))
        self.assertEqual(self.send(result["media"])[0], 409)
        fresh = self.request("read", lecture_id="lec_gear")["media"]
        self.assertEqual(self.send(fresh)[2], self.wav)

    def test_writes_are_proxied_to_real_v2_server_and_credentials_stay_local(self):
        folder = self.root / "server"
        proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("history_fixture.py")), str(folder)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if (folder / "port").is_file() and (folder / "port").stat().st_size:
                    break
                time.sleep(.05)
            port = int((folder / "port").read_text())
            config = self.root / "local.json"
            private = dict(token="library-test-only", port=port, host="ignored.example.invalid")
            config.write_text(json.dumps(private))
            self.server.source = desktop.Source(folder, config=config)
            result = self.request("read", lecture_id="lec_gear")
            self.assertEqual(result["desktop_mode"], "connected")
            self.assertNotIn(private["token"], json.dumps(result))
            self.assertTrue(result["item"]["can_edit"])
            version = result["item"]["revision"]
            saved = self.request("edit", lecture_id="lec_gear", revision=version,
                                 segment_id="seg_0002", text="校订后")
            self.assertEqual(saved["segments"][1]["text"], "校订后")
            self.assertEqual(self.send(saved["media"])[2], self.wav)
            self.assertEqual(self.request("update", lecture_id="lec_gear", revision=version,
                                          changes={"starred": False})["code"], "stale")
            self.assertIn("校订后", (folder / "lec_gear.txt").read_text(encoding="utf-8"))
            config.write_text(json.dumps({**private, "history_enabled": False}))
            self.assertEqual(desktop.Source(folder, config=config).request({"op": "list"})["desktop_mode"], "local")
        finally:
            proc.terminate()
            proc.wait(timeout=5)
