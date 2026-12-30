import base64
import hashlib
import hmac
import json
from pathlib import Path
import plistlib
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import install_paired_iphone as installer  # noqa: E402
from scripts import update_iphone as updater  # noqa: E402

if sys.platform == "darwin":
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from scripts import paired_access as remote


@unittest.skipUnless(sys.platform == "darwin", "macOS remote gateway")
class GatewayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.config = {"port": 14514, "token": "long-lived-local-token"}
        self.relay = remote.Relay(self.config, self.home)
        self.relay.folders = (self.home,)
        self.relay.host = "demo.trycloudflare.com"

    def test_server_checks_host_transport_auth_and_path(self):
        connection = SimpleNamespace(respond=lambda status, body: status)
        headers = {"Host": self.relay.host, "Upgrade": "websocket", "X-Forwarded-Proto": "https",
                   "Authorization": "Bearer " + self.relay.token}
        request = SimpleNamespace(path="/ws", headers=headers)
        self.assertIsNone(self.relay.authorize(connection, request))
        self.relay.clients = 5
        self.assertEqual(self.relay.authorize(connection, request), 503)
        self.relay.clients = 0
        for field, wrong in [("Host", "evil.test"), ("Upgrade", "http"), ("X-Forwarded-Proto", "http"),
                             ("Authorization", "Bearer " + self.config["token"]), ("Authorization", "")]:
            with patch.dict(headers, {field: wrong}):
                self.assertEqual(self.relay.authorize(connection, request), 404)
        for request.path in ["/health", "/", "/ws?token=secret"]:
            self.assertEqual(self.relay.authorize(connection, request), 404)

    def test_restart_resumes_only_paired_lectures(self):
        frame = {"protocol_version": 2, "channels": 1, "sample_rate": 16000, "lecture_id": "linked"}
        self.assertFalse(self.relay.accepts_start(dict(frame, protocol_version=1)))
        (self.home / "old.wav").touch()
        self.assertFalse(self.relay.accepts_start(dict(frame, lecture_id="old")))
        self.assertTrue(self.relay.accepts_start(frame))
        (self.home / "linked.wav").touch()
        next_relay = remote.Relay(self.config, self.home)
        next_relay.folders = self.relay.folders
        self.assertTrue(next_relay.accepts_start(frame))
        self.assertNotEqual(next_relay.token, self.relay.token)
        self.assertNotEqual(next_relay.proof, self.relay.proof)
        marker = next_relay.sessions / hashlib.sha256(b"linked").hexdigest()
        marker.unlink()
        marker.symlink_to(self.home / "linked.wav")
        self.assertFalse(next_relay.accepts_start(frame))

    def test_sealed_record_does_not_include_local_token(self):
        key = AESGCM.generate_key(bit_length=256)
        ident = "0" * 32
        profile = {"serverURL": remote.DIRECTORY + ident, "accessToken": base64.b64encode(key).decode()}
        with patch.object(remote, "CURRENT", self.home / "current.json"), patch.object(remote, "publish") as publish:
            remote.asyncio.run(self.relay.register(profile, 9090, SimpleNamespace(pid=1234)))
        sealed, destination = publish.call_args.args
        self.assertEqual(destination, ident)
        self.assertNotIn(self.relay.token, sealed)
        raw = base64.b64decode(sealed)
        payload = AESGCM(key).decrypt(raw[:12], raw[12:], remote.LABEL)
        self.assertNotIn(self.config["token"].encode(), payload)
        self.assertEqual(json.loads(payload)["token"], self.relay.token)
        with self.assertRaises(InvalidTag):
            AESGCM(key).decrypt(raw[:12], raw[12:], b"other app")

    def test_public_probe_only_sends_fresh_challenge_and_checks_identity(self):
        probe = AsyncMock()
        nonce = "d" * 64
        right = base64.b64encode(hmac.digest(self.relay.proof, nonce.encode(), "sha256")).decode()
        probe.recv.side_effect = [right, "wrong", b"not-text", OSError("DNS pending")]
        with patch.object(remote, "connect") as dial, patch.object(remote.secrets, "token_hex", return_value=nonce):
            dial.return_value.__aenter__.return_value = probe
            for expected in (True, False, False, False):
                self.assertIs(remote.asyncio.run(self.relay.public_ready(None)), expected)
            self.assertEqual(dial.call_args.args[0], f"wss://{self.relay.host}/ws")
            self.assertEqual(dial.call_args.kwargs["additional_headers"]["Authorization"],
                             "Bearer " + self.relay.token)
        self.assertEqual([call.args for call in probe.send.await_args_list], [(nonce,)] * 4)
        self.assertFalse(self.relay.sessions.exists() and any(self.relay.sessions.iterdir()))

    def test_delayed_dns_reuses_published_address_and_waits_to_announce_success(self):
        attempts = AsyncMock(side_effect=[False] * 6 + [True])
        with patch.object(self.relay, "public_ready", attempts), patch.object(remote, "publish") as publish, \
                patch.object(remote.asyncio, "sleep", AsyncMock()) as sleep, patch("builtins.print") as output:
            remote.asyncio.run(self.relay.confirm_access(None))
        publish.assert_not_called()
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [5, 10, 20, 40, 60, 60])
        self.assertEqual(output.call_count, 2)
        self.assertNotIn("已就绪", output.call_args_list[0].args[0])
        self.assertIn("已就绪", output.call_args.args[0])

    def test_history_scope_cannot_register_markers_or_switch_to_capture(self):
        history = {"type": "history", "op": "list", "protocol_version": 2}
        start = {"type": "start", "lecture_id": "other", "protocol_version": 2,
                 "channels": 1, "sample_rate": 16000}
        self.assertIn("scope=paired", self.relay.local)
        phone, local = AsyncMock(), AsyncMock()
        phone.__aiter__.return_value = list(map(json.dumps, (history, history, start)))
        remote.asyncio.run(self.relay.to_local(phone, local))
        self.assertEqual(local.send.await_count, 2)
        phone.close.assert_awaited_once()
        self.assertEqual(list(self.relay.sessions.iterdir()), [])

    def test_capture_cannot_become_a_history_connection(self):
        phone, local = AsyncMock(), AsyncMock()
        phone.__aiter__.return_value = [
            json.dumps({"type": "start", "protocol_version": 2, "lecture_id": "linked",
                        "channels": 1, "sample_rate": 16000}),
            b"ASR2" + bytes(20),
            json.dumps({"type": "history", "op": "read", "protocol_version": 2, "lecture_id": "other"}),
        ]
        remote.asyncio.run(self.relay.to_local(phone, local))
        self.assertEqual(local.send.await_count, 2)
        phone.close.assert_awaited_once()


@unittest.skipUnless(sys.platform == "darwin", "macOS remote gateway")
class GatewayWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_simultaneous_legacy_phone_recording_and_scoped_history(self):
        if __package__:
            from .history_fixture import asr, seed, HistoryStore
        else:
            from history_fixture import asr, seed, HistoryStore
        home = Path(self.enterContext(TemporaryDirectory()))
        folder = home / "recordings"
        folder.mkdir()
        seed(folder)
        self.enterContext(patch.object(asr, "RECORDINGS", folder))
        self.enterContext(patch.object(asr, "CONFIG_PATH", folder / "no-config.json"))
        config = {"model": "test", "token": "loopback-fixture-only"}
        with patch.object(asr, "StreamingRecognizer"), patch.object(asr, "create_corrector"):
            app = asr.AsrServer(config)
        app.history = HistoryStore(folder, paired_sessions=home / "sessions")
        base = await self.enterAsyncContext(serve(app.handle, "127.0.0.1", 0))
        relay = remote.Relay({**config, "port": base.sockets[0].getsockname()[1]}, home)
        relay.folders = (folder,)
        relay.host = "127.0.0.1"
        public = await self.enterAsyncContext(serve(relay.handle, "127.0.0.1", 0, process_request=relay.authorize))
        endpoint = f"ws://127.0.0.1:{public.sockets[0].getsockname()[1]}/ws"
        headers = {"Authorization": "Bearer " + relay.token, "X-Forwarded-Proto": "https"}
        marker = relay.sessions / hashlib.sha256(b"lec_gear").hexdigest()
        marker.touch()

        async def phone():
            ws = await self.enterAsyncContext(connect(endpoint, additional_headers=headers, close_timeout=1))
            nonce = "f" * 64
            await ws.send(nonce)
            self.assertEqual(base64.b64decode(await ws.recv()), hmac.digest(relay.proof, nonce.encode(), "sha256"))
            return ws

        async def ask(ws, op, **extra):
            await ws.send(json.dumps(dict(type="history", protocol_version=2, op=op, **extra)))
            result = await remote.asyncio.wait_for(ws.recv(), timeout=3)
            return result if isinstance(result, bytes) else json.loads(result)

        recorder, browser, audio = await phone(), await phone(), await phone()
        start = dict(type="start", protocol_version=2, lecture_id="lec_recording", sample_rate=16000, channels=1)
        await recorder.send(json.dumps(start))
        self.assertEqual(json.loads(await recorder.recv())["type"], "ready")
        self.assertEqual((await ask(browser, "list", filter="starred"))["total"], 1)
        for op in ("read", "edit", "update", "audio"):
            denied = await ask(browser, op, lecture_id="lec_health", scope="all")
            self.assertEqual(denied["code"], "not_found")
        row = (await ask(browser, "read", lecture_id="lec_gear"))["item"]
        changed = await ask(browser, "update", lecture_id="lec_gear", revision=row["revision"], changes={"note": "复习"})
        self.assertEqual(changed["note"], "复习")
        args = dict(lecture_id="lec_gear", revision=changed["item"]["revision"], start_sample=1, samples=100)
        clip = await ask(audio, "audio", **args)
        self.assertEqual(clip[44:], (folder / "lec_gear.wav").read_bytes()[46:246])
        self.assertEqual((app.clients, app.history_clients), (1, 2))
        marker.unlink()
        self.assertEqual((await ask(audio, "audio", **args))["code"], "not_found")
        self.assertEqual((await ask(browser, "list", filter="starred"))["total"], 0)
        await browser.send(json.dumps(start))
        with self.assertRaises(ConnectionClosed) as closed:
            await browser.recv()
        self.assertEqual(closed.exception.rcvd.code, 1008)
        # Opting in to saved history cannot confer ownership of a local
        # recording, even over a separate recording connection.
        app.history = HistoryStore(folder, paired_sessions=relay.sessions, share_saved=True)
        shared = await phone()
        markers = set(relay.sessions.iterdir())
        detail = await ask(shared, "read", lecture_id="lec_health")
        self.assertFalse(detail["item"]["can_organize"])
        revision = detail["item"]["revision"]
        shared_clip = await ask(shared, "audio", lecture_id="lec_health", revision=revision,
                                start_sample=1, samples=100)
        self.assertEqual(shared_clip[44:], (folder / "lec_health.wav").read_bytes()[46:246])
        for op in ("update", "edit"):
            denied = await ask(shared, op, lecture_id="lec_health", revision=revision)
            self.assertEqual(denied["code"], "read_only")
        fresh = await phone()
        await fresh.send(json.dumps(dict(start, lecture_id="lec_health")))
        with self.assertRaises(ConnectionClosed) as closed:
            await fresh.recv()
        self.assertEqual(closed.exception.rcvd.code, 1008)
        self.assertEqual(set(relay.sessions.iterdir()), markers)
        await recorder.send(json.dumps({"type": "sync_request"}))
        self.assertEqual(json.loads(await recorder.recv())["type"], "doc_snapshot")


class InstallTests(unittest.TestCase):
    def test_launch_flags_must_precede_app_arguments(self):
        proc = SimpleNamespace(returncode=0, stdout='{"result":{"processIdentifier":12}}')
        with patch.object(installer.subprocess, "run", return_value=proc) as run:
            self.assertEqual(installer.device("phone", "process", "launch", "test.id", timeout=30),
                             {"processIdentifier": 12})
        self.assertEqual(run.call_args.args[0],
                         ["xcrun", "devicectl", "device", "process", "launch", "--device", "phone",
                          "--timeout", "30", "--quiet", "--json-output", "-", "test.id"])

    def test_wait_for_old_process_and_unlock(self):
        details = {"connectionProperties": {"tunnelState": "connected"}}
        with patch.object(installer, "device", side_effect=[details, {"locked": True}]):
            self.assertIn("解锁", installer.ready("phone"))
        running = {"runningProcesses": [{"executable": "/ClassroomASR.app/ClassroomASR"}]}
        with patch.object(installer, "device", side_effect=[details, {}, running]):
            self.assertIn("保存", installer.ready("phone"))
        with patch.object(installer, "device", side_effect=[details, {}, {"runningProcesses": []}]):
            self.assertIsNone(installer.ready("phone"))

    def test_no_key_transfer_when_build_is_unconfirmed(self):
        with patch.object(installer, "device", return_value={"apps": []}) as call:
            with self.assertRaises(SystemExit):
                installer.install("phone", Path("test.app"), "test.id", "1.0")
            self.assertEqual(call.call_count, 2)

    def test_confirm_import_after_first_launch(self):
        observed = Mock(side_effect=[{}, {"apps": [{"bundleIdentifier": "test.id", "version": "1.0"}]}, {},
                                     {"files": ["ClassroomASR-pairing.json"]}, {}, {"files": ["Preferences"]}])
        with patch.object(installer, "device", observed), patch.object(installer.time, "sleep"):
            installer.install("phone", Path("test.app"), "test.id", "1.0")
        self.assertEqual(observed.call_count, 6)


class UpdateTests(unittest.TestCase):
    def test_chooses_one_trusted_wired_phone_only(self):
        def row(transport="wired", kind="iPhone", paired="paired"):
            return dict(hardwareProperties=dict(udid="my-phone", deviceType=kind, platform="iOS"),
                        connectionProperties=dict(transportType=transport, pairingState=paired))
        with patch.object(updater.subprocess, "run") as run:
            others = [row("sameMachine"), row("wireless"), row(kind="iPad"), row(paired="unpaired")]
            for phones in ([], [row()], [row(), row()]):
                run.return_value.stdout = json.dumps(dict(result=dict(devices=others + phones)))
                if len(phones) == 1:
                    self.assertEqual(updater.wired_phone(), "my-phone")
                else:
                    with self.assertRaises(SystemExit):
                        updater.wired_phone()

    def setup_build(self, *, version="1.3.1", build="6", developer=True, phones=("phone", "phone")):
        folder = Path(self.enterContext(TemporaryDirectory()))
        (folder / "Info.plist").write_bytes(plistlib.dumps(dict(CFBundleVersion="8")))
        self.enterContext(patch.object(updater, "wired_phone", side_effect=phones))
        self.enterContext(patch.object(updater, "build_app", return_value=folder))
        self.enterContext(patch.object(installer, "check_build", return_value=("app-id", "1.4.0")))
        self.ready = self.enterContext(patch.object(installer, "ready", return_value=None))
        existing = dict(bundleIdentifier="app-id", version=version, bundleVersion=build, builtByDeveloper=developer)
        upgraded = dict(existing, version="1.4.0", bundleVersion="8")
        self.device = self.enterContext(patch.object(installer, "device",
                                                     side_effect=[{"apps": [existing]}, {}, {"apps": [upgraded]}]))

    def test_renew_same_version_in_place_without_credential_copy_or_termination(self):
        self.setup_build(version="1.4", build="8")
        updater.update()
        self.assertEqual([c.args[1:3] for c in self.device.call_args_list],
                         [("info", "apps"), ("install", "app"), ("info", "apps")])
        self.assertEqual(self.ready.call_count, 2)

    def test_check_is_read_only(self):
        self.setup_build()
        updater.update(True)
        self.assertEqual(self.device.call_count, 1)
        self.assertEqual(self.device.call_args.args[1:3], ("info", "apps"))

    def test_prevents_downgrade_and_overwriting_store_app(self):
        for options in ({"version": "1.10.0"}, {"version": "1.4.0", "build": "12"}, {"developer": False},
                        {"build": "bad"}, {"phones": ("phone", "different")}):
            with self.subTest(**options):
                self.setup_build(**options)
                with self.assertRaises(SystemExit):
                    updater.update()
                self.assertEqual(self.device.call_count, 1)

    def test_no_install_if_recording_starts_during_build(self):
        self.setup_build()
        self.ready.side_effect = [None, "正在运行"]
        with self.assertRaisesRegex(SystemExit, "运行"):
            updater.update()
        self.assertEqual(self.device.call_count, 1)
