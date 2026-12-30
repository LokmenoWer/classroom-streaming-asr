import asyncio
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asr_server as asr  # noqa: E402
from document import DocSegment, LectureDocument  # noqa: E402
import history  # noqa: E402
from storage import atomic_write_json  # noqa: E402

PCM = struct.pack("<2000h", *range(2000)) * 16


def fixture(path, ident="lec_old", *, failed=True, state="saved", when=1_750_000_000_000):
    doc = LectureDocument(ident)
    doc.segments = [
        DocSegment("first", "齿轮 ⚙️\n", state="finalized", sample_end=16000),
        DocSegment("second", "", state="suspect", sample_start=16000, sample_end=24000, failed=failed),
        DocSegment("third", "压力角 Alpha。", state="finalized", sample_start=24000, sample_end=32000),
    ]
    doc._record_version_snapshot()
    data = dict(lecture_id=ident, protocol_version=2, state=state, document=doc.to_dict(),
                created_at_ms=when, acked_audio_samples=32000, processed_samples=32000,
                final_complete=not failed, final_issues=["failed_segments:1", "uncovered_audio:8000"] if failed else [],
                failed_segments=["second"] if failed else [])
    atomic_write_json(path / (ident + ".state.json"), data)
    (path / (ident + ".txt")).write_text(doc.rendered_text(), encoding="utf-8")
    (path / (ident + ".wav")).write_bytes(history._wav_header(len(PCM)) + PCM)
    return data


def command(op, ident=None, **fields):
    result = dict(type="history", protocol_version=2, op=op, **fields)
    if ident is not None:
        result["lecture_id"] = ident
    return result


def file_snapshot(folder):
    return {f.name: (f.stat().st_mtime_ns, f.read_bytes()) for f in folder.iterdir() if f.is_file()}


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.markers = self.folder / "markers"
        self.markers.mkdir()
        self.store = history.HistoryStore(self.folder, paired_sessions=self.markers)
        self.raw = fixture(self.folder)

    def marker(self, ident):
        marker = self.markers / hashlib.sha256(ident.encode()).hexdigest()
        marker.touch()
        return marker

    def call(self, op, ident="lec_old", **kwargs):
        return self.store.handle(command(op, ident, **kwargs))

    def change(self, op, **kwargs):
        revision = self.call("read")["item"]["revision"]
        return self.call(op, revision=revision, **kwargs)

    def test_list_search_page_with_ties_and_concurrent_saves(self):
        before = file_snapshot(self.folder)
        first = self.call("list")
        self.assertEqual(file_snapshot(self.folder), before)
        self.assertFalse(self.store.meta.exists())
        self.assertFalse(first["items"][0]["complete"])
        self.assertEqual(first["items"][0]["audio_samples"], 32000)
        self.assertEqual(first["items"][0]["char_count"], len("齿轮 ⚙️\n压力角 Alpha。"))
        self.assertNotIn("document", str(first))
        self.assertEqual(self.call("list", query="alpha")["total"], 1)
        self.assertEqual(self.call("list", query="无结果")["total"], 0)
        self.assertEqual(self.call("list", filter="incomplete")["total"], 1)
        for name in ("b", "c", "d"):
            fixture(self.folder, name, failed=False)
        page = self.call("list", limit=2)
        self.assertEqual([i["lecture_id"] for i in page["items"]], ["lec_old", "d"])
        fixture(self.folder, "new", when=self.raw["created_at_ms"] + 1)
        page2 = self.call("list", limit=2, cursor=page["next_cursor"])
        self.assertEqual([i["lecture_id"] for i in page2["items"]], ["c", "b"])
        self.assertEqual(page2["next_cursor"], "")
        self.assertEqual(self.call("list")["items"][0]["lecture_id"], "new")

    def test_real_file_changes_invalidate_index_even_without_version_bump(self):
        initial = self.call("list")["items"][0]
        self.raw["document"]["segments"][2]["text"] = "前一版漏掉的字。"
        atomic_write_json(self.folder / "lec_old.state.json", self.raw)
        updated = self.call("list", query="漏掉")["items"][0]
        self.assertNotEqual(initial["revision"], updated["revision"])
        self.assertIn("漏掉", self.call("read")["segments"][2]["text"])

    def test_automatic_pairing_respects_scope_per_request_including_after_cache(self):
        fixture(self.folder, "local")
        marker = self.marker("lec_old")
        visible = self.store.handle(command("list", scope="all"), paired=True)
        self.assertEqual(visible["total"], 1)
        self.assertEqual(visible["items"][0]["lecture_id"], "lec_old")
        self.assertEqual(self.store.handle(command("list"))["total"], 2)
        for name in ("local", "missing"):
            for op in ("read", "edit", "audio", "update"):
                res = self.store.reply(command(op, name), paired=True)
                self.assertEqual(json.loads(res)["code"], "not_found")
        marker.unlink()
        self.assertEqual(self.store.handle(command("list"), paired=True)["total"], 0)
        self.assertEqual(json.loads(self.store.reply(command("read", "lec_old"), paired=True))["code"],
                         "not_found")

    def test_shared_recordings_are_read_only_without_changing_cached_owner_permissions(self):
        self.store = history.HistoryStore(self.folder, paired_sessions=self.markers, share_saved=True)
        rev = self.change("update", changes={"note": "速记", "starred": True})["item"]["revision"]
        before = file_snapshot(self.folder), file_snapshot(self.store.meta)
        req = command("list", query="速记", filter="starred")
        self.assertTrue(self.store.handle(req)["items"][0]["can_edit"])
        item = self.store.handle(req, paired=True)["items"][0]
        self.assertFalse(item["can_edit"])
        self.assertFalse(item["can_organize"])
        read = command("read", "lec_old")
        self.assertEqual(self.store.handle(read, paired=True)["item"], item)
        clip = command("audio", "lec_old", revision=rev, start_sample=16, samples=20)
        self.assertEqual(self.store.handle(clip, paired=True)[44:], PCM[32:72])
        for write in [command("edit", "lec_old", revision=rev, segment_id="first", text="篡改"),
                      command("update", "lec_old", revision=rev, changes={"trashed": True}),
                      command("update", "lec_old", revision=rev, changes={"note": "修改"})]:
            self.assertEqual(json.loads(self.store.reply(write, paired=True))["code"], "read_only")
        self.assertEqual((file_snapshot(self.folder), file_snapshot(self.store.meta)), before)
        self.assertEqual(file_snapshot(self.markers), {})
        marker = self.marker("lec_old")
        self.assertTrue(self.store.handle(req, paired=True)["items"][0]["can_edit"])
        self.assertTrue(self.store.handle(read, paired=True)["item"]["can_organize"])
        marker.unlink()
        self.assertFalse(self.store.handle(req, paired=True)["items"][0]["can_organize"])
        self.assertTrue(self.store.handle(req)["items"][0]["can_edit"])

    def test_shared_saved_scope_excludes_unfinished_and_trash_on_every_operation(self):
        self.store = history.HistoryStore(self.folder, paired_sessions=self.markers, share_saved=True)
        for state in ("recording", "paused"):
            fixture(self.folder, state, state=state)
        self.assertEqual(self.store.handle(command("list"), paired=True)["total"], 1)
        self.change("update", changes={"trashed": True})
        for view in ("all", "incomplete", "unfinished", "trash"):
            self.assertEqual(self.store.handle(command("list", filter=view), paired=True)["total"], 0)
        for ident in ("recording", "paused", "lec_old"):
            rev = self.call("read", ident)["item"]["revision"]
            for op in ("read", "audio", "update", "edit"):
                req = command(op, ident, revision=rev, changes={"trashed": False}, start_sample=0, samples=5)
                self.assertEqual(json.loads(self.store.reply(req, paired=True))["code"], "not_found")
        self.change("update", changes={"trashed": False})
        fixture(self.folder, "paused", state="saved")
        self.assertEqual(self.store.handle(command("list"), paired=True)["total"], 2)
        self.marker("recording")
        self.assertEqual(self.store.handle(command("list", filter="unfinished"), paired=True)["total"], 1)

    def test_shared_paging_includes_finished_v1_from_fallback_only(self):
        other = self.folder / "older"
        other.mkdir()
        legacy = "20261230_081021_11a2ef"
        (other / (legacy + ".txt")).write_text("旧讲义", encoding="utf-8")
        (other / (legacy + ".wav")).write_bytes(history._wav_header(len(PCM)) + PCM)
        self.store = history.HistoryStore(self.folder, fallback=other, paired_sessions=self.markers, share_saved=True)
        self.marker("lec_old")
        page = self.store.handle(command("list", limit=1), paired=True)
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["items"][0]["lecture_id"], legacy)
        self.assertFalse(page["items"][0]["can_organize"])
        rest = self.store.handle(command("list", cursor=page["next_cursor"]), paired=True)
        self.assertEqual([row["lecture_id"] for row in rest["items"]], ["lec_old"])
        self.assertTrue(rest["items"][0]["can_edit"])
        search = command("list", query="旧讲义")
        self.assertEqual(self.store.handle(search, paired=True)["total"], 1)
        active = frozenset([legacy])
        self.assertEqual(self.store.handle(search, paired=True, active_legacy=active)["total"], 0)
        for op in ("read", "audio"):
            req = command(op, legacy, revision=page["items"][0]["revision"], start_sample=0, samples=1)
            result = self.store.reply(req, paired=True, active_legacy=active)
            self.assertEqual(json.loads(result)["code"], "not_found")

    def test_organize_restore_and_notes_search_persist_without_wav_txt_or_state_write(self):
        before = file_snapshot(self.folder)
        original = self.call("read")
        result = self.change("update", changes={"title": "  机械设计  ", "note": "看 56 页", "starred": True})
        self.assertEqual(result["item"]["title"], "机械设计")
        self.assertEqual(result["note"], "看 56 页")
        self.assertEqual(self.call("list", query="设计", filter="starred")["total"], 1)
        self.assertEqual(self.call("list", query="56")["total"], 1)
        bad = self.store.reply(command("update", "lec_old", revision=original["item"]["revision"],
                                       changes={"title": "旧值"}))
        self.assertEqual(json.loads(bad)["code"], "stale")
        self.change("update", changes={"trashed": True})
        self.store = history.HistoryStore(self.folder)
        self.assertEqual(self.call("list")["total"], 0)
        self.assertEqual(self.call("list", filter="trash")["total"], 1)
        with self.assertRaises(history.HistoryError):
            self.change("edit", segment_id="first", text="覆盖")
        self.change("update", changes={"trashed": False})
        self.assertEqual(self.call("list")["items"][0]["title"], "机械设计")
        self.assertEqual(before, file_snapshot(self.folder))

    def test_edit_keeps_anchors_and_failed_status_including_silent_interval(self):
        wav = self.folder / "lec_old.wav"
        stamp = wav.stat().st_mtime_ns
        edited = self.change("edit", segment_id="second", text="补字👋")
        self.assertEqual(edited["item"]["doc_version"], 2)
        self.assertFalse(edited["item"]["complete"])
        self.assertTrue(edited["segments"][1]["failed"])
        self.assertTrue(edited["segments"][1]["edited"])
        self.assertEqual(edited["segments"][1]["sample_start"], 16000)
        self.assertEqual(edited["issues"], self.raw["final_issues"])
        self.assertEqual((self.folder / "lec_old.txt").read_text(encoding="utf-8"), "齿轮 ⚙️\n补字👋压力角 Alpha。")
        self.change("edit", segment_id="third", text="")
        self.change("edit", segment_id="third", text="末段")
        doc = LectureDocument.from_dict(json.loads((self.folder / "lec_old.state.json").read_bytes())["document"])
        self.assertEqual(doc.rendered_text(), "齿轮 ⚙️\n补字👋末段")
        self.assertEqual(doc._version_text(2), "齿轮 ⚙️\n补字👋压力角 Alpha。")
        self.assertEqual(doc.get_segment("third").last_asr_text, "压力角 Alpha。")
        self.assertEqual(wav.stat().st_mtime_ns, stamp)
        self.assertEqual(wav.read_bytes()[44:], PCM)

    def test_failed_edit_rolls_back_txt_and_preserves_external_changes(self):
        before = file_snapshot(self.folder)
        write = history.atomic_write_text

        def fail_state(file, text):
            if file.name.endswith(".state.json"):
                raise OSError("simulated error")
            write(file, text)

        with patch.object(history, "atomic_write_text", fail_state), self.assertRaises(OSError):
            self.change("edit", segment_id="first", text="校订")
        self.assertEqual({k: v[1] for k, v in before.items()},
                         {k: v[1] for k, v in file_snapshot(self.folder).items()})
        (self.folder / "lec_old.txt").write_text("电脑独立修订", encoding="utf-8")
        with self.assertRaisesRegex(history.HistoryError, "独立修改"):
            self.change("edit", segment_id="first", text="校订")

    def test_wav_subrange_exact_short_read_at_end_and_rejects_old_revision(self):
        before = file_snapshot(self.folder)
        rev = self.call("read")["item"]["revision"]
        for start, count in [(0, 32000), (777, 314), (31000, 16000)]:
            data = self.call("audio", revision=rev, start_sample=start, samples=count)
            with wave.open(io.BytesIO(data), "rb") as reader:
                self.assertEqual(reader.getframerate(), 16000)
                self.assertEqual(reader.readframes(count), PCM[2*start:2*(start+count)])
        self.assertEqual(before, file_snapshot(self.folder))
        for start, count in [(0, 0), (0, history.AUDIO_LIMIT + 1), (32000, 1), (-1, 2), (0, True), (1.3, 2)]:
            with self.assertRaises(history.HistoryError):
                self.call("audio", revision=rev, start_sample=start, samples=count)
        self.change("update", changes={"title": "新标题"})
        with self.assertRaisesRegex(history.HistoryError, "刷新"):
            self.call("audio", revision=rev, start_sample=0, samples=100)

    def test_missing_or_corrupt_audio_preserves_transcript_but_does_not_claim_complete(self):
        fixture(self.folder, "broken", failed=False)
        bad = self.folder / "broken.wav"
        for contents in (b"bad", history._wav_header(64000) + b"12", None):
            if contents is None:
                bad.unlink()
            else:
                bad.write_bytes(contents)
            detail = self.call("read", "broken")
            self.assertFalse(detail["item"]["complete"])
            self.assertEqual(detail["item"]["audio_samples"], 0)
            self.assertIn("压力角", detail["segments"][2]["text"])
            self.assertEqual(bad.exists(), contents is not None)

    def test_incomplete_session_and_legacy_wav_are_safe(self):
        fixture(self.folder, "paused", state="paused", failed=False)
        self.assertEqual(self.call("list", filter="unfinished")["total"], 1)
        self.assertFalse(self.call("read", "paused")["item"]["can_edit"])
        old = "20261230_081021_11a2ef"
        backup = self.folder / "backup"
        backup.mkdir()
        fixture(backup, "backup_lecture")
        (backup / (old + ".wav")).write_bytes(history._wav_header(len(PCM)) + PCM)
        (backup / (old + ".txt")).write_text("旧稿", encoding="utf-8")
        (self.folder / "notes.txt").write_text("private", encoding="utf-8")
        self.assertEqual(self.call("list")["total"], 2)
        self.store = history.HistoryStore(self.folder, fallback=backup)
        detail = self.call("read", old)
        self.assertEqual(detail["item"]["state"], "legacy")
        self.assertFalse(detail["item"]["can_edit"])
        self.assertEqual(self.call("list", query="旧稿")["total"], 1)
        self.assertFalse(self.call("read", "backup_lecture")["item"]["can_edit"])
        self.assertEqual(self.call("list", query="private")["total"], 0)

    def test_malformed_files_bad_requests_and_links_do_not_disclose_paths(self):
        (self.folder / "bad.state.json").write_text("{")
        (self.folder / "other.state.json").write_text(json.dumps(self.raw))
        self.assertEqual(self.call("list")["skipped"], 2)
        for ident in (None, "../../../config", "", "d/foo", "a\\z", 35, "a" * 200, "lec_old.wav"):
            self.assertEqual(json.loads(self.store.reply(command("read", ident)))["type"], "error")
        for key, value in [("query", "a" * 129), ("limit", 500), ("cursor", "abc"), ("filter", "other")]:
            self.assertEqual(json.loads(self.store.reply(command("list", **{key: value})))["code"], "invalid")
        for changes in ({"title": ""}, {"starred": 1}, {"note": "\ud800"}, {"path": "/tmp"},
                        {"title": "title\nbad"}, {"title": "大" * 81}, {"note": "a" * 4001}):
            with self.assertRaises(history.HistoryError):
                self.change("update", changes=changes)
        if sys.platform == "win32":
            return
        link = self.folder / "alias.state.json"
        link.symlink_to(self.folder / "lec_old.state.json")
        answer = self.store.reply(command("read", "alias"))
        self.assertNotIn(str(self.folder), answer)
        self.assertEqual(json.loads(answer)["code"], "not_found")
        (self.folder / "lec_old.wav").unlink()
        (self.folder / "lec_old.wav").symlink_to(self.folder / "lec_old.txt")
        self.assertEqual(json.loads(self.store.reply(command("read", "lec_old")))["code"], "not_found")


class HistoryWireTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        fixture(self.folder)
        self.enterContext(patch.object(asr, "RECORDINGS", self.folder))
        self.enterContext(patch.object(asr, "CONFIG_PATH", self.folder / "unused.json"))
        with patch.object(asr, "StreamingRecognizer"), patch.object(asr, "create_corrector"):
            self.app = asr.AsrServer(dict(model="fake", token="testtoken"))
        self.app.history = history.HistoryStore(self.folder, paired_sessions=self.folder / "markers")
        server = await self.enterAsyncContext(serve(self.app.handle, "127.0.0.1", 0))
        self.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/ws?token=testtoken"

    async def ask(self, ws, req):
        await ws.send(json.dumps(req))
        value = await asyncio.wait_for(ws.recv(), 2)
        return value if isinstance(value, bytes) else json.loads(value)

    async def test_plain_history_read_does_not_claim_lecture_or_begin_recording(self):
        before = file_snapshot(self.folder)
        async with connect(self.url) as ws:
            listing = await self.ask(ws, command("list"))
            self.assertEqual(self.app.clients, 0)
            self.assertEqual(self.app.history_clients, 1)
            self.assertEqual(listing["total"], 1)
            data = await self.ask(ws, command("read", "lec_old"))
            self.assertEqual(data["item"], listing["items"][0])
            rev = data["item"]["revision"]
            audio = await self.ask(ws, command("audio", "lec_old", revision=rev, start_sample=19, samples=333))
            self.assertEqual(audio[44:], PCM[38:704])
            mixed = await self.ask(ws, dict(type="start", protocol_version=2, lecture_id="new",
                                            sample_rate=16000, channels=1))
            self.assertEqual(mixed["code"], "wrong_mode")
            self.assertFalse(self.app.lectures)
        self.assertEqual(before, file_snapshot(self.folder))
        self.app.recognizer.recognize.assert_not_called()
        self.app.corrector.correct.assert_not_called()

    async def test_current_recording_is_not_superseded_and_edit_is_excluded(self):
        async with connect(self.url) as live, connect(self.url) as library:
            await self.ask(live, dict(type="start", protocol_version=2, lecture_id="lec_old",
                                      sample_rate=16000, channels=1))
            gen = self.app.lectures["lec_old"].connection_gen
            data = await self.ask(library, command("read", "lec_old"))
            rev = data["item"]["revision"]
            edit = await self.ask(library, command("edit", "lec_old", revision=rev,
                                                   segment_id="first", text="新文稿"))
            self.assertEqual(edit["code"], "busy")
            self.assertEqual((self.app.clients, self.app.history_clients), (1, 1))
            async with connect(self.url + "&scope=paired") as other:
                denied = await self.ask(other, command("edit", "lec_old", revision=rev, segment_id="first", text="x"))
                self.assertEqual(denied["code"], "not_found")
            self.assertEqual(self.app.lectures["lec_old"].connection_gen, gen)
            self.assertEqual((await self.ask(live, command("list")))["code"], "wrong_mode")
            self.assertEqual((await self.ask(live, {"type": "sync_request"}))["type"], "doc_snapshot")

    async def test_library_does_not_trigger_a_model_reload(self):
        with patch.object(self.app, "reload_tuning") as reload:
            async with connect(self.url) as library:
                await self.ask(library, command("list"))
                reload.assert_not_awaited()
                async with connect(self.url) as capture:
                    await self.ask(capture, dict(type="start", protocol_version=2, lecture_id="lec_new",
                                                 sample_rate=16000, channels=1))
                    reload.assert_awaited_once()
                    stamp = self.app.lectures["lec_new"].created_at_ms
                    self.assertGreater(stamp, 0)
                    self.assertEqual(self.app.lectures["lec_new"].state_payload()["created_at_ms"], stamp)

    async def test_saved_wav_date_survives_an_idempotent_reopen(self):
        path = self.folder / "lec_old.wav"
        before = path.stat().st_mtime_ns
        async with connect(self.url) as live:
            await self.ask(live, dict(type="start", protocol_version=2, lecture_id="lec_old",
                                      sample_rate=16000, channels=1))
            self.assertEqual(self.app.lectures["lec_old"].created_at_ms, 1_750_000_000_000)
            self.assertEqual(path.stat().st_mtime_ns, before)

    async def test_authentication_paired_filter_and_disable(self):
        async with connect(self.url + "x") as ws:
            with self.assertRaises(ConnectionClosed) as closed:
                await ws.recv()
            self.assertEqual(closed.exception.rcvd.code, 4401)
        async with connect(self.url + "&scope=paired") as ws:
            self.assertEqual((await self.ask(ws, command("list", scope="owner")))["total"], 0)
            self.assertEqual((await self.ask(ws, command("read", "lec_old")))["code"], "not_found")
        self.app.config["history_enabled"] = False
        async with connect(self.url) as ws:
            self.assertEqual((await self.ask(ws, command("list")))["code"], "disabled")

    async def test_only_the_server_can_enable_sharing_and_paused_v1_stays_private(self):
        async with connect(self.url + "&scope=paired") as browser, connect(self.url) as live:
            for setting in (None, True, "all", "paired"):
                self.app.history = None
                self.app.config["paired_history_scope"] = setting
                req = command("list", paired_history_scope="all_saved", share_saved=True)
                self.assertEqual((await self.ask(browser, req))["total"], 0)
            self.app.history = None
            self.app.config["paired_history_scope"] = "all_saved"
            page = await self.ask(browser, command("list"))
            self.assertEqual(page["total"], 1)
            self.assertFalse(page["items"][0]["can_edit"])
            ready = await self.ask(live, dict(type="start", channels=1, sample_rate=16000))
            self.assertEqual(ready["type"], "ready")
            paused = await self.ask(live, dict(type="pause"))
            ident = paused["recording"]
            self.assertEqual((await self.ask(browser, command("list")))["total"], 1)
            self.assertEqual((await self.ask(browser, command("read", ident)))["code"], "not_found")
            self.assertEqual((await self.ask(live, dict(type="save", text="课后笔记")))["type"], "done")
            self.assertEqual((await self.ask(browser, command("list")))["total"], 2)
            detail = await self.ask(browser, command("read", ident))
            self.assertEqual(detail["segments"][0]["text"], "课后笔记")
            self.assertFalse(detail["item"]["can_organize"])
            self.app.config["history_enabled"] = False
            self.assertEqual((await self.ask(browser, command("read", ident)))["code"], "disabled")

    async def test_metadata_and_edit_roundtrip_in_live_restore(self):
        async with connect(self.url) as browser:
            rev = (await self.ask(browser, command("list")))["items"][0]["revision"]
            update = await self.ask(browser, command("update", "lec_old", revision=rev,
                                                   changes={"title": "第一课", "starred": True}))
            detail = await self.ask(browser, command("edit", "lec_old", revision=update["item"]["revision"],
                                                   segment_id="second", text="补充"))
            self.assertEqual(detail["item"]["doc_version"], 2)
            self.assertEqual(detail["item"]["title"], "第一课")
        async with connect(self.url) as stream:
            ready = await self.ask(stream, dict(type="start", protocol_version=2, lecture_id="lec_old",
                                               sample_rate=16000, channels=1, sync_only=True))
            self.assertEqual(ready["snapshot"]["transcript"], "齿轮 ⚙️\n补充压力角 Alpha。")
            done = await self.ask(stream, dict(type="save", final_audio_samples=32000))
            self.assertTrue(done["saved"])
            self.assertFalse(done["complete"])
            self.assertEqual(done["failed_segments"], ["second"])
