"""Browse existing lectures without opening an ASR session or rewriting WAVs."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import threading
import wave

if __package__:
    from .document import LectureDocument
    from .storage import SAMPLE_RATE, _wav_header, atomic_write_json, atomic_write_text, validate_lecture_id
else:
    from document import LectureDocument
    from storage import SAMPLE_RATE, _wav_header, atomic_write_json, atomic_write_text, validate_lecture_id


LEGACY = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{6}")
AUDIO_LIMIT = SAMPLE_RATE * 30
MAX_STATE = 48 * 1024 * 1024
MAX_TEXT = 2 * 1024 * 1024
MAX_FRAME = 8 * 1024 * 1024
PAIRED_SESSIONS = Path.home() / "Library/Application Support/ClassroomASR/Remote/sessions"


class HistoryError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _require(condition: object) -> None:
    if not condition:
        raise HistoryError("invalid", "历史会话请求格式不正确")


def _missing() -> HistoryError:
    # Missing and not in this pairing are deliberately indistinguishable.
    return HistoryError("not_found", "找不到这节课，请刷新历史会话")


def _limited_string(value, limit: int) -> str:
    _require(isinstance(value, str) and len(value) <= limit and "\x00" not in value)
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise HistoryError("invalid", "文字编码无效") from exc
    return value


def _integer(value, low: int, high: int) -> int:
    _require(type(value) is int and low <= value <= high)
    return value


def _safe_id(value) -> str:
    try:
        return validate_lecture_id(value)
    except ValueError as exc:
        raise HistoryError("invalid", "会话编号无效") from exc


def _label(ident: str) -> str:
    return hashlib.sha256(ident.encode()).hexdigest()


def _regular(path: Path) -> os.stat_result | None:
    try:
        result = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(result.st_mode):
        raise _missing()
    return result


def _read(path: Path, limit: int) -> str:
    info = _regular(path)
    if info is None:
        raise _missing()
    if info.st_size > limit:
        raise HistoryError("too_large", "文稿太大，请在电脑上查看")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise HistoryError("too_large", "文稿太大，请在电脑上查看")
    return data.decode("utf-8")


def _json(path: Path, limit: int) -> dict:
    value = json.loads(_read(path, limit))
    if not isinstance(value, dict):
        raise ValueError("not a record")
    return value


def _samples(reader: wave.Wave_read) -> int:
    if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(),
            reader.getcomptype()) != (SAMPLE_RATE, 1, 2, "NONE"):
        raise wave.Error("Unsupported classroom recording")
    return reader.getnframes()


@dataclass(frozen=True)
class _Files:
    folder: Path
    ident: str
    metadata: Path

    @property
    def wav(self) -> Path:
        return self.folder / (self.ident + ".wav")

    @property
    def state(self) -> Path:
        return self.folder / (self.ident + ".state.json")

    @property
    def text(self) -> Path:
        return self.folder / (self.ident + ".txt")

    def signature(self) -> tuple:
        # Explicit inputs rather than directory mtime: the repair tool can
        # replace a document without replacing its WAV or incrementing a counter.
        return tuple((s.st_mtime_ns, s.st_size, s.st_ino) if (s := _regular(p)) else None
                     for p in (self.state, self.text, self.wav, self.metadata))


@dataclass(frozen=True)
class _IndexRow:
    signature: tuple
    item: dict
    searchable: str


class _Access(Enum):
    HIDDEN = auto()
    SHARED = auto()
    OWNER = auto()

    def visible_item(self, item: dict) -> dict | None:
        if self is _Access.OWNER:
            return item
        if self is _Access.SHARED and item["state"] in ("saved", "legacy") and not item["trashed"]:
            # Never mutate the row shared with local and paired-session readers.
            return {**item, "can_edit": False, "can_organize": False}
        return None


class HistoryStore:
    """One shared store. All filesystem/JSON work runs off the event loop.

    A sidecar holds organization only. Existing V2 documents remain the
    authority for text, edits and integrity; a legacy V1 TXT is never rewritten.
    """

    def __init__(self, directory: Path, *, fallback: Path | None = None,
                 paired_sessions: Path = PAIRED_SESSIONS, writable: bool = True,
                 share_saved: bool = False):
        self.directory = Path(directory)
        self.folders = (self.directory,)
        if fallback is not None and fallback != self.directory:
            self.folders += (Path(fallback),)
        self.paired_sessions = paired_sessions
        self.share_saved = share_saved
        self.writable = writable
        self.meta = self.directory / ".history"
        self._lock = threading.RLock()
        self._index: OrderedDict[_Files, _IndexRow] = OrderedDict()
        self._index_size = 0

    def _access(self, ident: str, paired: bool, active_legacy: frozenset[str]) -> _Access:
        if not paired:
            return _Access.OWNER
        if self.paired_sessions.is_symlink() or ident in active_legacy:
            return _Access.HIDDEN
        if _regular(self.paired_sessions / _label(ident)) is not None:
            return _Access.OWNER
        return _Access.SHARED if self.share_saved else _Access.HIDDEN

    def _files(self, ident: str) -> _Files:
        if self.meta.is_symlink():
            raise _missing()
        for folder in self.folders:
            if folder.is_symlink():
                continue
            files = _Files(folder, ident, self.meta / (_label(ident) + ".json"))
            if _regular(files.state):
                return files
            # V1 did not generate a state file. Do not index arbitrary user
            # documents, exports, directories or backups near the recordings.
            if LEGACY.fullmatch(ident) and _regular(files.text) and _regular(files.wav):
                return files
        raise _missing()

    def _ids(self):
        seen = set()
        for folder in self.folders:
            if folder.is_symlink() or not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.name.endswith(".state.json"):
                    ident = path.name[:-len(".state.json")]
                elif path.suffix == ".txt" and LEGACY.fullmatch(path.stem):
                    ident = path.stem
                else:
                    continue
                try:
                    validate_lecture_id(ident)
                except ValueError:
                    continue
                if ident not in seen:
                    seen.add(ident)
                    yield ident

    def _metadata(self, files: _Files) -> dict:
        if not _regular(files.metadata):
            return {}
        meta = _json(files.metadata, 64 * 1024)
        if (meta.get("lecture_id") != files.ident
                or not all(isinstance(meta.get(k, ""), str) for k in ("title", "note"))
                or not all(isinstance(meta.get(k, False), bool) for k in ("starred", "trashed"))):
            raise ValueError("invalid metadata")
        return meta

    @staticmethod
    def _state(files: _Files) -> dict:
        data = _json(files.state, MAX_STATE)
        doc = data.get("document")
        if (data.get("lecture_id") != files.ident or not isinstance(doc, dict)
                or doc.get("lecture_id") != files.ident or not isinstance(doc.get("segments"), list)
                or data.get("state") not in ("saved", "paused", "recording")):
            raise ValueError("bad lecture")
        return data

    def _load(self, files: _Files, signature: tuple) -> tuple[dict, _IndexRow]:
        meta = self._metadata(files)
        info = _regular(files.wav)
        samples = 0
        if info is not None:
            try:
                with wave.open(str(files.wav), "rb") as reader:
                    samples = _samples(reader)
                if samples * 2 + 44 > info.st_size:
                    samples = 0
            except (OSError, wave.Error, EOFError):
                samples = 0

        if signature[0] is None:
            if not LEGACY.fullmatch(files.ident):
                raise _missing()
            text = _read(files.text, MAX_TEXT)
            state = "legacy"
            segs = [dict(id="legacy", text=text, kind="speech", sample_start=0, sample_end=samples,
                         failed=False, edited=False)]
            issues = []
            complete = None
            version = 0
            recorded_ms = int(datetime.strptime(files.ident[:15], "%Y%m%d_%H%M%S").timestamp() * 1000)
            duration = samples
        else:
            data = self._state(files)
            doc = data["document"]
            state = data["state"]
            version = int(doc["doc_version"])
            failed = set(data.get("failed_segments") or [])
            segs = []
            for s in doc["segments"]:
                start, end = int(s["sample_start"]), int(s["sample_end"])
                if (start < 0 or end < start or end > 2**40 or not isinstance(s["id"], str)
                        or not isinstance(s["text"], str) or s.get("kind") not in ("speech", "break")):
                    raise ValueError("bad segment")
                segs.append(dict(id=s["id"], text=s["text"], kind=s["kind"], sample_start=start,
                                 sample_end=end, edited=bool(s.get("user_edits")),
                                 failed=bool(s.get("failed") or s["id"] in failed or s.get("edit_conflict")
                                             or s.get("state") in ("draft", "pending_correction"))))
            text = "".join(s["text"] for s in segs)
            issues = list(data.get("final_issues") or [])
            if not all(isinstance(issue, str) for issue in issues):
                raise ValueError("bad receipt")
            gaps = doc.get("audio_gaps", [])
            if gaps and not any(s.startswith("audio_gaps:") for s in issues):
                issues.append(f"audio_gaps:{len(gaps)}")
            count = sum(1 for s in segs if s["failed"])
            if count and not issues:
                issues.append(f"failed_segments:{count}")
            acked = int(data.get("acked_audio_samples", 0))
            duration = max(samples, acked)
            if samples < acked and state == "saved":
                issues.append(f"missing_audio:{samples}<{acked}")
            complete = data.get("final_complete")
            if state != "saved" or complete is None:
                complete = None
            elif not isinstance(complete, bool):
                raise ValueError("bad receipt")
            if state == "saved" and issues:
                complete = False
            source = info or files.state.stat()
            recorded_ms = int(data.get("created_at_ms") or
                              getattr(source, "st_birthtime", source.st_mtime) * 1000)
        if not 0 <= recorded_ms <= 253402300799000 or not 0 <= duration <= 2**40:
            raise ValueError("bad time")
        if len(text.encode("utf-8")) > MAX_TEXT:
            raise HistoryError("too_large", "文稿太大，请在电脑上查看")
        revision = hashlib.sha256(repr((files.ident, signature)).encode()).hexdigest()[:32]
        title = meta.get("title") or datetime.fromtimestamp(recorded_ms / 1000).strftime("%m月%d日 %H:%M 课堂转录")
        note = meta.get("note", "")
        item = dict(lecture_id=files.ident, revision=revision, title=title, starred=meta.get("starred", False),
                    trashed=meta.get("trashed", False), recorded_at_ms=recorded_ms, state=state,
                    duration_samples=duration, audio_samples=samples, complete=complete,
                    char_count=len(text), preview=" ".join(text[:200].split())[:100], doc_version=version,
                    can_edit=self.writable and state == "saved" and files.folder == self.directory,
                    can_organize=self.writable and state in ("saved", "legacy"))
        content = dict(item=item, segments=segs, issues=issues, note=note)
        haystack = "\n".join([title, files.ident, note, text]).casefold()
        return content, _IndexRow(signature, item, haystack)

    def _remember(self, files: _Files, row: _IndexRow) -> None:
        previous = self._index.pop(files, None)
        if previous:
            self._index_size -= len(previous.searchable)
        self._index[files] = row
        self._index_size += len(row.searchable)
        while self._index_size > 6_000_000 or len(self._index) > 4000:
            _, old = self._index.popitem(last=False)
            self._index_size -= len(old.searchable)

    def _row(self, files: _Files, signature: tuple) -> _IndexRow:
        cached = self._index.get(files)
        if cached and cached.signature == signature:
            self._index.move_to_end(files)
            return cached
        _, row = self._load(files, signature)
        self._remember(files, row)
        return row

    def _list(self, request: dict, paired: bool, active_legacy: frozenset[str]) -> dict:
        query = _limited_string(request.get("query", ""), 128).strip().casefold()
        view = request.get("filter", "all")
        _require(view in ("all", "starred", "incomplete", "unfinished", "trash"))
        limit = _integer(request.get("limit", 40), 1, 100)
        cursor = _limited_string(request.get("cursor", ""), 150)
        before = None
        if cursor:
            when, _, tail = cursor.partition(":")
            _require(when.isascii() and when.isdigit() and len(when) <= 15)
            before = int(when), _safe_id(tail)

        matches = []
        skipped = total = 0
        for ident in self._ids():
            try:
                access = self._access(ident, paired, active_legacy)
                if access is _Access.HIDDEN:
                    continue
                files = self._files(ident)
                row = self._row(files, files.signature())
            except (HistoryError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
                skipped += 1
                continue
            item = access.visible_item(row.item)
            if (item is None or item["trashed"] != (view == "trash") or
                    (view == "starred" and not item["starred"]) or
                    (view == "incomplete" and item["complete"] is not False) or
                    (view == "unfinished" and item["state"] in ("saved", "legacy")) or
                    query not in row.searchable):
                continue
            total += 1
            key = item["recorded_at_ms"], ident
            if before is None or key < before:
                matches.append((key, item))
        matches.sort(reverse=True)
        next_cursor = ""
        if len(matches) > limit:
            when, ident = matches[limit - 1][0]
            next_cursor = f"{when}:{ident}"
        return dict(items=[m[1] for m in matches[:limit]], next_cursor=next_cursor,
                    total=total, skipped=skipped, paired=paired, writable=self.writable)

    def _update(self, files: _Files, request: dict, row: _IndexRow) -> None:
        changes = request.get("changes")
        _require(isinstance(changes, dict) and changes and
                 changes.keys() <= {"title", "note", "starred", "trashed"})
        if not row.item["can_organize"]:
            raise HistoryError("read_only", "这节课暂时只能查看")
        if row.item["trashed"] and changes != {"trashed": False}:
            raise HistoryError("in_trash", "请先从回收站恢复这节课")
        meta = self._metadata(files)
        for key, value in changes.items():
            if key == "title":
                value = _limited_string(value, 80).strip()
                _require(value and not any(ord(c) < 32 for c in value))
            elif key == "note":
                value = _limited_string(value, 4000).strip()
            else:
                _require(type(value) is bool)
            meta[key] = value
        self.meta.mkdir(mode=0o700, exist_ok=True)
        if self.meta.is_symlink() or files.signature() != row.signature:
            raise self._stale()
        atomic_write_json(files.metadata, {**meta, "lecture_id": files.ident})

    @staticmethod
    def _stale() -> HistoryError:
        return HistoryError("stale", "这节课已被修改，请刷新后再操作")

    def _edit(self, files: _Files, request: dict, row: _IndexRow) -> None:
        if not row.item["can_edit"] or row.item["trashed"]:
            raise HistoryError("read_only", "只能校订已保存且不在回收站中的新版文稿")
        segment_id = _limited_string(request.get("segment_id"), 128)
        text = _limited_string(request.get("text"), 16000)
        data = self._state(files)
        doc = LectureDocument.from_dict(data["document"])
        segment = doc.get_segment(segment_id)
        _require(segment is not None and segment.kind == "speech")
        original = doc.rendered_text()
        has_text = row.signature[1] is not None
        if has_text and _read(files.text, MAX_TEXT) != original:
            raise HistoryError("external_edit", "电脑上的 TXT 有独立修改，请先核对，未覆盖原稿")
        if segment.text == text:
            return
        doc.revise_saved_segment(segment_id, text, "hist_" + secrets.token_hex(12))
        rendered = doc.rendered_text()
        _require(len(rendered.encode("utf-8")) <= MAX_TEXT)
        data["document"] = doc.to_dict()
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        _require(len(encoded.encode("utf-8")) <= MAX_STATE)
        if files.signature() != row.signature:
            raise self._stale()
        # The state file is the commit point. Roll back the TXT side effect
        # if committing fails. Neither file operation ever opens the WAV.
        atomic_write_text(files.text, rendered)
        try:
            atomic_write_text(files.state, encoded)
        except OSError:
            if has_text:
                atomic_write_text(files.text, original)
            else:
                files.text.unlink(missing_ok=True)
            raise

    @staticmethod
    def _audio(files: _Files, request: dict, row: _IndexRow) -> bytes:
        samples = row.item["audio_samples"]
        if not samples:
            raise HistoryError("no_audio", "没有可播放的原录音")
        start = _integer(request.get("start_sample"), 0, samples - 1)
        count = min(_integer(request.get("samples"), 1, AUDIO_LIMIT), samples - start)
        with wave.open(str(files.wav), "rb") as reader:
            if _samples(reader) != samples:
                raise HistoryStore._stale()
            reader.setpos(start)
            pcm = reader.readframes(count)
        if len(pcm) != count * 2:
            raise HistoryError("no_audio", "录音长度异常，请刷新后再试")
        return _wav_header(len(pcm)) + pcm

    def handle(self, request: dict, *, paired: bool = False, busy: bool = False,
               active_legacy: frozenset[str] = frozenset()) -> dict | bytes:
        """One response per request, including a self-contained WAV for audio."""
        _require(isinstance(request, dict) and request.get("type") == "history"
                 and request.get("protocol_version") == 2)
        op = request.get("op")
        _require(op in ("list", "read", "update", "edit", "audio"))
        with self._lock:
            response = {"type": "history", "op": op, "protocol_version": 2}
            if op == "list":
                return {**response, **self._list(request, paired, active_legacy)}
            ident = _safe_id(request.get("lecture_id"))
            access = self._access(ident, paired, active_legacy)
            if access is _Access.HIDDEN:
                raise _missing()
            files = self._files(ident)
            signature = files.signature()
            if op != "read":
                row = self._row(files, signature)
                if access.visible_item(row.item) is None:
                    raise _missing()
                if access is _Access.SHARED and op != "audio":
                    raise HistoryError("read_only", "这节课由电脑只读共享，请在电脑上修改")
                if busy and op == "edit":
                    raise HistoryError("busy", "这节课仍在同步，请稍后再校订")
                if not request.get("revision") == row.item["revision"]:
                    raise self._stale()
                if op == "audio":
                    return self._audio(files, request, row)
                if op == "update":
                    self._update(files, request, row)
                else:
                    self._edit(files, request, row)
                signature = files.signature()
            content, row = self._load(files, signature)
            self._remember(files, row)
            item = access.visible_item(row.item)
            if item is None:
                raise _missing()
            return {**response, **content, "item": item}

    def reply(self, request: dict, *, paired: bool = False, busy: bool = False,
              active_legacy: frozenset[str] = frozenset()) -> bytes | str:
        """Never reflect request contents, local filesystem paths or credentials."""
        try:
            answer = self.handle(request, paired=paired, busy=busy, active_legacy=active_legacy)
            if isinstance(answer, bytes):
                return answer
            payload = json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
            if len(payload.encode("utf-8")) > MAX_FRAME:
                raise HistoryError("too_large", "文稿太大，请在电脑上查看")
            return payload
        except HistoryError as exc:
            return error_json(exc.code, str(exc))
        except (ValueError, KeyError, AttributeError, TypeError, IndexError, RecursionError,
                OverflowError, wave.Error, EOFError):
            return error_json("damaged", "历史记录格式异常，原文件已保留")
        except OSError:
            return error_json("storage", "读写历史记录失败，请检查电脑上的文件和剩余空间")


def error_json(code: str, message: str) -> str:
    return json.dumps(dict(type="error", protocol_version=2, code=code, message=message), ensure_ascii=False)
