import sys
import unittest
from dataclasses import asdict, dataclass, field
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio import SAMPLE_RATE, SegmentCutInfo
from corrector_engine import (
    CorrectorEngine,
    _has_high_risk_disagreement,
    _hunk_corroborated_by_draft,
    _is_truncated_edge,
    _retain_spoken_particle,
    _recurring_spelling,
    _recover_draft_fillers,
    _recover_relisten_omission,
    _repeat_at_cut,
    stitch_overlap_texts,
)
from mlx_corrector import MLXQwenCorrector


@dataclass
class FakeSeg:
    id: str
    text: str
    state: str = "draft"
    kind: str = "speech"
    sample_start: int = 0
    sample_end: int = 0
    asr_version: int = 1
    uncertain: bool = False
    edit_conflict: bool = False
    user_touched_boundary: bool = False
    relisten_count: int = 0
    valid_passes: int = 0
    failed: bool = False
    user_edits: list = field(default_factory=list)


@dataclass
class FakeMarker:
    sample_offset: int
    reason: str = "manual"


@dataclass
class FakeGap:
    sample_offset: int
    duration_ms: int
    reason: str = "mic_error"


class FakeDocument:
    def __init__(self):
        self.segments: list[FakeSeg] = []
        self.pause_markers: list[FakeMarker] = []
        self.audio_gaps: list[FakeGap] = []
        self.doc_version = 0
        self.breaks = 0
        self._seg_seq = 0

    def _next_id(self) -> str:
        existing = {s.id for s in self.segments}
        while True:
            self._seg_seq += 1
            cand = f"s_auto_{self._seg_seq:04d}"
            if cand not in existing:
                return cand

    def rendered_text(self) -> str:
        return "".join(s.text for s in self.segments)

    def get_segment(self, seg_id: str):
        for s in self.segments:
            if s.id == seg_id:
                return s
        return None

    def unfinalized_segments(self):
        return [s for s in self.segments if s.state != "finalized"]

    def add(self, seg_id: str, text: str, sample_start: int, sample_end: int, **kwargs):
        seg = FakeSeg(id=seg_id, text=text, sample_start=sample_start, sample_end=sample_end, **kwargs)
        self.segments.append(seg)
        return seg

    def apply_asr_update(self, seg_ids, new_units, *, expected_asr_versions=None):
        indices = [i for i, s in enumerate(self.segments) if s.id in seg_ids]
        if len(indices) != len(seg_ids):
            return None
        if expected_asr_versions:
            for sid, ver in expected_asr_versions.items():
                s = self.get_segment(sid)
                if s is None or s.state == "finalized" or s.asr_version != ver:
                    return None
        lo, hi = min(indices), max(indices)
        replacements = []
        for idx, unit in enumerate(new_units):
            if unit.get("id"):
                uid = str(unit["id"])
            elif idx < len(seg_ids):
                uid = seg_ids[idx]
            else:
                uid = self._next_id()
            prev = self.get_segment(uid)
            replacements.append(FakeSeg(
                id=uid,
                text=unit["text"],
                state=unit["state"],
                kind=unit.get("kind", "speech"),
                sample_start=int(unit["sample_start"]),
                sample_end=int(unit["sample_end"]),
                asr_version=(prev.asr_version + 1) if prev else 1,
                uncertain=bool(unit.get("uncertain", False)),
                edit_conflict=prev.edit_conflict if prev else False,
                user_touched_boundary=prev.user_touched_boundary if prev else False,
                relisten_count=int(unit.get("relisten_count", 0)),
                valid_passes=int(unit.get("valid_passes", 0)),
                failed=bool(unit.get("failed", False)),
                user_edits=list(prev.user_edits) if prev else [],
            ))
        self.segments[lo:hi + 1] = replacements
        self.doc_version += 1
        return {"doc_version": self.doc_version, "segments": [asdict(r) for r in replacements]}

    def finalize_segments(self, seg_ids, *, force_save=False):
        changed = False
        for sid in seg_ids:
            s = self.get_segment(sid)
            if s is not None and s.state != "finalized":
                s.state = "finalized"
                s.asr_version += 1
                changed = True
        if not changed:
            return None
        self.doc_version += 1
        return {"doc_version": self.doc_version, "finalized": list(seg_ids)}

    def insert_paragraph_break(self, after_seg_id, sample_offset):
        self.breaks += 1
        brk = FakeSeg(
            id=f"brk_{self.breaks:04d}",
            text="\n",
            state="finalized",
            kind="break",
            sample_start=sample_offset,
            sample_end=sample_offset,
        )
        if after_seg_id is None:
            self.segments.insert(0, brk)
        else:
            for i, s in enumerate(self.segments):
                if s.id == after_seg_id:
                    self.segments.insert(i + 1, brk)
                    break
            else:
                return None
        self.doc_version += 1
        return {"doc_version": self.doc_version, "break": brk.id, "sample_offset": sample_offset}


class CorrectorEngineTests(unittest.IsolatedAsyncioTestCase):
    def test_recurring_spelling_needs_independent_word_and_phrase_support(self):
        old = "我们接着讲田园围棋规则。"
        new = old.replace("田园", "天元")
        draft = "我们接着讲天元围棋规则"
        earlier = [("回到天元。", "回到天元"), ("天元围棋课。", "天元围棋课")]
        with patch.dict(sys.modules, {"pypinyin": None}):
            self.assertEqual(_recurring_spelling(old, draft, earlier), old)
        if find_spec("pypinyin") is None:
            self.skipTest("The pronunciation dictionary is optional")
        self.assertEqual(_recurring_spelling(old, draft, iter(earlier)), new)
        for pairs in (
            [], earlier[1:], earlier[:1] * 2, [earlier[0], ("天元围棋课", "天元象棋课")],
            [earlier[0], ("天元象棋课", "天元围棋课")], earlier + [("田园", "田园")],
        ):
            self.assertEqual(_recurring_spelling(old, draft, iter(pairs)), old)
        for s in (
            "讲田园围棋", "我们接着讲田，园围棋", "我们接着讲田园，围棋规则。",
            "我们接着讲田园围棋接着讲田园围棋", "我们接着讲公园围棋规则",
        ):
            self.assertEqual(_recurring_spelling(s, draft, earlier), s)
        for protected in (["田园"], ["田园围棋"]):
            self.assertEqual(_recurring_spelling(old, draft, earlier, protected), old)

    def test_evidence_stays_on_this_side_of_barriers_and_excludes_edited_text(self):
        doc = FakeDocument()
        doc.add("a", "开场", 0, 10, state="finalized", valid_passes=1)
        b = doc.add("b", "本段", 10, 20, state="provisional", valid_passes=1)
        current = doc.add("c", "现在", 20, 30)
        doc.add("d", "将来", 30, 40, state="provisional", valid_passes=1)
        engine = CorrectorEngine(doc, self.fail, self.fail)
        engine._draft_texts = {s.id: s.text for s in doc.segments}

        def prior():
            return list(engine._recent_agreements(current))

        self.assertEqual(prior(), [("本段", "本段"), ("开场", "开场")])
        doc.audio_gaps.append(FakeGap(10, 250))
        self.assertEqual(prior(), [("本段", "本段")])
        doc.audio_gaps.clear()
        doc.pause_markers.append(FakeMarker(20))
        self.assertFalse(prior())
        doc.pause_markers.clear()
        engine._after_barrier.add(b.id)
        self.assertEqual(prior(), [("本段", "本段")])
        for name in ("user_edits", "edit_conflict", "user_touched_boundary", "uncertain", "failed"):
            with patch.object(b, name, True):
                self.assertFalse(prior())
        engine._after_barrier.add(current.id)
        self.assertFalse(prior())

    def test_relisten_can_supply_one_word_between_long_exact_matches(self):
        left = "请大家打开第五章看看联合概"
        right = "分布的例子然后完成后面的作业。"
        heard = "大家打开第五章看看联合概率分布的例子然后完成后面的作业"
        result = _recover_relisten_omission(left, right, heard, "大家打开练习本")
        self.assertEqual(result, (left + "率", right))
        self.assertEqual(_recover_relisten_omission(*result, heard, ""), result)
        for alternative in (heard[:14], heard.replace("率", "概率"), heard.replace("率", "概"),
                            heard.replace("率", "一"), heard.replace("率", "不"),
                            heard.replace("率", "啊"), heard.replace("率", "a")):
            with self.subTest(alternative=alternative):
                self.assertEqual(_recover_relisten_omission(left, right, alternative, ""), (left, right))
        self.assertEqual(_recover_relisten_omission(left, right, heard, left + right), (left, right))
        self.assertEqual(_recover_relisten_omission(left + "？", right, heard, ""), (left + "？", right))

    def test_relisten_particle_requires_a_pause_and_unique_draft_evidence(self):
        left = "请大家打开课本，读完这段介绍。"
        right = "下面我们开始讲解。"
        extra = left.replace("本，", "本啊，")
        heard = extra + right
        recover = _recover_relisten_omission
        self.assertEqual(recover(left, right, heard, "打开课本啊"), (extra, right))
        for draft in ("", "课本啊", "打开课本啊打开课本啊", "打开课本啊课本读完"):
            self.assertEqual(recover(left, right, heard, draft), (left, right))
        for unsafe in (heard.replace("啊，", "啊"), heard.replace("啊", "哦"), heard.replace("啊", "啊啊")):
            self.assertEqual(recover(left, right, unsafe, "打开课本啊"), (left, right))
        joined = left.replace("，", "")
        self.assertEqual(recover(joined, right, heard, "打开课本啊"), (joined, right))

    async def test_unchanged_cut_can_recover_a_particle_without_updating_the_next_segment(self):
        left = "请大家打开课本，读完这段介绍。"
        right = "下面我们开始讲解。"
        restored = left.replace("本，", "本啊，")
        for flag in (None, "user_touched_boundary", "user_edits", "edit_conflict"):
            with self.subTest(flag=flag):
                doc = FakeDocument()
                cut = 15 * SAMPLE_RATE
                doc.add("a", left, 0, cut, state="provisional")
                b = doc.add("b", right, cut, cut * 2, state="provisional")
                if flag:
                    setattr(b, flag, ["user"] if flag == "user_edits" else True)

                async def correct(pcm, context):
                    return restored + right, False, False

                engine = CorrectorEngine(doc, correct, lambda a, b: bytes(2 * (b - a)))
                engine._draft_texts["a"] = "打开课本啊"
                with patch("corrector_engine.patch_boundary_from_relisten", return_value=(left, right, False)):
                    await engine._execute_relisten_job({
                        "seg_ids": ["a", "b"], "reason": "boundary",
                        "expected_asr_versions": {"a": 1, "b": 1},
                    })
                self.assertEqual(doc.get_segment("a").text, left if flag else restored)
                self.assertEqual(doc.get_segment("b").text, right)
                self.assertEqual(doc.get_segment("b").relisten_count, 0)

    def test_short_left_anchor_needs_a_unique_draft_match_near_the_cut(self):
        left = "请大家仔细看。"
        right = "先结本节课程的内容做下面的习题。"
        heard = "结合本节课程的内容做下面的习题。"
        draft = "结合本节课程的内容"
        self.assertEqual(_recover_relisten_omission(left, right, heard, draft),
                         (left, "先结合本节课程的内容做下面的习题。"))
        for unsupported in ("", "结本节课", draft * 2):
            self.assertEqual(_recover_relisten_omission(left, right, heard, unsupported), (left, right))
        distant = "然后大家仔细看" + right
        self.assertEqual(_recover_relisten_omission(left, distant, heard, draft), (left, distant))

    def test_duplicate_at_cut_with_a_larger_draft_gap_keeps_surrounding_words(self):
        left = "我们都要坚持到"
        old = left + "到底不放弃"
        new = left + "底不放弃"
        draft = left + "不放弃"
        self.assertTrue(_hunk_corroborated_by_draft(old, new, draft, cut=len(left)))
        tail = "同学们一起做完这道例题"
        self.assertTrue(_hunk_corroborated_by_draft(old + tail, new + tail, draft + tail, cut=len(left)))
        self.assertFalse(_hunk_corroborated_by_draft(old, new, left, cut=len(left)))
        for cut in (None, len(left) - 1, len(left) + 1):
            self.assertFalse(_hunk_corroborated_by_draft(old, new, draft, cut=cut))
        for unsupported in (old, left + "到不放弃", "我们已经到不放弃"):
            self.assertFalse(_hunk_corroborated_by_draft(old, new, unsupported, cut=len(left)))
        for ch in ("三", "不", "3", "x"):
            prefix = "这道题的答案是" + ch
            self.assertFalse(_hunk_corroborated_by_draft(
                prefix + ch + "底请看这里", prefix + "底请看这里", prefix + "请看这里",
                cut=len(prefix),
            ))

    def test_repeated_phrase_requires_two_occurrences_and_phonetic_support(self):
        term = "整理这张表格的内容"
        left = "请" + term
        old = "正礼" + term[2:]
        draft = "整里" + term[2:]
        args = [left, old, left, term, term * 2, term, draft]
        with patch.dict(sys.modules, {"pypinyin": None}):
            self.assertFalse(_repeat_at_cut(*args))
        if find_spec("pypinyin") is None:
            self.skipTest("The pronunciation dictionary is optional")
        self.assertTrue(_repeat_at_cut(*args))
        for i, changed in (
            (0, "新的内容"), (1, "正礼" + term[2:] + "吗"), (1, "三礼" + term[2:]),
            (1, "不理" + term[2:]), (2, left + "好"), (3, term[:-1] + "意"),
            (4, term), (4, term + "大家" + term), (5, term[:-1]),
            (6, old), (6, "新词" + term[2:]), (6, draft[:-1]),
        ):
            case = args.copy()
            case[i] = changed
            with self.subTest(i=i, changed=changed):
                self.assertFalse(_repeat_at_cut(*case))

    def test_doubled_draft_syllable_only_confirms_one_word_at_the_cut(self):
        left, right = "注意这一点", "看下面的例子"
        old = left + right
        proposed = left + "先" + right
        draft = left + "先先" + "看下边的例子"
        self.assertTrue(_hunk_corroborated_by_draft(old, proposed, draft, cut=len(left)))
        self.assertFalse(_hunk_corroborated_by_draft(old, proposed, draft))
        self.assertFalse(_hunk_corroborated_by_draft(old, proposed, draft, cut=len(left) - 1))
        for word in ("不", "三", "3", "看"):
            with self.subTest(word=word):
                self.assertFalse(_hunk_corroborated_by_draft(
                    old, left + word + right, left + word * 2 + right, cut=len(left)
                ))
        self.assertFalse(_hunk_corroborated_by_draft(
            old, proposed, left + "先先先" + right, cut=len(left)
        ))
        self.assertFalse(_hunk_corroborated_by_draft(
            old, proposed.replace("例子", "样例"), draft.replace("例子", "样例"), cut=len(left)
        ))
        self.assertFalse(_hunk_corroborated_by_draft(
            old, proposed, draft + draft, cut=len(left)
        ))

    def test_matching_part_of_a_wider_disagreement_does_not_confirm_an_edit(self):
        self.assertFalse(_hunk_corroborated_by_draft("第一个例子", "第几个例子", "第几何例子"))
        self.assertTrue(_hunk_corroborated_by_draft("第一个例子", "第几个例子", "啊第几个例子"))

    def test_partial_relisten_cannot_shorten_consistently_repeated_term(self):
        old = "学概率论用概率论讲概率论的例题"
        new = "学概率论用概率论讲概述的例题"
        draft = "啊" + new
        self.assertFalse(_hunk_corroborated_by_draft(old, new, draft, cut=12))
        self.assertTrue(_hunk_corroborated_by_draft(old, new, draft))
        self.assertTrue(_hunk_corroborated_by_draft(
            "这堂课讲概率论的例题", "这堂课讲概述的例题", "啊这堂课讲概述的例题", cut=7,
        ))

    async def test_relisten_proposals_use_only_unedited_asr_on_clean_two_segment_windows(self):
        for enabled, flag in ((True, None), (False, None), (True, "user_edits"),
                              (True, "failed"), (True, "user_touched_boundary"), (True, "edit_conflict")):
            with self.subTest(enabled=enabled, flag=flag):
                doc = FakeDocument()
                cut = 10 * SAMPLE_RATE
                a = doc.add("a", "屏幕显示", 0, cut, state="provisional")
                b = doc.add("b", "另一段显示", cut, 2 * cut, state="provisional")
                a.last_asr_text = "请同学们打开课本。"
                b.last_asr_text = "看看第三页的插图。"
                if flag:
                    setattr(b, flag, ["edited"] if flag == "user_edits" else True)
                calls = []

                async def native(pcm, hint):
                    calls.append(("native", hint))
                    return "", False, True

                async def verify(pcm, proposal):
                    calls.append(("boundary", proposal))
                    return "", False, True

                engine = CorrectorEngine(
                    doc, native, lambda s, e: bytes(2 * (e - s)), {"mlx_speculative": enabled},
                    verify_boundary_fn=verify,
                )
                await engine._execute_relisten_job({
                    "seg_ids": ["a", "b"], "expected_asr_versions": {"a": 1, "b": 1},
                    "reason": "boundary",
                })
                expected = ("boundary", a.last_asr_text + b.last_asr_text) if enabled and not flag else ("native", None)
                self.assertEqual(calls, [expected])

    async def test_boundary_verification_skips_context_gaps_and_multiple_windows(self):
        doc = FakeDocument()
        calls = []

        async def native(pcm, hint):
            calls.append(hint)
            return "当前语音。", False, False

        async def forbidden(*args):
            raise AssertionError("not a clean boundary")

        verifier = Mock(side_effect=forbidden)
        engine = CorrectorEngine(
            doc, native, lambda s, e: bytes(2 * (e - s)), {"max_relisten_seconds": 3},
            verify_boundary_fn=verifier,
        )
        await engine._transcribe_span(0, SAMPLE_RATE, "术语", boundary_text="前后文字")
        await engine._transcribe_span(0, 5 * SAMPLE_RATE, None, boundary_text="前后文字")
        self.assertEqual(calls[0], "术语")
        self.assertGreaterEqual(len(calls), 3)
        doc.audio_gaps.append(FakeGap(SAMPLE_RATE // 2, 200))
        self.assertEqual(await engine._transcribe_span(0, SAMPLE_RATE, None, boundary_text="前后文字"),
                         ("", False, True))
        verifier.assert_not_called()

    def test_recut_preserves_a_uniquely_supported_spoken_particle(self):
        before = "我们已经准备好啊，下面讲新课。"
        for left, right, expected in (
            ("我们", "已经准备好？下面讲新课。", ("我们", "已经准备好啊？下面讲新课。")),
            ("我们已经准备好。", "下面讲新课。", ("我们已经准备好啊。", "下面讲新课。")),
        ):
            for draft in ("都准备好啊今天", "先坐好啊下面讲新课"):
                self.assertEqual(_retain_spoken_particle(before, left, right, draft), expected)
            for draft in ("", "啊下面", "啊下面讲啊下面讲", "准备好啊准备好啊", "准备好啊准备好下面讲"):
                self.assertEqual(_retain_spoken_particle(before, left, right, draft), (left, right))

    def test_recut_does_not_restore_particles_across_ambiguous_or_high_risk_edits(self):
        for old, left, right in (
            ("先说好啊，明天不交", "先说好。", "明天交"),
            ("下课前啊啊，注意安全", "下课前。", "啊注意安全"),
            ("约一百啊，二十多米", "约一百。", "二十多米"),
            ("我们讲到啊这里停止", "我们讲到。", "这里停止"),
            ("先说好啊，明天再交", "先说好", "明天再交"),
        ):
            self.assertEqual(_retain_spoken_particle(old, left, right, old), (left, right))

    async def test_draft_verification_is_first_pass_only(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                doc = FakeDocument()
                samples = 10 * SAMPLE_RATE
                draft = "这段输入只用于核对"
                doc.add("a", draft, 0, samples)
                calls = []

                async def correct(pcm, hint):
                    calls.append(("correct", hint))
                    return "核对完毕。", False, False

                async def verify(pcm, proposal):
                    calls.append(("verify", proposal))
                    return "核对完毕。", False, False

                engine = CorrectorEngine(doc, correct, Mock(), {"mlx_speculative": enabled},
                                         verify_draft_fn=verify)
                info = SegmentCutInfo(0, samples, "silence", 0.7, True, 0.8)
                await engine.on_segment_cut("a", bytes(2 * samples), draft, info)
                await engine._call_qwen(b"test")
                await engine._call_qwen(b"test", "术语")
                first = ("verify", draft) if enabled else ("correct", None)
                self.assertEqual(calls, [first, ("correct", None), ("correct", "术语")])

    def test_recover_only_unambiguous_spoken_fillers(self):
        original = "开始上课。下面我们，讲解这道题。"
        draft = "开始上课啊下面我们呃讲解这道题"
        corrected = _recover_draft_fillers(original, draft)
        self.assertEqual(corrected, "开始上课啊。下面我们，呃，讲解这道题。")
        self.assertEqual(_recover_draft_fillers(corrected, draft), corrected)
        self.assertEqual(_recover_draft_fillers("大家来看例题。", "大家来嗯看例题"), "大家来，嗯，看例题。")

    def test_reject_ambiguous_draft_insertions(self):
        for text, draft in (
            ("课堂内容", "课呃堂内容"),                # too little left context
            ("课堂内容", "课堂内呃容"),                # too little right context
            ("课堂内容", "课堂呃呃内容"),
            ("课堂内容", "课堂堂内容"),
            ("课堂内容", "课堂不是内容"),
            ("课堂内容", "课堂一内容"),
            ("课堂内容课堂内容", "课堂内容课堂呃内容"),
            ("课堂内容", "课堂呃内容课堂呃内容"),
            ("课堂？内容", "课堂呃内容"),
            ("课堂“内容”", "课堂呃内容"),
            ("课堂，内容", "呃课堂内容啊"),
            ("开始上课，下面我们", "开始上课啊下面我们"),
            ("开始上课,下面我们", "开始上课哦下面我们"),
            ("开始上课下面我们", "开始上课啊下面我们"),
            ("今天三十二人", "今天三十呃二人"),
            ("答案不能为零", "答案不呃能为零"),
            ("log(x)", "lo呃g(x)"),
        ):
            with self.subTest(text=text, draft=draft):
                self.assertEqual(_recover_draft_fillers(text, draft), text)

    async def test_cut_uses_draft_once_without_prompting_or_overwriting_edits(self):
        for protection in ({}, {"user_edits": [object()]}, {"user_touched_boundary": True},
                           {"edit_conflict": True}):
            with self.subTest(protection=protection):
                doc = FakeDocument()
                samples = 10 * SAMPLE_RATE
                draft = "请看黑板啊我们开始证明"
                doc.add("a", draft, 0, samples, **protection)
                calls = []

                async def correct(pcm, hint):
                    calls.append(hint)
                    return "请看黑板。我们开始证明。", False, False

                engine = CorrectorEngine(doc, correct, Mock())
                info = SegmentCutInfo(0, samples, "silence", 0.7, True, 0.8)
                await engine.on_segment_cut("a", bytes(2 * samples), draft, info)
                await engine.drain()
                self.assertEqual(calls, [None])
                self.assertEqual("黑板啊" in doc.rendered_text(), not protection)

    def test_sensitive_content_is_not_normalized_away(self):
        for draft, candidate, reason in (
            ("答案是-5", "答案是5。", "number_mismatch"),
            ("误差3.14", "误差314。", "number_mismatch"),
            ("增长了12%", "增长了12。", "number_mismatch"),
            ("分子2，分母3", "分子3，分母2。", "number_mismatch"),
            ("结果是七", "结果是八。", "number_mismatch"),
            ("x>3", "x<3", "operator_mismatch"),
            ("不连续也不可导", "不连续也可导。", "negation_flip"),
            ("这是HTTP协议", "这是HTTPS协议。", "domain_term_mismatch"),
        ):
            with self.subTest(draft=draft, candidate=candidate):
                disputed, reasons = _has_high_risk_disagreement(draft, candidate, ["HTTP"])
                self.assertTrue(disputed)
                self.assertIn(reason, reasons)
                self.assertFalse(_hunk_corroborated_by_draft(draft, candidate, draft))
        for draft, candidate in (("结果是三", "结果是3。"), ("负三点一四", "-3.14。")):
            self.assertFalse(_has_high_risk_disagreement(draft, candidate, [])[0])

        self.assertTrue(_hunk_corroborated_by_draft("答案是5", "答案是-5", "嗯答案是-5"))
        self.assertFalse(_hunk_corroborated_by_draft("答案是5", "答案是-5", "嗯答案是5"))

    async def test_focused_recovery_respects_edits_and_does_not_confirm_the_whole_segment(self):
        left = "请同学们打开课本我们继续分析联合概"
        right = "分布的例子然后完成后面的作业。"
        heard = left + "率" + right
        cut = 15 * SAMPLE_RATE
        for which in ("a", "b"):
            for flags in ({}, {"user_edits": [object()]}, {"user_touched_boundary": True},
                          {"edit_conflict": True}):
                with self.subTest(which=which, flags=flags):
                    doc = FakeDocument()
                    for key, text, start in (("a", left, 0), ("b", right, cut)):
                        doc.add(key, text, start, start + cut, state="provisional", valid_passes=1,
                                **(flags if which == key else {}))
                    engine = CorrectorEngine(
                        doc, lambda pcm, hint: _async_val((heard, False, False)),
                        lambda s, e: bytes((e - s) * 2),
                    )
                    engine._draft_texts = {"a": "请同学们打开课本", "b": "分析练习题"}
                    engine._enqueue_relisten(["a", "b"], reason="boundary_continue_join")
                    await engine.drain()
                    self.assertEqual(doc.rendered_text(), left + right if flags else heard)
                    self.assertEqual([s.valid_passes for s in doc.segments], [1, 1])

    async def test_short_pair_relisten_must_not_drop_outer_words_or_rewrite_values(self):
        for seconds, heard in (
            (6, "课程中讨论的导数在此处等于-3.14。"),
            (3, "物理课程中讨论的导数在此处等于314。请记下结论。"),
        ):
            with self.subTest(seconds=seconds):
                doc = FakeDocument()
                left = "物理课程中讨论的导数"
                right = "在此处等于-3.14。请记下结论。"
                cut = seconds * SAMPLE_RATE
                doc.add("a", left, 0, cut, state="provisional", valid_passes=1)
                doc.add("b", right, cut, 2 * cut, state="provisional", valid_passes=1)
                engine = CorrectorEngine(
                    doc, lambda pcm, hint: _async_val((heard, False, False)),
                    lambda s, e: bytes((e - s) * 2),
                )
                engine._draft_texts = {"a": left, "b": right}
                engine._enqueue_relisten(["a", "b"], reason="boundary_continue_join")
                await engine.drain()
                self.assertEqual(doc.rendered_text(), left + right)
                self.assertEqual(len(doc.segments), 2)
                if seconds == 6:
                    self.assertEqual([s.valid_passes for s in doc.segments], [1, 1])

    async def test_closed_classroom_turn_skips_overlapping_audio_even_when_uncertain(self):
        for left, right in (
            ("答案是5吗？", "各位同学，继续思考。"),
            ("下面是证明。", "能听明白了吗？"),
        ):
            with self.subTest(left=left):
                doc = FakeDocument()
                cut = 10 * SAMPLE_RATE
                doc.add("a", left, 0, cut, state="suspect", uncertain=True, valid_passes=1)
                doc.add("b", right, cut, 2 * cut)
                read = Mock(return_value=bytes(2 * cut))
                engine = CorrectorEngine(doc, lambda pcm, hint: _async_val((right, False, False)), read)
                engine._deferred_high_risk_ids.add("a")
                engine._cut_infos["a"] = SegmentCutInfo(0, cut, "max_duration", 0.0, True, 0.9)
                await engine.on_segment_cut(
                    "b", bytes(2 * cut), right, SegmentCutInfo(cut, 2 * cut, "silence", 0.0, True, 0.9)
                )
                await engine.drain()
                read.assert_not_called()
                self.assertEqual(doc.rendered_text(), left + right)
                self.assertTrue(doc.get_segment("a").uncertain)

    async def test_homophone_hint_does_not_authorize_unrelated_word_changes(self):
        original = "张老师说这个函数的倒数不等于-5。"
        for heard in (
            "张老师说这个函数的导数等于-5。",
            "张老师说这个函数的导数不等于5。",
            "张老师说这个函数的切线不等于-5。",
            "李老师说这个函数的导数不等于-5。",
            "切线的斜率。",
        ):
            with self.subTest(heard=heard):
                doc = FakeDocument()
                doc.add("a", original, 0, 4 * SAMPLE_RATE, state="provisional", valid_passes=1)
                engine = CorrectorEngine(
                    doc, lambda pcm, hint: _async_val((heard, False, False)),
                    lambda s, e: bytes((e - s) * 2),
                )
                engine._draft_texts["a"] = original
                engine._enqueue_relisten(
                    ["a"], reason="context_domain_term", extra_context="切线、斜率", context_triggered=True
                )
                await engine.drain()
                self.assertEqual(doc.rendered_text(), original)
                self.assertTrue(doc.get_segment("a").uncertain)
                self.assertEqual(doc.get_segment("a").valid_passes, 1)

    async def test_configured_term_cue_requires_a_matching_earlier_dispute(self):
        doc = FakeDocument()
        cut = SAMPLE_RATE * 3
        calls = []

        async def qwen(pcm, hint):
            calls.append(hint)
            if hint:
                return "我们使用HTTP协议。", False, False
            if len(calls) == 1:
                return "我们使用HTP协议。", False, False
            return "先讲解http的用途。", False, False

        engine = CorrectorEngine(
            doc, qwen, lambda s, e: bytes((e - s) * 2), config={"domain_terms": ["HTTP"]}
        )
        for i, draft in enumerate(("我们使用HTTP协议", "先讲解http的用途")):
            start, end = i * cut, (i + 1) * cut
            doc.add(str(i), draft, start, end)
            await engine.on_segment_cut(
                str(i), bytes(cut * 2), draft, SegmentCutInfo(start, end, "silence", 1.2, True, 0.9)
            )
            await engine.drain()
        self.assertEqual(calls, [None, None, "HTTP"])
        self.assertEqual(doc.get_segment("0").text, "我们使用HTTP协议。")

    async def test_stale_relisten_result_cannot_overwrite_a_newer_pass(self):
        doc = FakeDocument()
        cut = SAMPLE_RATE * 3
        doc.add("a", "答案是3。", 0, cut, state="provisional", valid_passes=1)

        async def delayed_result(pcm, hint):
            doc.apply_asr_update(["a"], [{
                "id": "a", "text": "答案是5。", "state": "provisional",
                "sample_start": 0, "sample_end": cut, "valid_passes": 2,
            }])
            return "答案是3。", False, False

        engine = CorrectorEngine(doc, delayed_result, lambda s, e: bytes((e - s) * 2))
        engine._draft_texts["a"] = "答案是3。"
        engine._enqueue_relisten(["a"], reason="unstable_relisten")
        await engine.drain()
        self.assertEqual(doc.rendered_text(), "答案是5。")
        self.assertEqual(doc.get_segment("a").relisten_count, 0)

    async def test_conservative_punctuation_strips_period_on_incomplete_and_ambiguous(self):
        doc = FakeDocument()
        doc.add("s1", "第一个条件是", 0, SAMPLE_RATE * 3)
        doc.add("s2", "我们先看这个函数", SAMPLE_RATE * 3, SAMPLE_RATE * 6)

        async def qwen(pcm, hint):
            return ("第一个条件是。" if len(pcm) == SAMPLE_RATE * 6 else "我们先看这个函数。"), False, False

        engine = CorrectorEngine(doc, qwen, lambda s, e: bytes((e - s) * 2))
        await engine.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 6), "第一个条件是",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 0.7, True, 0.8),
        )
        self.assertEqual(doc.get_segment("s1").text, "第一个条件是")
        self.assertEqual(doc.get_segment("s1").state, "provisional")

        await engine.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6 + 2), "我们先看这个函数",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 0.7, True, 0.8),
        )
        self.assertEqual(doc.get_segment("s2").text, "我们先看这个函数")

    async def test_failure_preservation_for_exception_echo_empty_and_format_failure(self):
        cases = [
            ("exception", RuntimeError("boom")),
            ("echo", ("", True, False)),
            ("empty", ("。。。", False, False)),
            ("failed_flag", ("ignored", False, True)),
        ]
        for label, behavior in cases:
            with self.subTest(label=label):
                doc = FakeDocument()
                doc.add("s1", "保留这段草稿文字", 0, SAMPLE_RATE * 2)

                async def qwen(pcm, hint):
                    if isinstance(behavior, Exception):
                        raise behavior
                    return behavior

                engine = CorrectorEngine(doc, qwen, lambda s, e: bytes((e - s) * 2))
                await engine.on_segment_cut(
                    "s1", bytes(SAMPLE_RATE * 4), "保留这段草稿文字",
                    SegmentCutInfo(0, SAMPLE_RATE * 2, "silence", 0.7, True, 0.8),
                )
                seg = doc.get_segment("s1")
                self.assertEqual(seg.text, "保留这段草稿文字")
                self.assertTrue(seg.failed)
                self.assertTrue(seg.uncertain)
                self.assertEqual(seg.valid_passes, 0)

        # format_transcript raising keeps previous valid text and does not increment valid_passes.
        doc = FakeDocument()
        doc.add("s1", "原来的有效文字", 0, SAMPLE_RATE * 2)

        async def qwen_ok(pcm, hint):
            return "第三页内容", False, False

        engine = CorrectorEngine(doc, qwen_ok, lambda s, e: bytes((e - s) * 2))
        with patch("corrector_engine.format_transcript", side_effect=ValueError("bad num")):
            await engine.on_segment_cut(
                "s1", bytes(SAMPLE_RATE * 4), "原来的有效文字",
                SegmentCutInfo(0, SAMPLE_RATE * 2, "silence", 0.7, True, 0.8),
            )
        seg = doc.get_segment("s1")
        self.assertEqual(seg.text, "原来的有效文字")
        self.assertTrue(seg.failed)
        self.assertTrue(seg.uncertain)
        self.assertEqual(seg.valid_passes, 0)

    async def test_cross_boundary_relisten_join_and_split(self):
        # Join case: "我们先看这个函数" + "的图像"
        doc_join = FakeDocument()
        doc_join.add("s1", "我们先看这个函数", 0, SAMPLE_RATE * 3)
        calls = []

        async def qwen_join(pcm, hint):
            calls.append(len(pcm))
            if len(pcm) == SAMPLE_RATE * 10:
                return "我们先看这个函数的图像。", False, False
            if len(pcm) == SAMPLE_RATE * 6:
                return "我们先看这个函数。", False, False
            return "的图像。", False, False

        eng_join = CorrectorEngine(doc_join, qwen_join, lambda s, e: bytes((e - s) * 2))
        await eng_join.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 6), "我们先看这个函数",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 0.7, True, 0.8),
        )
        doc_join.add("s2", "的图像", SAMPLE_RATE * 3, SAMPLE_RATE * 5)
        await eng_join.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 4), "的图像",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 5, "silence", 0.7, True, 0.8),
        )
        await eng_join.drain()
        self.assertEqual(doc_join.rendered_text(), "我们先看这个函数的图像。")
        self.assertIn(SAMPLE_RATE * 10, calls)

        # Split case: "我们先看这个函数" + "它有两个零点"
        doc_split = FakeDocument()
        doc_split.add("s1", "我们先看这个函数", 0, SAMPLE_RATE * 3)

        async def qwen_split(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 12:
                return "我们先看这个函数。它有两个零点。", False, False
            if len(pcm) == SAMPLE_RATE * 6:
                return "我们先看这个函数。", False, False
            return "它有两个零点。", False, False

        eng_split = CorrectorEngine(
            doc_split, qwen_split, lambda s, e: bytes((e - s) * 2),
            config={"min_unfinalized_window_seconds": 0.0},
        )
        await eng_split.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 6), "我们先看这个函数",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 0.7, True, 0.8),
        )
        doc_split.add("s2", "它有两个零点", SAMPLE_RATE * 3, SAMPLE_RATE * 6)
        await eng_split.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6 + 2), "它有两个零点",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 0.7, True, 0.8),
        )
        await eng_split.drain()
        self.assertEqual(doc_split.rendered_text(), "我们先看这个函数。它有两个零点。")
        self.assertEqual(doc_split.get_segment("s1").state, "finalized")

    async def test_retroactive_context_relisten_only_changes_when_qwen_outputs_it(self):
        # Case A: Qwen re-listening WITH context_hint containing "切线的斜率" outputs "导数" -> update.
        doc_a = FakeDocument()
        doc_a.add("s1", "求这个函数的倒数", 0, SAMPLE_RATE * 4)
        hints_seen = []

        async def qwen_a(pcm, hint):
            hints_seen.append(hint)
            if len(pcm) == SAMPLE_RATE * 8 and hint and "切线" in hint:
                return "求这个函数的导数。", False, False
            if len(pcm) == SAMPLE_RATE * 8:
                return "求这个函数的倒数。", False, False
            return "也就是切线的斜率。", False, False

        eng_a = CorrectorEngine(doc_a, qwen_a, lambda s, e: bytes((e - s) * 2))
        await eng_a.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 8), "求这个函数的倒数",
            SegmentCutInfo(0, SAMPLE_RATE * 4, "silence", 0.7, True, 0.8),
        )
        doc_a.add("s2", "也就是切线的斜率", SAMPLE_RATE * 4, SAMPLE_RATE * 7)
        await eng_a.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6), "也就是切线的斜率",
            SegmentCutInfo(SAMPLE_RATE * 4, SAMPLE_RATE * 7, "silence", 0.7, True, 0.8),
        )
        await eng_a.drain()
        self.assertIn("导数", doc_a.get_segment("s1").text)
        self.assertTrue(any(h and "切线" in h for h in hints_seen))

        # Case B: Qwen STILL outputs "倒数" even with hint -> keep "倒数" (never blindly replace).
        doc_b = FakeDocument()
        doc_b.add("s1", "求这个函数的倒数", 0, SAMPLE_RATE * 4)

        async def qwen_b(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 8:
                return "求这个函数的倒数。", False, False
            return "也就是切线的斜率。", False, False

        eng_b = CorrectorEngine(doc_b, qwen_b, lambda s, e: bytes((e - s) * 2))
        await eng_b.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 8), "求这个函数的倒数",
            SegmentCutInfo(0, SAMPLE_RATE * 4, "silence", 0.7, True, 0.8),
        )
        doc_b.add("s2", "也就是切线的斜率", SAMPLE_RATE * 4, SAMPLE_RATE * 7)
        await eng_b.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6), "也就是切线的斜率",
            SegmentCutInfo(SAMPLE_RATE * 4, SAMPLE_RATE * 7, "silence", 0.7, True, 0.8),
        )
        await eng_b.drain()
        self.assertIn("倒数", doc_b.get_segment("s1").text)

    async def test_coalescing_duplicate_pending_relisten_jobs(self):
        doc = FakeDocument()
        doc.add("s1", "求这个函数的倒数", 0, SAMPLE_RATE * 4)
        relisten_hints = []

        async def qwen(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 8 and hint:
                relisten_hints.append(hint)
                return "求这个函数的导数。", False, False
            if len(pcm) == SAMPLE_RATE * 8:
                return "求这个函数的倒数。", False, False
            if len(pcm) == SAMPLE_RATE * 4:
                return "切线的斜率。", False, False
            return "切线的斜率就是导数。", False, False

        eng = CorrectorEngine(doc, qwen, lambda s, e: bytes((e - s) * 2))
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 8), "求这个函数的倒数",
            SegmentCutInfo(0, SAMPLE_RATE * 4, "silence", 0.7, True, 0.8),
        )
        doc.add("s2", "切线的斜率", SAMPLE_RATE * 4, SAMPLE_RATE * 6)
        await eng.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 4), "切线的斜率",
            SegmentCutInfo(SAMPLE_RATE * 4, SAMPLE_RATE * 6, "silence", 1.0, True, 0.8),
        )
        doc.add("s3", "切线的斜率就是导数", SAMPLE_RATE * 6, SAMPLE_RATE * 9)
        await eng.on_segment_cut(
            "s3", bytes(SAMPLE_RATE * 6), "切线的斜率就是导数",
            SegmentCutInfo(SAMPLE_RATE * 6, SAMPLE_RATE * 9, "silence", 1.0, True, 0.8),
        )
        # Duplicate relisten jobs for s1 must be coalesced into ONE pending job with short cue hint.
        self.assertEqual(eng.pending_job_count, 1)
        await eng.drain()
        self.assertTrue(relisten_hints)
        self.assertIn("导数", relisten_hints[0])
        self.assertLessEqual(len(relisten_hints[0]), 30)

    async def test_pause_and_gap_barriers_block_cross_boundary_audio_read(self):
        doc = FakeDocument()
        doc.add("s1", "我们先看这个函数", 0, SAMPLE_RATE * 3)
        doc.pause_markers.append(FakeMarker(sample_offset=SAMPLE_RATE * 3, reason="manual"))
        doc.add("s2", "的图像", SAMPLE_RATE * 3, SAMPLE_RATE * 5)
        read_spans = []

        def read_audio(start, end):
            read_spans.append((start, end))
            return bytes((end - start) * 2)

        async def qwen(pcm, hint):
            return "的图像。", False, False

        eng = CorrectorEngine(doc, qwen, read_audio)
        await eng.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 4), "的图像",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 5, "silence", 0.7, True, 0.8),
            after_pause_marker=True,
        )
        await eng.drain()
        for s, e in read_spans:
            self.assertFalse(s < SAMPLE_RATE * 3 < e)

    async def test_long_sentence_chunking_and_real_repetition_preserved(self):
        # Overlap stitching deduplicates ONLY the overlap anchor.
        stitched = stitch_overlap_texts(
            "第一部分介绍连续性，第二部分证明",
            "第二部分证明介值定理。",
        )
        self.assertEqual(stitched, "第一部分介绍连续性，第二部分证明介值定理。")

        # Real repetition inside a chunk is preserved.
        rep = stitch_overlap_texts("这个很重要，这个很重要。", "接下来看例题。")
        self.assertEqual(rep.count("这个很重要"), 2)

        # Long (>20s) span splits into overlapping chunks <= 20s each.
        doc = FakeDocument()
        total = SAMPLE_RATE * 34
        doc.add("s1", "长句", 0, total)
        spans = []

        def read_audio(s, e):
            spans.append((s, e))
            return bytes((e - s) * 2)

        async def qwen(pcm, hint):
            return ("前面讲连续性，中间讲介值定理" if len(spans) == 1 else "中间讲介值定理，最后讲应用。"), False, False

        eng = CorrectorEngine(
            doc, qwen, read_audio,
            config={"max_relisten_seconds": 20.0, "relisten_overlap_seconds": 2.5},
        )
        text, is_echo, failed = await eng._transcribe_span(0, total, None)
        self.assertFalse(failed)
        self.assertFalse(is_echo)
        self.assertGreaterEqual(len(spans), 2)
        for s, e in spans:
            self.assertLessEqual((e - s) / SAMPLE_RATE, 20.0)
        self.assertEqual(text.count("中间讲介值定理"), 1)
        self.assertIn("最后讲应用", text)

    async def test_retry_cap_locks_disputed_complete_but_never_forces_incomplete(self):
        # High-risk number disagreement marks suspect/uncertain without looping identical audio+hint.
        doc_c = FakeDocument()
        doc_c.add("s1", "答案是3", 0, SAMPLE_RATE * 3)
        doc_c.add("s2", "下一句开始", SAMPLE_RATE * 3, SAMPLE_RATE * 6)
        s1_calls = [0]

        async def qwen_risk(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 6 and pcm == bytes(SAMPLE_RATE * 6):
                s1_calls[0] += 1
                return "答案是4。", False, False
            return "下一句开始。", False, False

        eng_c = CorrectorEngine(
            doc_c, qwen_risk, lambda s, e: bytes((e - s) * 2),
            config={"max_relisten_per_segment": 3, "min_unfinalized_window_seconds": 0.0, "max_unfinalized_window_seconds": 0.0},
        )
        await eng_c.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 6), "答案是3",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 1.0, True, 0.8),
        )
        await eng_c.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6 + 2), "下一句开始",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 1.0, True, 0.8),
        )
        await eng_c.drain()
        s1 = doc_c.get_segment("s1")
        self.assertTrue(s1.uncertain)
        self.assertEqual(s1_calls[0], 1)  # never loops identical audio + hint
        self.assertLessEqual(s1.relisten_count, 3)

        # Incomplete clause NEVER finalized or forced to period even at retry cap.
        doc_i = FakeDocument()
        doc_i.add("s1", "第一个条件是", 0, SAMPLE_RATE * 3, relisten_count=5, state="provisional")
        eng_i = CorrectorEngine(
            doc_i, lambda pcm, hint: _async_val(("第一个条件是。", False, False)),
            lambda s, e: bytes((e - s) * 2),
            config={"max_relisten_per_segment": 3},
        )
        await eng_i.on_long_silence(20.0)
        failed_ids = await eng_i.on_save_finalize()
        self.assertEqual(failed_ids, [])
        self.assertNotEqual(doc_i.get_segment("s1").state, "finalized")
        self.assertFalse(doc_i.get_segment("s1").text.endswith("。"))

    async def test_pause_continuation_topic_shift_and_user_touched_boundary(self):
        # 1. Incomplete + clear continuation -> merge without cross-pause audio read.
        doc1 = FakeDocument()
        doc1.add("s1", "如果这个函数", 0, SAMPLE_RATE * 3, state="provisional", valid_passes=1)
        doc1.pause_markers.append(FakeMarker(sample_offset=SAMPLE_RATE * 3, reason="manual"))
        eng1 = CorrectorEngine(
            doc1,
            lambda pcm, hint: _async_val(("在零点连续，那么它有界。", False, False)),
            lambda s, e: (_ for _ in ()).throw(AssertionError("must not read audio across pause")),
        )
        await eng1.on_pause_boundary(SAMPLE_RATE * 3, "manual")
        doc1.add("s2", "在零点连续，那么它有界", SAMPLE_RATE * 3, SAMPLE_RATE * 6)
        await eng1.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6), "在零点连续，那么它有界",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 0.7, True, 0.8),
            after_pause_marker=True,
        )
        self.assertEqual(doc1.rendered_text(), "如果这个函数在零点连续，那么它有界。")
        self.assertEqual(doc1.breaks, 0)

        # 2. Incomplete + topic shift -> freeze pre-pause + insert paragraph break.
        doc2 = FakeDocument()
        doc2.add("s1", "如果这个函数", 0, SAMPLE_RATE * 3, state="provisional", valid_passes=1)
        doc2.pause_markers.append(FakeMarker(sample_offset=SAMPLE_RATE * 3, reason="manual"))
        eng2 = CorrectorEngine(
            doc2,
            lambda pcm, hint: _async_val(("接下来我们看第二题。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng2.on_pause_boundary(SAMPLE_RATE * 3, "manual")
        doc2.add("s2", "接下来我们看第二题", SAMPLE_RATE * 3, SAMPLE_RATE * 6)
        await eng2.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6), "接下来我们看第二题",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 0.7, True, 0.8),
            after_pause_marker=True,
        )
        self.assertEqual(doc2.get_segment("s1").state, "finalized")
        self.assertEqual(doc2.get_segment("s1").text, "如果这个函数")
        self.assertEqual(doc2.breaks, 1)
        self.assertIn("\n", doc2.rendered_text())

        # 3. user_touched_boundary=True -> never merge even if continuation.
        doc3 = FakeDocument()
        doc3.add(
            "s1", "如果这个函数", 0, SAMPLE_RATE * 3,
            state="provisional", valid_passes=1, user_touched_boundary=True,
        )
        doc3.pause_markers.append(FakeMarker(sample_offset=SAMPLE_RATE * 3, reason="manual"))
        eng3 = CorrectorEngine(
            doc3,
            lambda pcm, hint: _async_val(("在零点连续，那么它有界。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng3.on_pause_boundary(SAMPLE_RATE * 3, "manual")
        self.assertEqual(doc3.breaks, 1)
        self.assertEqual(doc3.get_segment("s1").state, "finalized")

    async def test_long_silence_preserves_valid_passes_and_uncertain_flag(self):
        doc = FakeDocument()
        doc.add("s1", "结论是相等的。", 0, SAMPLE_RATE * 3, state="suspect", valid_passes=1, uncertain=True)
        doc.add("s2", "第二个条件是", SAMPLE_RATE * 3, SAMPLE_RATE * 6, state="provisional", valid_passes=1)
        eng = CorrectorEngine(
            doc,
            lambda pcm, hint: _async_val(("", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng.on_long_silence(16.0)
        self.assertEqual(doc.get_segment("s1").state, "finalized")
        self.assertTrue(doc.get_segment("s1").uncertain)
        self.assertEqual(doc.get_segment("s1").valid_passes, 1)
        self.assertNotEqual(doc.get_segment("s2").state, "finalized")
        self.assertFalse(doc.get_segment("s2").text.endswith("。"))

    async def test_save_finalize_stops_revisions_and_reports_failed_segments(self):
        doc = FakeDocument()
        doc.add("s1", "这是完整的句子。", 0, SAMPLE_RATE * 3, state="provisional", valid_passes=1)
        doc.add("s2", "失败片段保留", SAMPLE_RATE * 3, SAMPLE_RATE * 5, state="suspect", failed=True, uncertain=True)
        doc.add("s3", "如果这个函数", SAMPLE_RATE * 5, SAMPLE_RATE * 7, state="provisional", valid_passes=1)
        retry_calls = []

        async def qwen_fail(pcm, hint):
            retry_calls.append((len(pcm), hint))
            return "", False, True

        eng = CorrectorEngine(doc, qwen_fail, lambda s, e: bytes((e - s) * 2))
        eng._enqueue_relisten(["s3"], reason="pending_before_save")
        failed_ids = await eng.on_save_finalize()
        self.assertEqual(failed_ids, ["s2"])
        self.assertEqual(retry_calls, [(SAMPLE_RATE * 4, None)])  # retried once with context_hint=None
        self.assertEqual(doc.get_segment("s1").state, "finalized")
        self.assertNotEqual(doc.get_segment("s2").state, "finalized")
        self.assertNotEqual(doc.get_segment("s3").state, "finalized")
        self.assertEqual(eng.pending_job_count, 0)
        await eng.drain()  # must be a no-op after save

    async def test_save_retry_does_not_overwrite_more_recent_work(self):
        for change in ("audio", "text", "version", "recovered", "conflict", "closed"):
            with self.subTest(change=change):
                doc = FakeDocument()
                doc.add("s1", "原来文字", 0, SAMPLE_RATE * 3, state="suspect", failed=True)

                async def delayed(pcm, hint):
                    seg = doc.get_segment("s1")
                    if change == "audio":
                        seg.sample_start += 1600
                    elif change == "text":
                        seg.text = "修改文字"
                    elif change == "version":
                        seg.asr_version += 1
                    elif change == "recovered":
                        seg.failed = False
                    elif change == "conflict":
                        seg.edit_conflict = True
                    else:
                        engine._closed = True
                    return "过期的转写。", False, False

                engine = CorrectorEngine(doc, delayed, lambda a, b: bytes((b - a) * 2))
                failed = await engine.on_save_finalize()
                self.assertEqual(failed, [] if change == "recovered" else ["s1"])
                self.assertEqual(doc.rendered_text(), "修改文字" if change == "text" else "原来文字")
                self.assertEqual(doc.get_segment("s1").valid_passes, 0)

    async def test_save_retry_rechecks_the_queue_before_reading_more_audio(self):
        doc = FakeDocument()
        for i in range(2):
            doc.add(str(i), "待补救", i * SAMPLE_RATE, (i + 1) * SAMPLE_RATE,
                    state="suspect", failed=True)

        async def resolve(pcm, hint):
            doc.get_segment("1").failed = False
            return "已经完成。", False, False

        read = Mock(return_value=bytes(SAMPLE_RATE * 2))
        engine = CorrectorEngine(doc, resolve, read)
        self.assertEqual(await engine.on_save_finalize(), [])
        read.assert_called_once_with(0, SAMPLE_RATE)
        self.assertEqual(doc.get_segment("1").text, "待补救")

    async def test_save_finalize_recovers_failed_segment_on_retry(self):
        doc = FakeDocument()
        doc.add("s1", "旧草稿文字", 0, SAMPLE_RATE * 3, state="suspect", failed=True, uncertain=True)
        eng = CorrectorEngine(
            doc,
            lambda pcm, hint: _async_val(("恢复后的完整句子。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        failed_ids = await eng.on_save_finalize()
        self.assertEqual(failed_ids, [])
        self.assertEqual(doc.get_segment("s1").text, "恢复后的完整句子。")
        self.assertFalse(doc.get_segment("s1").failed)
        self.assertEqual(doc.get_segment("s1").state, "finalized")

    async def test_clean_qwen_pass_avoids_blind_dispute_and_flags_high_risk(self):
        # Minor wording diff between draft and Qwen -> provisional, uncertain=False, 0 retries.
        doc = FakeDocument()
        doc.add("s1", "那时候呢这个大家都很认真", 0, SAMPLE_RATE * 3)
        calls = []

        async def qwen(pcm, hint):
            calls.append(hint)
            return "那时候呢，大家都很认真。", False, False

        eng = CorrectorEngine(doc, qwen, lambda s, e: bytes((e - s) * 2))
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 6), "那时候呢这个大家都很认真",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 1.0, True, 0.8),
        )
        await eng.drain()
        self.assertEqual(calls, [None])
        self.assertEqual(doc.get_segment("s1").state, "provisional")
        self.assertFalse(doc.get_segment("s1").uncertain)

        # Severe truncation -> suspect, uncertain=True.
        doc2 = FakeDocument()
        doc2.add("s1", "这是一段很长很长的课堂讲解内容至少二十个字", 0, SAMPLE_RATE * 5)
        eng2 = CorrectorEngine(
            doc2, lambda pcm, hint: _async_val(("这是一段。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng2.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 10), "这是一段很长很长的课堂讲解内容至少二十个字",
            SegmentCutInfo(0, SAMPLE_RATE * 5, "silence", 1.0, True, 0.8),
        )
        self.assertEqual(doc2.get_segment("s1").state, "suspect")
        self.assertTrue(doc2.get_segment("s1").uncertain)
        self.assertTrue(doc2.get_segment("s1").text.endswith("至少二十个字"))
        self.assertEqual(doc2.get_segment("s1").valid_passes, 0)
        self.assertEqual(await eng2.on_save_finalize(), ["s1"])
        self.assertTrue(doc2.get_segment("s1").text.endswith("至少二十个字"))

        # Negation polarity flip -> suspect, uncertain=True.
        doc3 = FakeDocument()
        doc3.add("s1", "这个结论是正确的", 0, SAMPLE_RATE * 3)
        eng3 = CorrectorEngine(
            doc3, lambda pcm, hint: _async_val(("这个结论不是正确的。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng3.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 6), "这个结论是正确的",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 1.0, True, 0.8),
        )
        self.assertEqual(doc3.get_segment("s1").state, "suspect")
        self.assertTrue(doc3.get_segment("s1").uncertain)

    def test_truncation_needs_a_long_diverse_anchored_draft(self):
        draft = "从这个例子能看到两个重要的结论请做笔记"
        self.assertTrue(_is_truncated_edge(draft, "从这个例子，"))
        self.assertTrue(_is_truncated_edge(draft, "请做笔记。"))
        self.assertFalse(_is_truncated_edge(draft, "重要的结论"))
        self.assertFalse(_is_truncated_edge(draft, "完全不同的结论。"))
        self.assertFalse(_is_truncated_edge(draft, "从这个例子能看到两个。"))
        self.assertFalse(_is_truncated_edge("请做笔记" + "好的" * 10, "请做笔记"))
        self.assertFalse(_is_truncated_edge(draft * 3, "从这个例子"))

    async def test_truncated_first_pass_can_recover_on_save(self):
        doc = FakeDocument()
        samples = 6 * SAMPLE_RATE
        draft = "大家先看第一行然后想一想应该用哪条公式"
        doc.add("a", draft, 0, samples)
        outputs = iter(["哪条公式。", "大家先看第一行，然后想一想，应该用哪条公式。"])

        async def recognize(pcm, hint):
            return next(outputs), False, False

        engine = CorrectorEngine(doc, recognize, lambda s, e: bytes((e - s) * 2))
        info = SegmentCutInfo(0, samples, "silence", 0.5, True, 0.8)
        await engine.on_segment_cut("a", bytes(2 * samples), draft, info)
        self.assertEqual(doc.get_segment("a").text, draft)
        self.assertTrue(doc.get_segment("a").failed)
        self.assertEqual(await engine.on_save_finalize(), [])
        self.assertFalse(doc.get_segment("a").failed)
        self.assertEqual(doc.get_segment("a").valid_passes, 1)
        self.assertIn("想一想，应该", doc.get_segment("a").text)

    async def test_benign_short_clip_and_pure_silence_do_not_fail_or_dangle(self):
        # 0.6s "嗯" echo/empty -> benign fallback, failed=False, uncertain=True.
        doc = FakeDocument()
        doc.add("s1", "嗯", 0, int(SAMPLE_RATE * 0.6), state="pending_correction")
        eng = CorrectorEngine(
            doc, lambda pcm, hint: _async_val(("", True, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng.on_segment_cut(
            "s1", bytes(int(SAMPLE_RATE * 0.6 * 2)), "嗯",
            SegmentCutInfo(0, int(SAMPLE_RATE * 0.6), "pause", 0.1, True, 0.5),
        )
        s1 = doc.get_segment("s1")
        self.assertEqual(s1.state, "provisional")
        self.assertTrue(s1.uncertain)
        self.assertFalse(s1.failed)
        self.assertEqual(await eng.on_save_finalize(), [])

        # Pure silence empty cut -> finalized with text="", no stuck pending_correction.
        doc2 = FakeDocument()
        doc2.add("s37", "", 0, SAMPLE_RATE * 2, state="pending_correction")
        eng2 = CorrectorEngine(
            doc2, lambda pcm, hint: _async_val(("", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng2.on_segment_cut(
            "s37", bytes(SAMPLE_RATE * 4), "",
            SegmentCutInfo(0, SAMPLE_RATE * 2, "finalize", 2.0, False, 0.0),
        )
        s37 = doc2.get_segment("s37")
        self.assertEqual(s37.state, "finalized")
        self.assertEqual(s37.text, "")
        self.assertFalse(s37.failed)

    async def test_focused_boundary_relisten_window_and_2unit_patch(self):
        doc = FakeDocument()
        doc.add("s1", "我们今天讨论一个问题，就是为什么中国共产党", 0, SAMPLE_RATE * 15)
        read_spans = []
        hints = []

        def read_audio(s, e):
            read_spans.append((s, e))
            return bytes((e - s) * 2)

        async def qwen(pcm, hint):
            hints.append(hint)
            if len(pcm) == SAMPLE_RATE * 8 * 2:
                return "一个问题，就是为什么？中国共产党能够在抗日战争中", False, False
            if len(pcm) == SAMPLE_RATE * 15 * 2:
                return "我们今天讨论一个问题，就是为什么中国共产党", False, False
            return "能够在抗日战争中取得胜利。", False, False

        eng = CorrectorEngine(doc, qwen, read_audio)
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 15 * 2), "我们今天讨论一个问题，就是为什么中国共产党",
            SegmentCutInfo(0, SAMPLE_RATE * 15, "max_duration", 0.0, True, 0.9),
        )
        doc.add("s2", "能够在抗日战争中取得胜利。", SAMPLE_RATE * 15, SAMPLE_RATE * 30)
        await eng.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 15 * 2 + 2), "能够在抗日战争中取得胜利",
            SegmentCutInfo(SAMPLE_RATE * 15, SAMPLE_RATE * 30, "silence", 1.0, True, 0.9),
        )
        await eng.drain()

        # Focused [cut - 4s, cut + 4s] = [11s, 19s], clean context_hint=None.
        self.assertEqual(read_spans, [(SAMPLE_RATE * 11, SAMPLE_RATE * 19)])
        self.assertTrue(all(h is None for h in hints))
        self.assertEqual(doc.get_segment("s1").text, "我们今天讨论一个问题，就是为什么？")
        self.assertEqual(doc.get_segment("s2").text, "中国共产党能够在抗日战争中取得胜利。")
        self.assertEqual(len(eng.boundary_revisions), 1)
        self.assertEqual(eng.boundary_revisions[0]["mode"], "patch_2unit")

    async def test_dynamic_retention_window_and_autoscale(self):
        # Default 35s window keeps s1 provisional at 20s and finalizes at 50s.
        doc = FakeDocument()
        doc.add("s1", "第一句是完整的。", 0, SAMPLE_RATE * 10)
        eng = CorrectorEngine(
            doc, lambda pcm, hint: _async_val(("第一句是完整的。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 20), "第一句是完整的",
            SegmentCutInfo(0, SAMPLE_RATE * 10, "silence", 1.2, True, 0.8),
        )
        doc.add("s2", "第二句也是完整的。", SAMPLE_RATE * 10, SAMPLE_RATE * 25)
        eng.correct_fn = lambda pcm, hint: _async_val(("第二句也是完整的。", False, False))
        await eng.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 30), "第二句也是完整的",
            SegmentCutInfo(SAMPLE_RATE * 10, SAMPLE_RATE * 25, "silence", 1.2, True, 0.8),
        )
        self.assertEqual(doc.get_segment("s1").state, "provisional")

        doc.add("s3", "第三句到达后超出窗口。", SAMPLE_RATE * 25, SAMPLE_RATE * 50)
        eng.correct_fn = lambda pcm, hint: _async_val(("第三句到达后超出窗口。", False, False))
        await eng.on_segment_cut(
            "s3", bytes(SAMPLE_RATE * 50), "第三句到达后超出窗口",
            SegmentCutInfo(SAMPLE_RATE * 25, SAMPLE_RATE * 50, "silence", 1.2, True, 0.8),
        )
        self.assertEqual(doc.get_segment("s1").state, "finalized")

        # Auto-scale when max_segment_seconds < 5.0.
        eng_short = CorrectorEngine(
            FakeDocument(), lambda pcm, hint: _async_val(("", False, False)),
            lambda s, e: b"", config={"max_segment_seconds": 2.0},
        )
        self.assertEqual(eng_short.min_unfinalized_window_seconds, 4.0)

        # Uncertain complete segment stays open before 90s, then finalizes at >= 90s preserving uncertain=True.
        doc_u = FakeDocument()
        doc_u.add("s1", "这个结论是3。", 0, SAMPLE_RATE * 10)
        eng_u = CorrectorEngine(
            doc_u, lambda pcm, hint: _async_val(("这个结论是4。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng_u.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 20), "这个结论是3",
            SegmentCutInfo(0, SAMPLE_RATE * 10, "silence", 1.2, True, 0.8),
        )
        self.assertTrue(doc_u.get_segment("s1").uncertain)
        doc_u.add("s2", "后面继续讲课。", SAMPLE_RATE * 10, SAMPLE_RATE * 60)
        eng_u.correct_fn = lambda pcm, hint: _async_val(("后面继续讲课。", False, False))
        await eng_u.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 100), "后面继续讲课",
            SegmentCutInfo(SAMPLE_RATE * 10, SAMPLE_RATE * 60, "silence", 1.2, True, 0.8),
        )
        await eng_u.drain()
        self.assertNotEqual(doc_u.get_segment("s1").state, "finalized")  # age=50s < 90s
        doc_u.add("s3", "讲到很久之后。", SAMPLE_RATE * 60, SAMPLE_RATE * 105)
        eng_u.correct_fn = lambda pcm, hint: _async_val(("讲到很久之后。", False, False))
        await eng_u.on_segment_cut(
            "s3", bytes(SAMPLE_RATE * 90), "讲到很久之后",
            SegmentCutInfo(SAMPLE_RATE * 60, SAMPLE_RATE * 105, "silence", 1.2, True, 0.8),
        )
        self.assertEqual(doc_u.get_segment("s1").state, "finalized")  # age=95s >= 90s
        self.assertTrue(doc_u.get_segment("s1").uncertain)

    async def test_on_long_silence_cutoff_and_state_protection(self):
        doc = FakeDocument()
        doc.add("s_draft", "草稿完整句子。", 0, SAMPLE_RATE * 2, state="draft")
        doc.add("s_pend", "等待纠错句子。", SAMPLE_RATE * 2, SAMPLE_RATE * 4, state="pending_correction")
        doc.add("s_prov_ok", "已纠错完成。", SAMPLE_RATE * 4, SAMPLE_RATE * 6, state="provisional", valid_passes=1)
        doc.add("s_after_cut", "静默后新语音。", SAMPLE_RATE * 6, SAMPLE_RATE * 8, state="provisional", valid_passes=1)
        eng = CorrectorEngine(doc, lambda pcm, hint: _async_val(("", False, False)), lambda s, e: b"")

        await eng.on_long_silence(16.0, cutoff_sample=SAMPLE_RATE * 6)

        self.assertEqual(doc.get_segment("s_draft").state, "draft")
        self.assertEqual(doc.get_segment("s_pend").state, "pending_correction")
        self.assertEqual(doc.get_segment("s_prov_ok").state, "finalized")
        self.assertEqual(doc.get_segment("s_after_cut").state, "provisional")

    async def test_retract_internal_false_period_on_cut_and_long_silence(self):
        # On segment cut.
        doc = FakeDocument()
        doc.add("s1", "我们先看这个函数。的图像。", 0, SAMPLE_RATE * 4)
        eng = CorrectorEngine(
            doc, lambda pcm, hint: _async_val(("我们先看这个函数。的图像。", False, False)),
            lambda s, e: bytes((e - s) * 2),
        )
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 8), "我们先看这个函数。的图像。",
            SegmentCutInfo(0, SAMPLE_RATE * 4, "silence", 1.2, True, 0.8),
        )
        self.assertEqual(doc.get_segment("s1").text, "我们先看这个函数的图像。")

        # On long silence for pre-existing provisional segment (when user did not touch boundary).
        doc2 = FakeDocument()
        doc2.add("s1", "我们先看这个函数。的图像。", 0, SAMPLE_RATE * 4, state="provisional", valid_passes=1)
        doc2.add("s2", "我们先看这个函数。的图像。", SAMPLE_RATE * 4, SAMPLE_RATE * 8, state="provisional", valid_passes=1, user_touched_boundary=True)
        eng2 = CorrectorEngine(doc2, lambda pcm, hint: _async_val(("", False, False)), lambda s, e: b"")
        await eng2.on_long_silence(16.0)
        self.assertEqual(doc2.get_segment("s1").text, "我们先看这个函数的图像。")
        self.assertEqual(doc2.get_segment("s1").state, "finalized")
        self.assertEqual(doc2.get_segment("s2").text, "我们先看这个函数。的图像。")

    async def test_on_long_silence_intra_segment_prefix_split(self):
        doc = FakeDocument()
        text = "这道题有两个已知条件。第一个条件是"
        doc.add("s1", text, 0, SAMPLE_RATE * 10, state="provisional", valid_passes=1)
        eng = CorrectorEngine(doc, lambda pcm, hint: _async_val(("", False, False)), lambda s, e: b"")

        await eng.on_long_silence(16.0)

        self.assertEqual(len(doc.segments), 2)
        prefix_seg, tail_seg = doc.segments[0], doc.segments[1]
        self.assertEqual(prefix_seg.id, "s1")
        self.assertEqual(prefix_seg.text, "这道题有两个已知条件。")
        self.assertEqual(prefix_seg.state, "finalized")
        self.assertNotEqual(tail_seg.id, "s1")
        self.assertEqual(tail_seg.text, "第一个条件是")
        self.assertEqual(tail_seg.state, "provisional")
        self.assertEqual(prefix_seg.sample_start, 0)
        self.assertEqual(prefix_seg.sample_end, tail_seg.sample_start)
        self.assertEqual(tail_seg.sample_end, SAMPLE_RATE * 10)
        self.assertGreater(prefix_seg.sample_end, 0)
        self.assertLess(prefix_seg.sample_end, SAMPLE_RATE * 10)

        # Does NOT split if user edit straddles the split boundary.
        doc2 = FakeDocument()
        doc2.add(
            "s1", text, 0, SAMPLE_RATE * 10,
            state="provisional", valid_passes=1,
            user_edits=[{"old_text": "。第", "new_text": "。第", "start_hint": 10, "end_hint": 12}],
        )
        eng2 = CorrectorEngine(doc2, lambda pcm, hint: _async_val(("", False, False)), lambda s, e: b"")
        await eng2.on_long_silence(16.0)
        self.assertEqual(len(doc2.segments), 1)
        self.assertEqual(doc2.segments[0].state, "provisional")

    async def test_pause_state_persistence_and_empty_post_pause_cut(self):
        doc = FakeDocument()
        doc.add("s1", "如果这个函数", 0, SAMPLE_RATE * 3, state="provisional", valid_passes=1)
        doc.pause_markers.append(FakeMarker(sample_offset=SAMPLE_RATE * 3, reason="manual"))
        eng1 = CorrectorEngine(doc, lambda pcm, hint: _async_val(("", False, False)), lambda s, e: b"")
        await eng1.on_pause_boundary(SAMPLE_RATE * 3, "manual")
        self.assertTrue(eng1.has_pending_pause_continuation())
        saved_state = eng1.get_pause_state()
        self.assertEqual(saved_state, {"paused_pre_seg_id": "s1"})

        # Simulate restart with a new CorrectorEngine instance.
        eng2 = CorrectorEngine(
            doc,
            lambda pcm, hint: _async_val(("在零点连续，那么它有界。", False, False)),
            lambda s, e: b"",
        )
        eng2.restore_pause_state(saved_state)
        self.assertTrue(eng2.has_pending_pause_continuation())

        # Empty/punct-only post-pause cut must NOT clear _paused_pre_seg_id.
        doc.add("s_empty", "。。。", SAMPLE_RATE * 3, SAMPLE_RATE * 4)
        eng2.correct_fn = lambda pcm, hint: _async_val(("。。。", False, False))
        await eng2.on_segment_cut(
            "s_empty", bytes(SAMPLE_RATE * 2), "",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 4, "silence", 0.5, False, 0.0),
            after_pause_marker=True,
        )
        self.assertTrue(eng2.has_pending_pause_continuation())

        # Substantive post-pause segment consumes _paused_pre_seg_id and merges cleanly.
        doc.add("s2", "在零点连续，那么它有界", SAMPLE_RATE * 4, SAMPLE_RATE * 7)
        eng2.correct_fn = lambda pcm, hint: _async_val(("在零点连续，那么它有界。", False, False))
        await eng2.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6), "在零点连续，那么它有界",
            SegmentCutInfo(SAMPLE_RATE * 4, SAMPLE_RATE * 7, "silence", 0.7, True, 0.8),
            after_pause_marker=True,
        )
        self.assertFalse(eng2.has_pending_pause_continuation())
        self.assertIn("如果这个函数在零点连续，那么它有界。", doc.rendered_text())

        # User adds period during pause AFTER on_pause_boundary ran -> must NOT merge!
        doc_u = FakeDocument()
        doc_u.add("s1", "如果这个函数", 0, SAMPLE_RATE * 3, state="provisional", valid_passes=1)
        doc_u.pause_markers.append(FakeMarker(sample_offset=SAMPLE_RATE * 3, reason="manual"))
        eng_u = CorrectorEngine(
            doc_u,
            lambda pcm, hint: _async_val(("在零点连续。", False, False)),
            lambda s, e: b"",
        )
        await eng_u.on_pause_boundary(SAMPLE_RATE * 3, "manual")
        doc_u.get_segment("s1").text = "如果这个函数。"
        doc_u.add("s2", "在零点连续", SAMPLE_RATE * 3, SAMPLE_RATE * 6)
        await eng_u.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 6), "在零点连续",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 0.7, True, 0.8),
            after_pause_marker=True,
        )
        self.assertEqual(doc_u.breaks, 1)
        self.assertEqual(doc_u.get_segment("s1").state, "finalized")

    async def test_deferred_high_risk_relisten_with_new_context(self):
        doc = FakeDocument()
        doc.add("s1", "答案是3。", 0, SAMPLE_RATE * 3)
        read_spans = []

        def read_audio(s, e):
            read_spans.append((s, e))
            return bytes((e - s) * 2)

        async def qwen(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 3 * 2:
                return "答案是4。", False, False
            if len(pcm) == SAMPLE_RATE * 6 * 2:
                return "答案是3。下一句开始讲解。", False, False
            return "下一句开始讲解。", False, False

        eng = CorrectorEngine(doc, qwen, read_audio)
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 3 * 2), "答案是3",
            SegmentCutInfo(0, SAMPLE_RATE * 3, "silence", 1.2, True, 0.8),
        )
        self.assertEqual(doc.get_segment("s1").state, "suspect")
        self.assertTrue(doc.get_segment("s1").uncertain)
        self.assertIn("s1", eng._deferred_high_risk_ids)

        # Subsequent segment provides new acoustic context -> triggers expanded window [0, 6s].
        doc.add("s2", "下一句开始讲解。", SAMPLE_RATE * 3, SAMPLE_RATE * 6)
        await eng.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 3 * 2 + 2), "下一句开始讲解",
            SegmentCutInfo(SAMPLE_RATE * 3, SAMPLE_RATE * 6, "silence", 1.2, True, 0.8),
        )
        await eng.drain()
        self.assertIn((0, SAMPLE_RATE * 6), read_spans)
        self.assertNotIn("s1", eng._deferred_high_risk_ids)
        self.assertEqual(doc.get_segment("s1").text, "答案是3。")

    async def test_partial_relisten_does_not_inflate_valid_passes_or_overwrite_uncorroborated_words(self):
        # 1. Partial window with uncorroborated high-risk number change ("3" -> "4") keeps "3",
        #    applies only boundary punct change (retracting false period), marks uncertain=True,
        #    and does NOT increment valid_passes.
        doc = FakeDocument()
        doc.add("s1", "前面铺垫很长的内容然后写的是3。", 0, SAMPLE_RATE * 15)
        read_spans = []

        def read_audio(s, e):
            read_spans.append((s, e))
            return bytes((e - s) * 2)

        async def qwen(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 8 * 2:
                return "内容然后写的是4个已知条件非常重要", False, False
            if len(pcm) == SAMPLE_RATE * 15 * 2:
                return "前面铺垫很长的内容然后写的是3。", False, False
            return "个已知条件非常重要的推导步骤。", False, False

        eng = CorrectorEngine(doc, qwen, read_audio)
        await eng.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 15 * 2), "前面铺垫很长的内容然后写的是3",
            SegmentCutInfo(0, SAMPLE_RATE * 15, "max_duration", 0.0, True, 0.9),
        )
        doc.add("s2", "个已知条件非常重要的推导步骤。", SAMPLE_RATE * 15, SAMPLE_RATE * 30)
        await eng.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 15 * 2 + 2), "个已知条件非常重要的推导步骤",
            SegmentCutInfo(SAMPLE_RATE * 15, SAMPLE_RATE * 30, "silence", 1.0, True, 0.9),
        )
        await eng.drain()
        self.assertEqual(read_spans, [(SAMPLE_RATE * 11, SAMPLE_RATE * 19)])
        s1 = doc.get_segment("s1")
        s2 = doc.get_segment("s2")
        self.assertIn("3", s1.text)
        self.assertNotIn("4", s1.text)
        self.assertFalse(s1.text.endswith("。"))
        self.assertTrue(s1.uncertain)
        self.assertEqual(s1.valid_passes, 1)
        self.assertEqual(s2.valid_passes, 1)
        self.assertTrue(eng.boundary_revisions[0]["word_change_blocked"])

        # 2. Anchor-alignment fallback NEVER increments valid_passes.
        doc_fb = FakeDocument()
        doc_fb.add("s1", "这一段前面有很多字非常长所以只听末尾。", 0, SAMPLE_RATE * 15)

        async def qwen_fb(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 8 * 2:
                return "完全无法对齐的短文本。", False, False
            if len(pcm) == SAMPLE_RATE * 15 * 2:
                return "这一段前面有很多字非常长所以只听末尾。", False, False
            return "后面也有很多字非常长。", False, False

        eng_fb = CorrectorEngine(doc_fb, qwen_fb, lambda s, e: bytes((e - s) * 2))
        await eng_fb.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 15 * 2), "这一段前面有很多字非常长所以只听末尾",
            SegmentCutInfo(0, SAMPLE_RATE * 15, "max_duration", 0.0, True, 0.9),
        )
        doc_fb.add("s2", "后面也有很多字非常长。", SAMPLE_RATE * 15, SAMPLE_RATE * 30)
        await eng_fb.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 15 * 2 + 2), "后面也有很多字非常长",
            SegmentCutInfo(SAMPLE_RATE * 15, SAMPLE_RATE * 30, "silence", 1.0, True, 0.9),
        )
        await eng_fb.drain()
        self.assertEqual(doc_fb.get_segment("s1").valid_passes, 1)

        # 3. Corroborated high-risk word change (matches Paraformer draft) IS allowed.
        doc_cor = FakeDocument()
        doc_cor.add("s1", "前面铺垫很长的内容然后写的是4。", 0, SAMPLE_RATE * 15)

        async def qwen_cor(pcm, hint):
            if len(pcm) == SAMPLE_RATE * 8 * 2:
                return "内容然后写的是4个已知条件非常重要", False, False
            if len(pcm) == SAMPLE_RATE * 15 * 2:
                return "前面铺垫很长的内容然后写的是3。", False, False
            return "个已知条件非常重要的推导步骤。", False, False

        eng_cor = CorrectorEngine(doc_cor, qwen_cor, lambda s, e: bytes((e - s) * 2))
        await eng_cor.on_segment_cut(
            "s1", bytes(SAMPLE_RATE * 15 * 2), "前面铺垫很长的内容然后写的是4",
            SegmentCutInfo(0, SAMPLE_RATE * 15, "max_duration", 0.0, True, 0.9),
        )
        doc_cor.add("s2", "个已知条件非常重要的推导步骤。", SAMPLE_RATE * 15, SAMPLE_RATE * 30)
        await eng_cor.on_segment_cut(
            "s2", bytes(SAMPLE_RATE * 15 * 2 + 2), "个已知条件非常重要的推导步骤",
            SegmentCutInfo(SAMPLE_RATE * 15, SAMPLE_RATE * 30, "silence", 1.0, True, 0.9),
        )
        await eng_cor.drain()
        self.assertIn("4", doc_cor.get_segment("s1").text)
        self.assertFalse(eng_cor.boundary_revisions[0]["word_change_blocked"])

    async def test_live_user_edit_not_duplicated_across_qwen_and_boundary_relisten(self):
        """Regression for Bug #1: last_asr_text must never be polluted by user-merged seg.text."""
        from document import LectureDocument

        cases = [
            # (label, relisten_text, expected_mode)
            (
                "patch_2unit_changed",
                "课程建设四大思路，但是李教授找到了一条研究新道路。后来大家",
                "patch_2unit",
            ),
            (
                "boundary_confirmed_unchanged",
                "课程建设四大思路，但是李教授找到了一条研究新道路。后来大家继续",
                None,
            ),
            (
                "anchor_fallback",
                "完全无法对齐的短文本。",
                None,
            ),
        ]
        for label, relisten_out, expected_mode in cases:
            with self.subTest(label=label):
                doc = LectureDocument(lecture_id=f"bug1_{label}")
                doc.update_draft("seg_0001", 0, SAMPLE_RATE * 15, "建设是大思件但是")
                base_ver = doc.doc_version
                status, _ = doc.apply_client_edit(
                    f"e_{label}",
                    base_ver,
                    [{
                        "start": 3,
                        "end": 5,
                        "old_text": "大思",
                        "new_text": "大思【手改】",
                    }],
                )
                self.assertEqual(status, "applied")
                self.assertEqual(doc.get_segment("seg_0001").text, "建设是大思【手改】件但是")
                self.assertNotIn("【手改】", doc.get_segment("seg_0001").last_asr_text)

                def read_audio(s, e):
                    return bytes((e - s) * 2)

                async def qwen(pcm, hint):
                    if len(pcm) == SAMPLE_RATE * 8 * 2:
                        return relisten_out, False, False
                    if len(pcm) == SAMPLE_RATE * 15 * 2:
                        return "课程建设四大思路，但是李教授找到了一条研究新道路", False, False
                    return "后来大家继续深入讨论这个问题。", False, False

                eng = CorrectorEngine(doc, qwen, read_audio)
                await eng.on_segment_cut(
                    "seg_0001", bytes(SAMPLE_RATE * 15 * 2), "建设是大思件但是",
                    SegmentCutInfo(0, SAMPLE_RATE * 15, "max_duration", 0.0, True, 0.9),
                )
                s1_after_cut = doc.get_segment("seg_0001")
                self.assertEqual(s1_after_cut.text.count("【手改】"), 1)
                self.assertNotIn("【手改】", s1_after_cut.last_asr_text)

                doc.update_draft("seg_0002", SAMPLE_RATE * 15, SAMPLE_RATE * 30, "后来大家继续深入讨论这个问题")
                await eng.on_segment_cut(
                    "seg_0002", bytes(SAMPLE_RATE * 15 * 2 + 2), "后来大家继续深入讨论这个问题",
                    SegmentCutInfo(SAMPLE_RATE * 15, SAMPLE_RATE * 30, "silence", 1.0, True, 0.9),
                )
                await eng.drain()

                s1_final = doc.get_segment("seg_0001")
                self.assertEqual(s1_final.text.count("【手改】"), 1, msg=s1_final.text)
                self.assertNotIn("【手改】", s1_final.last_asr_text, msg=s1_final.last_asr_text)
                self.assertNotIn("【手改】", doc.get_segment("seg_0002").last_asr_text)
                if expected_mode is not None:
                    self.assertTrue(any(r["mode"] == expected_mode for r in eng.boundary_revisions))

    async def test_boundary_punct_only_quote_and_retract_decision(self):
        from corrector_engine import _apply_boundary_punct_only
        from semantic import BoundaryDecision

        # Closing quote after period must NEVER get a trailing comma appended.
        old_p = "所以后来张老师说：“我检讨我的总结：谁要学着毛主席正确？只要你质疑毛主席。”"
        old_n = "那么，如果现实是毛驴错，你也要坚持。"
        out_p, out_n = _apply_boundary_punct_only(
            old_p, old_n, old_p[:-2] + "，", old_n
        )
        self.assertEqual(out_p, old_p)
        self.assertFalse(out_p.endswith("。”，"))
        self.assertEqual(out_n, old_n)

        # Explicit relisten continue_join retracts false period on "他直接。" even if proposed_prev ended earlier at "不舒服。".
        p3 = "到了南方吃面条儿，他觉得不舒服，他直接。"
        n4 = "就自己任命自己。"
        out_p3, out_n4 = _apply_boundary_punct_only(
            p3,
            n4,
            "到了南方吃面条儿，他觉得不舒服。",
            "他直接就自己任命自己。",
            relisten_decision=BoundaryDecision(action="continue_join", retract_period=True),
        )
        self.assertEqual(out_p3, "到了南方吃面条儿，他觉得不舒服，他直接")
        self.assertEqual(out_n4, n4)

        # continue_join with retract_period=False (prev already unpunctuated) must NEVER insert proposed_prev's period.
        p3_open = "到了南方吃面条儿，他觉得不舒服，他直接"
        out_p3_open, out_n4_open = _apply_boundary_punct_only(
            p3_open,
            n4,
            "到了南方吃面条儿，他觉得不舒服。",
            "他直接就自己任命自己。",
            relisten_decision=BoundaryDecision(action="continue_join", retract_period=False),
        )
        self.assertEqual(out_p3_open, p3_open)
        self.assertEqual(out_n4_open, n4)

    async def test_deferred_high_risk_skips_non_adjacent_expansion_and_guards_truncation(self):
        doc = FakeDocument()
        seg5_text = "这一段，张老师又跟随了小林一阶段。所以后来张老师说：“我检讨我的总结：谁要学着毛主席正确？只要你质疑毛主席。”"
        seg6_text = "那么，如果现实是毛驴错，你也要坚持。最终证明毛驴不错，是你的错。"
        seg7_text = "因为只要听毛笔的，哪怕现实是你感觉毛笔错，事实证明你错。"
        doc.add("seg_0005", seg5_text, 0, SAMPLE_RATE * 10, state="suspect", uncertain=True, valid_passes=1)
        doc.add("seg_0006", seg6_text, SAMPLE_RATE * 10, SAMPLE_RATE * 20, state="finalized", valid_passes=1)
        doc.add("seg_0007", seg7_text, SAMPLE_RATE * 20, SAMPLE_RATE * 30, state="pending_correction")

        called_windows = []

        async def _qwen(pcm, hint):
            called_windows.append((len(pcm) // 2, hint))
            # If wrongly called on expanded seg5+3s, return noisy truncated text downgrading 毛主席->毛笔.
            if len(pcm) // 2 > SAMPLE_RATE * 10:
                return ("这一段，张老师又跟随了小林的阶段。所以后来张老师说：“我检讨我的总结：谁要学着毛笔就正确；", False, False)
            return (seg7_text, False, False)

        eng = CorrectorEngine(doc, _qwen, lambda s, e: bytes((e - s) * 2))
        eng._deferred_high_risk_ids.add("seg_0005")
        await eng.on_segment_cut(
            "seg_0007", bytes(SAMPLE_RATE * 20), seg7_text,
            SegmentCutInfo(SAMPLE_RATE * 20, SAMPLE_RATE * 30, "silence", 1.0, True, 0.8),
        )
        await eng.drain()
        # Non-adjacent seg_0007 MUST NOT trigger an expanded-window relisten on seg_0005.
        self.assertEqual(doc.get_segment("seg_0005").text, seg5_text)
        self.assertFalse(any(dur > SAMPLE_RATE * 10 for dur, _ in called_windows))

        # Direct single-segment expanded-window relisten must reject alignment=None and >20% truncation,
        # and reject uncorroborated high-risk 毛主席->毛笔 downgrade.
        doc2 = FakeDocument()
        doc2.add("s1", seg5_text, 0, SAMPLE_RATE * 10, state="suspect", uncertain=True, valid_passes=1)
        doc2.add("s2", seg6_text, SAMPLE_RATE * 10, SAMPLE_RATE * 20, state="provisional", valid_passes=1)

        async def _qwen_trunc(pcm, hint):
            return ("这一段，张老师又跟随了小林的阶段。所以后来张老师说：“我检讨我的总结：谁要学着毛笔就正确；只要一怀疑毛主席，那么如果现实是毛主席错，你也要。", False, False)

        eng2 = CorrectorEngine(doc2, _qwen_trunc, lambda s, e: bytes((e - s) * 2))
        eng2._draft_texts["s1"] = seg5_text
        eng2._enqueue_relisten(
            ["s1"],
            reason="deferred_high_risk",
            window_override=(0, SAMPLE_RATE * 13),
            context_next_seg_id="s2",
        )
        await eng2.drain()
        self.assertEqual(doc2.get_segment("s1").text, seg5_text)
        self.assertIn("只要你质疑毛主席。”", doc2.get_segment("s1").text)


async def _async_val(val):
    return val


class MLXContextHintTests(unittest.IsolatedAsyncioTestCase):
    def make_corrector(self, context="基础上下文"):
        self.model = Mock()
        module = Mock()
        module.Qwen3ASR.from_pretrained.return_value = self.model
        with patch.dict(sys.modules, qwen3_asr_mlx=module):
            corrector = MLXQwenCorrector("model", context)
        self.addCleanup(corrector.executor.shutdown)
        return corrector

    async def test_context_hint_combined_and_echo_rejected(self):
        corrector = self.make_corrector("中文课堂，准确转写")
        self.model.transcribe.return_value = SimpleNamespace(text="求这个函数的导数。")
        text, echoed = await corrector.correct_with_status_async(
            bytes(16000), context_hint="切线的斜率、导数"
        )
        self.assertEqual((text, echoed), ("求这个函数的导数。", False))
        ctx = self.model.transcribe.call_args.kwargs["context"]
        self.assertIn("中文课堂，准确转写", ctx)
        self.assertIn("切线的斜率、导数", ctx)

        # A legitimate shorter utterance contained inside a longer context_hint sentence
        # must NOT be falsely rejected as prompt echo.
        self.model.transcribe.return_value = SimpleNamespace(text="我们先看这个函数")
        text, echoed = await corrector.correct_with_status_async(
            bytes(16000), context_hint="接下来我们看这个函数"
        )
        self.assertEqual((text, echoed), ("我们先看这个函数", False))

        # Echo of context_hint must be rejected.
        self.model.transcribe.return_value = SimpleNamespace(text="专有术语提示词回声测试")
        text, echoed = await corrector.correct_with_status_async(
            bytes(16000), context_hint="专有术语提示词回声测试"
        )
        self.assertEqual((text, echoed), ("", True))

        # Exact echo of a delimiter-separated clause inside context_hint must be rejected.
        self.model.transcribe.return_value = SimpleNamespace(text="专有术语提示词")
        text, echoed = await corrector.correct_with_status_async(
            bytes(16000), context_hint="切线斜率；专有术语提示词"
        )
        self.assertEqual((text, echoed), ("", True))

        # Echo of base self.context must still be rejected.
        self.model.transcribe.return_value = SimpleNamespace(text="中文课堂准确转写")
        text, echoed = await corrector.correct_with_status_async(
            bytes(16000), context_hint="其他提示"
        )
        self.assertEqual((text, echoed), ("", True))

        # Sync correct() supports context_hint too.
        self.model.transcribe.return_value = SimpleNamespace(text="正常输出")
        self.assertEqual(corrector.correct(None, bytes(16000), context_hint="导数"), "正常输出")

        # Async correct_async() supports context_hint too.
        self.assertEqual(await corrector.correct_async(bytes(16000), context_hint="导数"), "正常输出")

    async def test_build_context_hint_avoids_superset_overlap_with_excluded_segment(self):
        doc = FakeDocument()
        doc.add("s1", "我们先看这个函数", 0, SAMPLE_RATE * 3)
        eng = CorrectorEngine(doc, lambda pcm, hint: _async_val(("", False, False)), lambda s, e: b"")
        hint = eng._build_context_hint(
            {"s1"}, extra_context="接下来我们看这个函数在零点处的切线斜率"
        )
        self.assertIsNotNone(hint)
        self.assertNotIn("我们先看这个函数", hint)
        self.assertIn("切线", hint)
        self.assertIn("斜率", hint)


if __name__ == "__main__":
    unittest.main()
