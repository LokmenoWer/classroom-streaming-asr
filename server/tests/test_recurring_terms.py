"""A lecture word can prompt a fresh check, never a free replacement."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_evidence import _term_span
from audio import SAMPLE_RATE, SegmentCutInfo
from document import LectureDocument
from corrector_engine import CorrectorEngine


TEXT = "各位今天我们谈实施平轮，先看标题。"
DRAFT = "各位今天我们谈事实评轮先看标题"
HISTORY = (("时事评论课。", "时事平论课"), ("写好时事评论。", "写好时事评论"))
EXPECTED = TEXT.replace("实施平轮", "时事评论")
ANSWER = "们谈时事评论，先看标"


def check(text=TEXT, draft=DRAFT, history=HISTORY, protected=()):
    return _term_span(text, draft, iter(history), protected)


class TermMatchTests(unittest.TestCase):
    def test_older_installations_without_optional_dictionary_preserve_original(self):
        with patch.dict(sys.modules, {"pypinyin": None}):
            self.assertIsNone(check())

    def test_recent_word_needs_two_distinct_segments_and_a_local_homophone(self):
        if not has_dictionary():
            self.skipTest("Pronunciation dictionary unavailable")
        match = check()
        self.assertEqual(match.expected, "时事评论")
        self.assertEqual(match.context(TEXT)[:2], ("各位今天我", "，先看"))
        self.assertEqual(match.apply(TEXT, ANSWER), EXPECTED)
        self.assertIsNone(check(text=EXPECTED))
        for changes in (
            dict(history=HISTORY[:1]), dict(history=[("时事评论时事评论", "时事评论")]),
            dict(history=[HISTORY[0], ("时事评论", "时局评论")]),
            dict(history=HISTORY + (("实施平轮", "无"),)),
            dict(draft="各位今天我们谈实施平轮先看标题"),
            dict(draft="各位今天我们谈事实评车先看标题"),
            dict(draft="们谈再来看这段事实评轮先看标题"),
            dict(draft=DRAFT + DRAFT), dict(text=TEXT + TEXT),
            dict(text=TEXT.replace("，先看", "先看")),
            dict(text=TEXT.replace("我们谈", "我不谈")),
            dict(text=TEXT.replace("我们谈", "我先说一")),
            dict(protected=("实施",)), dict(protected=("实施平轮",)),
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(check(**changes))

    def test_no_new_syllables_or_changed_negation_number_or_adjacent_context(self):
        if not has_dictionary():
            self.skipTest("Pronunciation dictionary unavailable")
        match = check()
        for answer in (None, 1, "", "们谈时事评论，", "们谈时事评论，先说",
                       "们谈时事评论。先看", "们谈历史评论，先看", "们谈时事评论，先看问题来了",
                       "们不时事评论，先看", "们一时事评论，先看", "们谈到时事评论，先看",
                       "们说时事评论，先看", "想谈时事评论，先看"):
            self.assertEqual(match.apply(TEXT, answer), TEXT)


def has_dictionary():
    return find_spec("pypinyin") is not None


class ReadContextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        if not has_dictionary():
            self.skipTest("Pronunciation dictionary unavailable")
        self.pcm = bytes(2 * 12 * SAMPLE_RATE)
        self.seg = SimpleNamespace(id="s", kind="speech", state="pending_correction", asr_version=4,
                                   sample_start=0, sample_end=12*SAMPLE_RATE, text=DRAFT,
                                   user_edits=[], user_touched_boundary=False, edit_conflict=False)
        self.doc = Mock()
        self.doc.get_segment.return_value = self.seg
        self.reader = AsyncMock(return_value=ANSWER)
        self.engine = CorrectorEngine(self.doc, self.fail, self.fail, read_context_fn=self.reader)
        self.engine._recent_agreements = Mock(return_value=HISTORY)

    async def review(self):
        return await self.engine._review_first_pass(self.seg, self.pcm, TEXT, DRAFT)

    async def test_only_prior_tokens_and_stop_marker_sent_to_reader(self):
        self.assertEqual(await self.review(), (self.seg, EXPECTED))
        self.reader.assert_awaited_once_with(self.pcm, *check().context(TEXT))
        self.reader.reset_mock()
        for n in (8, 31):
            self.pcm = bytes(n * 2 * SAMPLE_RATE)
            self.assertEqual(await self.review(), (self.seg, TEXT))
        self.reader.assert_not_called()

    async def test_ambiguous_reads_and_errors_do_not_lose_the_original(self):
        self.reader.return_value = None
        self.assertEqual(await self.review(), (self.seg, TEXT))
        self.reader.side_effect = RuntimeError("unavailable")
        with self.assertLogs("classroom-asr.corrector", level="ERROR"):
            self.assertEqual(await self.review(), (self.seg, TEXT))

    async def test_mixed_case_domain_term_survives_optional_review(self):
        self.engine._register_configured_terms({"domain_terms": ["NaCl 溶液", "nacl溶液"]})
        self.assertIn("nacl溶液", self.engine._configured_domain_keys)
        text = "下面讨论 NaCl 溶液的性质。"
        with patch("corrector_engine._recover_draft_fillers", return_value="下面讨论 NaCl 啊溶液的性质。"):
            self.assertEqual(
                await self.engine._review_first_pass(self.seg, self.pcm, text, "解释溶液啊"),
                (self.seg, text),
            )

    async def test_discard_stale_reads_even_when_the_segment_is_replaced(self):
        for action in (dict(kind="pause"), dict(asr_version=5), dict(state="finalized"), dict(sample_end=6),
                       dict(text="新的识别结果"), None):
            self.doc.get_segment.return_value = (
                None if action is None else SimpleNamespace(**(vars(self.seg) | action))
            )
            self.assertIsNone(await self.review())

    async def test_real_client_edit_cancels_review_without_stranding_pending_cut(self):
        doc = LectureDocument("review")
        samples = len(self.pcm) // 2
        doc.update_draft("a", 0, samples, DRAFT)
        doc.mark_pending_correction("a", samples)

        async def interleave_edit(*args):
            status, _ = doc.apply_client_edit("edit", doc.doc_version, [
                dict(start=2, end=4, old_text="今天", new_text="明天",
                     left_context="各位", right_context="我们谈"),
            ])
            self.assertEqual(status, "applied")
            return ANSWER

        reader = AsyncMock(side_effect=interleave_edit)
        engine = CorrectorEngine(doc, AsyncMock(return_value=(TEXT, False, False)), Mock(),
                                 read_context_fn=reader)
        engine._recent_agreements = Mock(return_value=HISTORY)
        cut = SegmentCutInfo(0, samples, "silence", .8, True, .95)
        await engine.on_segment_cut("a", self.pcm, DRAFT, cut)
        reader.assert_awaited_once()
        self.assertNotEqual(doc.get_segment("a").state, "pending_correction")
        self.assertIn("明天", doc.rendered_text())
        self.assertNotIn("时事评论", doc.rendered_text())

    async def test_first_pass_rechecks_the_original_audio_and_text_after_await(self):
        for change in ("end", "text", "version", "closed"):
            with self.subTest(change=change):
                doc = LectureDocument("delayed")
                samples = len(self.pcm) // 2
                doc.update_draft("a", 0, samples, DRAFT)
                doc.mark_pending_correction("a", samples)

                async def stale(*args):
                    current = doc.get_segment("a")
                    if change == "end":
                        current.sample_end -= 160
                    elif change == "text":
                        current.last_asr_text = "较新的转写"
                    elif change == "version":
                        current.asr_version += 1
                    else:
                        engine._closed = True
                    return TEXT, False, False

                engine = CorrectorEngine(doc, stale, Mock())
                version = doc.doc_version
                await engine.on_segment_cut(
                    "a", self.pcm, DRAFT, SegmentCutInfo(0, samples, "silence", .8, True, .95)
                )
                self.assertEqual(doc.doc_version, version)
                self.assertNotIn("实施平轮", doc.rendered_text())

    async def test_client_edit_during_first_pass_keeps_the_edit_and_new_audio(self):
        doc = LectureDocument("typing")
        samples = len(self.pcm) // 2
        doc.update_draft("a", 0, samples, DRAFT)
        doc.mark_pending_correction("a", samples)

        async def type_during_inference(*args):
            status, _ = doc.apply_client_edit("edit", doc.doc_version, [
                dict(start=2, end=4, old_text="今天", new_text="明天",
                     left_context="各位", right_context="我们谈"),
            ])
            self.assertEqual(status, "applied")
            return TEXT + "请记笔记。", False, False

        engine = CorrectorEngine(doc, type_during_inference, Mock(), read_context_fn=self.reader)
        await engine.on_segment_cut(
            "a", self.pcm, DRAFT, SegmentCutInfo(0, samples, "silence", .8, True, .95)
        )
        self.assertIn("明天", doc.rendered_text())
        self.assertIn("请记笔记", doc.rendered_text())
        self.assertNotEqual(doc.get_segment("a").state, "pending_correction")
        self.reader.assert_not_called()

    async def test_no_further_text_edits_after_await(self):
        with patch("corrector_engine._recover_draft_fillers") as fillers, \
             patch("corrector_engine._recurring_spelling") as spelling:
            for change in (dict(user_edits=["键入"]), dict(user_touched_boundary=True),
                           dict(edit_conflict=True)):
                current = SimpleNamespace(**(vars(self.seg) | change))
                self.doc.get_segment.return_value = current
                self.assertEqual(await self.review(), (current, TEXT))
            self.doc.get_segment.return_value = self.seg
            self.engine._recent_agreements.side_effect = (HISTORY, HISTORY[:1])
            self.assertEqual(await self.review(), (self.seg, TEXT))
            self.assertEqual(self.reader.await_count, 4)
            fillers.assert_not_called()
            spelling.assert_not_called()


if __name__ == "__main__":
    unittest.main()
