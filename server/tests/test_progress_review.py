"""A failed cut must neither freeze live lag nor disappear from the save receipt."""
import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asr_server
from acoustic_reader import AcousticWorker, FrameReader, _review_logits
from audio import AudioBuffer, AudioReview, SAMPLE_RATE
from corrector_engine import CorrectorEngine
from document import LectureDocument


def segment(doc, start, end, *, text="", failed=False):
    sid = doc.next_seg_id()
    doc.update_draft(sid, start, end, text)
    seg = doc.get_segment(sid)
    seg.state = "suspect" if failed else "finalized"
    seg.failed = failed
    return seg


class ProgressTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = asr_server.AsrServer.__new__(asr_server.AsrServer)
        self.doc = LectureDocument("test")
        self.lecture = asr_server.LectureSession(
            "test", SimpleNamespace(acked_audio_samples=38_116_800), self.doc, AudioBuffer(),
            processed_samples=38_116_800, websocket=AsyncMock(),
        )

    async def test_opening_failure_does_not_stall_later_progress(self):
        lec = self.lecture
        first = segment(self.doc, 0, 182_240, failed=True)
        second = segment(self.doc, 182_240, 375_520, failed=True)
        segment(self.doc, 375_520, 38_116_800, text="后续转录")
        lec.last_failed_segments = [first.id, second.id]
        state = lec.state_payload()
        issues = self.app._compute_save_issues(lec, 38_116_800, lec.last_failed_segments)
        self.assertEqual(issues, ["failed_segments:2", "uncovered_audio:375520"])
        lec.state = "saved"
        done = lec.done_payload(issues)
        self.assertFalse(done["complete"])
        await self.app._v2_handle_binary(lec, 0, b"ASR2" + bytes(14))
        self.app._enqueue_v2_patch(lec, {"doc_version": self.doc.doc_version})
        await self.app._drain_v2_patch_outbox(lec)
        wire = [json.loads(c.args[0]) for c in lec.websocket.send.await_args_list]
        self.assertEqual([p["type"] for p in wire], ["audio_ack", "doc_patch"])
        for data in (state, lec.ready_payload(), lec.snapshot(), done, *wire):
            self.assertEqual(data["recognized_samples"], 38_116_800)
            self.assertEqual(data["contiguous_recognized_samples"], 0)
            self.assertEqual(data["processed_samples"], 38_116_800)
        first.failed = False
        lec.recompute_recognized_samples()
        self.assertEqual(lec.contiguous_recognized_samples, 182_240)
        self.assertEqual(asr_server._compute_uncovered_samples(lec), 193_280)

    async def test_middle_failure_draft_and_unprocessed_tail_stay_uncovered(self):
        lec = self.lecture
        lec.storage.acked_audio_samples = 10_000
        segment(self.doc, 0, 2000, text="开头")
        segment(self.doc, 2000, 4000, failed=True)
        segment(self.doc, 4000, 7000, text="后面")
        self.doc.update_draft("draft", 7000, 10_000, "草稿")
        segment(self.doc, 12_000, 14_000, text="超出音频范围")
        lec.record_silence_range(6000, 8000)
        self.assertEqual(lec.recompute_recognized_samples(), 8000)
        self.assertEqual(lec.contiguous_recognized_samples, 2000)
        self.assertEqual(lec.progress()["processed_samples"], 10_000)
        self.assertEqual(asr_server._compute_uncovered_samples(lec), 4000)


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.doc = LectureDocument("test")
        audio = np.full(8 * SAMPLE_RATE, 1500, dtype="<i2")
        audio[4 * SAMPLE_RATE:4 * SAMPLE_RATE + 3200] = 0
        self.pcm = audio.tobytes()
        self.seg = segment(self.doc, 0, len(audio), failed=True)
        self.correct = AsyncMock(return_value=("", False, False))
        self.review = AsyncMock(return_value=AudioReview(non_speech=True))
        self.engine = CorrectorEngine(self.doc, self.correct, lambda a, b: self.pcm[2*a:2*b],
                                      review_empty_fn=self.review)

    async def test_only_confirmed_background_clears_empty_failure(self):
        self.assertEqual(await self.engine.on_save_finalize(), [])
        self.review.assert_awaited_once_with(self.pcm)
        updated = self.doc.get_segment(self.seg.id)
        self.assertEqual((updated.state, updated.failed, updated.text), ("finalized", False, ""))
        self.assertEqual(self.engine.verified_background, [(0, len(self.pcm) // 2)])

    async def test_review_disabled_failed_or_ambiguous_never_clears_failure(self):
        for result in (None, TimeoutError(), RuntimeError(), AudioReview(), AudioReview(True, "语音")):
            with self.subTest(result=result):
                review = AsyncMock(side_effect=[result])
                engine = CorrectorEngine(self.doc, self.correct, lambda a, b: self.pcm, review_empty_fn=review)
                self.assertEqual(await engine.on_save_finalize(), [self.seg.id])
                self.assertTrue(self.seg.failed)
        self.engine.review_empty_fn = None
        self.assertEqual(await self.engine.on_save_finalize(), [self.seg.id])

    async def test_error_echo_and_short_wav_do_not_authorize_empty_success(self):
        for response in (("", True, False), ("", False, True)):
            engine = CorrectorEngine(self.doc, AsyncMock(return_value=response), lambda a, b: self.pcm,
                                     review_empty_fn=self.review)
            self.assertEqual(await engine.on_save_finalize(), [self.seg.id])
        self.engine.read_audio_fn = lambda a, b: self.pcm[:-2]
        self.assertEqual(await self.engine.on_save_finalize(), [self.seg.id])
        self.review.assert_not_awaited()

    async def test_draft_vetoes_background(self):
        self.seg.text = self.seg.last_asr_text = "原始语音"
        self.assertEqual(await self.engine.on_save_finalize(), [self.seg.id])
        self.assertEqual(self.doc.rendered_text(), "原始语音")

    async def test_matching_speech_evidence_can_retain_draft(self):
        self.seg.text = self.seg.last_asr_text = "原始语音"
        self.review.return_value = AudioReview(words="原始语音")
        self.assertEqual(await self.engine.on_save_finalize(), [])
        self.assertFalse(self.doc.get_segment(self.seg.id).failed)
        self.assertEqual(self.doc.rendered_text(), "原始语音")
        self.assertEqual(self.engine.verified_background, [])

    async def test_pause_inside_cut_disallows_recovery(self):
        self.doc.pause_markers.append(SimpleNamespace(sample_offset=2 * SAMPLE_RATE))
        self.assertEqual(await self.engine.on_save_finalize(), [self.seg.id])
        self.review.assert_not_awaited()

    async def test_worker_never_uses_a_busy_or_wrong_length_read(self):
        worker = AcousticWorker(Mock())
        self.addCleanup(worker.close, True)
        self.assertIsNone(await worker.review(bytes(320)))
        worker._pending = Mock()
        worker._pending.done.return_value = False
        self.assertIsNone(await worker.review(self.pcm))
        worker._reader.review.assert_not_called()

    async def test_edit_during_review_is_preserved(self):
        async def edit(pcm):
            self.seg.text = "人工修订"
            self.seg.asr_version += 1
            return AudioReview(non_speech=True)

        self.review.side_effect = edit
        self.assertEqual(await self.engine.on_save_finalize(), [self.seg.id])
        self.assertEqual(self.doc.rendered_text(), "人工修订")

    async def test_split_recovery_requires_full_match(self):
        self.review.return_value = AudioReview(words="一次函数不是常数")
        self.correct.side_effect = [("", False, False), ("一次函数", False, False), ("不是常数。", False, False)]
        self.assertEqual(await self.engine.on_save_finalize(), [])
        self.assertEqual(self.doc.rendered_text(), "一次函数不是常数。")
        self.assertEqual(b"".join(c.args[0] for c in self.correct.await_args_list[1:]), self.pcm)

    async def test_split_cannot_drop_negation_or_claim_partial_success(self):
        self.review.return_value = AudioReview(words="一次函数不是常数")
        self.correct.side_effect = [("", False, False), ("一次函数", False, False), ("是常数。", False, False)]
        self.assertEqual(await self.engine.on_save_finalize(), [self.seg.id])
        self.assertFalse(self.doc.rendered_text())

    async def test_successful_first_retry_skips_extra_work(self):
        self.correct.return_value = ("正常课堂内容。", False, False)
        self.assertEqual(await self.engine.on_save_finalize(), [])
        self.review.assert_not_awaited()


class EvidenceTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "optional local acoustic reader")
    def test_edge_views_and_overlapping_speech_veto_background(self):
        import torch

        reader = FrameReader.__new__(FrameReader)
        reader.model = Mock(lid_dict={"auto": 0})
        reader.model.embed.return_value = torch.zeros(1, 4, 8)
        reader.query = torch.zeros(1, 4, dtype=torch.long)
        reader.tokenizer = Mock()
        reader.tokenizer.piece_to_id.return_value = 1
        audio = np.ones(4 * SAMPLE_RATE, dtype="f")

        def frontend(batch, lengths):
            self.assertEqual(batch.shape[1], 12800)
            self.assertTrue((batch[0, :3200] == 0).all())
            self.assertTrue((batch[-1, -3200:] == 0).all())
            self.assertTrue((batch[1:-1] == 1).all())
            return torch.zeros(len(batch), 6, 8), torch.full((len(batch),), 6)

        reader.frontend = frontend
        with patch("acoustic_reader._encode", side_effect=lambda _, x, lengths: x):
            for indices, logit, veto in [([], 0., False), ([0], 1.2, True), ([-1], 1.2, True),
                                         ([4], 2.3, False), ([4, 5], 2.3, True), ([4], 4., True)]:
                logits = torch.zeros(11, 2)
                logits[indices, 1] = logit
                reader.model.ctc.ctc_lo.return_value = logits
                self.assertEqual(reader._local_speech(audio), veto)
        self.assertTrue((audio == 1).all())

    def test_both_views_must_confirm_background(self):
        reader = FrameReader.__new__(FrameReader)
        reader._local_speech = Mock(return_value=False)
        background = AudioReview(non_speech=True)
        for second in (None, AudioReview(words="测试内容"), background):
            reader._auto_review = Mock(side_effect=[background, second])
            signal = np.zeros(3 * SAMPLE_RATE, dtype="f")
            self.assertEqual(reader.review(signal), background if second == background else None)
            self.assertNotEqual(reader._auto_review.call_args_list[1].args[0].size, signal.size)
        reader._auto_review = Mock(return_value=background)
        reader._local_speech = Mock(return_value=True)
        self.assertIsNone(reader.review(signal))

    @unittest.skipUnless(find_spec("torch"), "optional local acoustic reader")
    def test_no_speech_label_requires_all_frames_blank_and_no_speech_event(self):
        import torch

        tokens = SimpleNamespace(piece_to_id={"<|nospeech|>": 1, "<|Speech|>": 2, "<|zh|>": 3}.__getitem__)
        logits = torch.zeros(12, 6)
        logits[0, 1] = 12
        logits[2, 4] = 12
        logits[4:, 0] = 12
        self.assertEqual(_review_logits(logits, 0, tokens), AudioReview(non_speech=True))
        for row, token, value in [(0, 1, 1), (2, 2, 16), (4, 5, 11), (11, 5, 13), (9, 0, float("nan"))]:
            variant = logits.clone()
            variant[row, token] = value
            self.assertIsNone(_review_logits(variant, 0, tokens))
