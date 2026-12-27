"""Frame and worker invariants. No installed weights, torch or Metal required."""
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustic_reader
import mlx_decode
from acoustic_reader import AcousticWorker, collapse
from acoustic_timeline import Peak, Reading
from audio import SAMPLE_RATE


class FrameTests(unittest.TestCase):
    def test_ctc_runs_have_original_times_and_blank_separates_repeats(self):
        vocab = ["", "学", "习", "<|Event|>", "ABC", "，"]
        ids = [0, 1, 1, 0, 1, 2, 3, 0, 4, 5]
        track = collapse(0, lambda item: vocab[item[0]], ids, [(-.125, -2.)] * len(ids))
        self.assertEqual(track.frames, len(ids))
        self.assertEqual(track.words, "学学习abc")
        self.assertEqual([p.frame for p in track.peaks], [1, 4, 5, 8, 8, 8])
        self.assertEqual(track.peaks[1], Peak("学", 4, -.125, 1.875))
        with self.assertRaises(ValueError):
            collapse(0, lambda _: "", [0, 0], [(-1, -2)])

    def test_missing_or_corrupt_local_weights_leave_two_model_path_available(self):
        folder = Mock()
        with patch.object(acoustic_reader, "model_folder", return_value=folder), \
             patch.object(acoustic_reader, "FrameReader") as loader:
            folder.is_dir.return_value = False
            self.assertIsNone(AcousticWorker.open_local())
            loader.assert_not_called()
            folder.is_dir.return_value = True
            loader.side_effect = ValueError("bad checksum")
            with self.assertLogs(level="ERROR"):
                self.assertIsNone(AcousticWorker.open_local())

    def test_a_busy_reader_never_serves_a_previous_windows_peaks(self):
        started, release = threading.Event(), threading.Event()
        def work(signal):
            started.set()
            self.assertTrue(release.wait(5))
            return int(signal[0])
        worker = AcousticWorker(SimpleNamespace(read=work))
        try:
            first = worker.submit(np.ones(SAMPLE_RATE, dtype="f"))
            self.assertTrue(started.wait(5))
            self.assertIsNone(worker.submit(np.zeros(SAMPLE_RATE, dtype="f")))
            release.set()
            self.assertEqual(first.result(5), 1)
            second = worker.submit(np.zeros(SAMPLE_RATE, dtype="f"))
            self.assertEqual(second.result(5), 0)
            self.assertIsNone(second.confirm())
        finally:
            release.set()
            worker.close(True)

    def test_readers_see_separate_buffers_for_the_same_window(self):
        calls = []
        def observe(audio):
            calls.append((audio.size, threading.get_ident(), np.shares_memory(audio, original)))
            return audio.size
        worker = AcousticWorker(SimpleNamespace(read=observe))
        self.addCleanup(worker.close, True)
        original = np.ones(10 * SAMPLE_RATE, dtype="f")
        before = original.copy()
        job = worker.submit(original)
        self.assertEqual(job.result(5), original.size)
        self.assertEqual(len(calls), 1)
        self.assertEqual(job.confirm(), int(original.size * 1.04))
        self.assertEqual(job.confirm(), int(original.size * 1.04))
        self.assertEqual(len(calls), 2)
        self.assertEqual([row[2] for row in calls], [True, False])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertNotEqual(calls[0][1], threading.get_ident())
        np.testing.assert_array_equal(original, before)

    def test_prefetch_does_not_block_or_consume_the_result(self):
        from concurrent.futures import Future
        primary, alternate = Future(), Future()
        schedule = Mock(return_value=alternate)
        job = acoustic_reader.FrameJob(primary, schedule)
        primary.set_result(1)
        with patch.object(alternate, "result", side_effect=AssertionError("blocked")):
            self.assertTrue(job.prefetch())
            self.assertTrue(job.prefetch())
        alternate.set_result(2)
        self.assertEqual(job.confirm(), 2)
        schedule.assert_called_once()
        self.assertEqual(job.result(1), 1)

    def test_failed_or_timed_out_prefetch_never_authorizes_an_edit(self):
        primary = Mock()
        with self.assertLogs(level="ERROR"):
            failed = acoustic_reader.FrameJob(primary, Mock(side_effect=ValueError()))
            self.assertFalse(failed.prefetch())
        self.assertIsNone(failed.confirm())
        slow = Mock()
        slow.result.side_effect = TimeoutError
        job = acoustic_reader.FrameJob(primary, lambda: slow)
        self.assertTrue(job.prefetch())
        self.assertIsNone(job.confirm())
        self.assertIsNone(job.confirm())
        slow.result.assert_called_once()

    def test_stale_or_failed_confirmation_is_not_retried(self):
        work = Mock(side_effect=[1, 2, ValueError("bad alternate")])
        worker = AcousticWorker(SimpleNamespace(read=work))
        self.addCleanup(worker.close, True)
        signal = np.zeros(10 * SAMPLE_RATE, "f")
        older = worker.submit(signal)
        self.assertEqual(older.result(5), 1)
        newer = worker.submit(signal)
        self.assertEqual(newer.result(5), 2)
        self.assertIsNone(older.confirm())
        with self.assertLogs(level="ERROR"):
            self.assertIsNone(newer.confirm())
        self.assertIsNone(newer.confirm())
        self.assertEqual(work.call_count, 3)

    def test_frame_suggestions_are_separate_from_the_verified_draft(self):
        tk = SimpleNamespace(encode=lambda s: list(s), decode=lambda ids: "".join(ids))
        w = SimpleNamespace(tokenizer=tk, header=["#"], new_cache=Mock())
        result = "教学示范现在开始"
        track = Reading(25, tuple(Peak(c, i * 3, -.1, 2) for i, c in enumerate(result)))
        proposal = Mock()
        proposal.result.return_value = track
        draft = "教学示范正在准备"
        state = mlx_decode._DecodingPass(w, draft, False, proposal)
        self.assertFalse(state.propose(["!", *list("甲" * 16)]))
        state.propose(["#", *list("我们学习教学示范")])
        proposal.result.assert_not_called()
        tokens = ["#", *list("前" * 13 + "教学示范")]
        self.assertEqual(state.propose(tokens), list("现在开始"))
        self.assertEqual(state.propose(tokens), list("现在开始"))
        self.assertEqual((state.draft, state.raw_draft), (draft, draft))
        proposal.result.assert_called_once()
        self.assertGreater(proposal.result.call_args.kwargs["timeout"], 0)

    def test_a_cluster_of_weak_peaks_can_never_override_the_streaming_proposal(self):
        tk = SimpleNamespace(encode=list, decode="".join)
        w = SimpleNamespace(tokenizer=tk, header=["#"], new_cache=Mock())
        words = "课程安排从今天开始讲解"
        peaks = [Peak(ch, i * 4, -.1, 2) for i, ch in enumerate(words)]
        for pos in (6, 7, 8):
            peaks[pos] = peaks[pos]._replace(logp=-1.8)
        job = Mock()
        job.result.return_value = Reading(64, tuple(peaks))
        state = mlx_decode._DecodingPass(w, "课程安排明天公布", False, job)
        self.assertEqual(state.propose(["#", *("听" * 13 + "课程安排")]), list("明天公布"))
        job.confirm.assert_not_called()

    def test_failed_or_late_read_returns_to_original_proposals_once(self):
        tk = SimpleNamespace(encode=lambda s: list(s), decode=lambda ids: "".join(ids))
        w = SimpleNamespace(tokenizer=tk, header=["#"], new_cache=Mock())
        tokens = ["#", *list("前" * 13 + "课程安排")]
        for failure in (TimeoutError(), RuntimeError("cpu error")):
            proposal = Mock()
            proposal.result.side_effect = failure
            state = mlx_decode._DecodingPass(w, "课程安排如下", False, proposal)
            with self.assertLogs(level="DEBUG"):
                self.assertEqual(state.propose(tokens), list("如下"))
            self.assertEqual(state.propose(tokens), list("如下"))
            proposal.result.assert_called_once()


if __name__ == "__main__":
    unittest.main()
