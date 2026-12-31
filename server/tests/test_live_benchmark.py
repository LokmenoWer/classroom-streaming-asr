"""The timing tool must exercise V2 and reject partial or corrupted saves."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import asr_server
import benchmark_live_asr as live


def patch_message(version, state="draft", text="讲课", end=1601):
    return {
        "base_version": version,
        "doc_version": version + 1,
        "replace_from_index": 0,
        "replace_delete_count": int(version != 0),
        "segments": [{"sample_end": end, "id": "span", "text": text, "state": state}],
    }


class TimelineTests(unittest.TestCase):
    def test_update_hashes_bind_text_to_audio_and_ignore_clock_and_later_revisions(self):
        def observe(at=2.0, draft="上课", first="上课了", end=1600, revision="上课。"):
            trace = live._Timeline(0, include_first_pass=True, include_drafts=True)
            trace.sent = [1, 2]
            trace.apply(patch_message(0, text=draft, end=end), at)
            trace.apply(patch_message(1, text=draft, end=end), at + .01)
            trace.apply(patch_message(2, "suspect", first, end), at + .2)
            trace.apply(patch_message(3, "finalized", revision, end), at + .5)
            self.assertEqual(trace.first_pass, [[0, end, first]])
            self.assertEqual(trace.draft_updates, [[0, end, draft]])
            self.assertEqual(len(trace.drafts), 1)
            return trace.visible_drafts.digest(), trace.visible_corrections.digest()

        baseline = observe()
        self.assertEqual(baseline, observe(at=3, revision="上课了。"))
        self.assertNotEqual(baseline[0], observe(draft="讲课")[0])
        self.assertNotEqual(baseline[1], observe(first="讲课了")[1])
        shifted = observe(end=1601)
        self.assertNotEqual(baseline[0], shifted[0])
        self.assertNotEqual(baseline[1], shifted[1])

    def test_arrivals_use_the_packet_containing_the_segment_end(self):
        trace = live._Timeline(0)
        trace.sent = [1, 2]
        trace.apply(patch_message(0, end=1600), 1.5)
        trace.apply(patch_message(1), 2.25)
        trace.apply(patch_message(2, text="上课"), 2.5)
        trace.apply(patch_message(3, "provisional"), 3)
        trace.apply(patch_message(4, "finalized"), 4)
        self.assertEqual(trace.first_at, 1.5)
        self.assertEqual(trace.drafts, [0.5, 0.5])
        self.assertEqual(trace.corrections, [1])
        self.assertEqual(trace.events(), {
            "draft_ms": [[1600, 500], [1601, 500]], "correction_ms": [[1601, 1000]],
            "last_revision_ms": [[1601, 1000]], "finalized_ms": [[1601, 2000]], "refresh_ms": [],
        })
        self.assertEqual(live._distribution([]), {"count": 0})
        self.assertEqual(live._distribution([i / 1000 for i in range(1, 21)])["p95"], 19)
        self.assertEqual(live._distribution([0.03, 0.02])["max"], 30)

    def test_pending_refresh_and_streaming_latency_are_separate(self):
        for keep in (True, False):
            trace = live._Timeline(0, include_drafts=keep)
            trace.sent = [1, 2]
            trace.apply(patch_message(0, "draft", "今天上"), 2.05)
            trace.apply(patch_message(1, "pending_correction", "今天上"), 2.06)
            trace.apply(patch_message(2, "pending_correction", "今天上课"), 2.25)
            trace.apply(patch_message(3, "provisional", "今天上课。"), 3.4)
            self.assertEqual(trace.events()["draft_ms"], [[1601, 50]])
            self.assertEqual(trace.events()["refresh_ms"], [[1601, 250]])
            self.assertEqual(trace.events()["correction_ms"], [[1601, 1400]])
            self.assertEqual(trace.refresh_updates, [[0, 1601, "今天上课"]] if keep else None)

    def test_revision_tracks_last_change_and_finalization_excludes_unresolved_segments(self):
        trace = live._Timeline(0)
        trace.sent = [1, 2]
        trace.apply(patch_message(0, "provisional", "复习", 1600), 2)
        trace.apply(patch_message(1, "suspect", "复习题", 1600), 3)
        self.assertEqual(trace.events()["last_revision_ms"], [[1600, 2000]])
        self.assertFalse(trace.events()["finalized_ms"])
        trace.apply(patch_message(2, "provisional", "复习题"), 4.5)
        trace.apply(patch_message(3, "finalized", "复习题"), 6)
        trace.apply(patch_message(4, "finalized", "复习题"), 7)
        self.assertEqual(trace.events()["last_revision_ms"], [[1601, 2500]])
        self.assertEqual(trace.events()["finalized_ms"], [[1601, 4000]])
        self.assertEqual(trace.events()["correction_ms"], [[1600, 1000]])

    def test_replaced_and_empty_spans_are_not_reported_as_final_words(self):
        trace = live._Timeline(0)
        trace.sent = [1, 2]
        trace.apply(patch_message(0, "finalized"), 2.5)
        merged = patch_message(1, "provisional", "继续讲课")
        merged["segments"][0]["id"] = "replacement"
        trace.apply(merged, 4)
        self.assertEqual(trace.events()["last_revision_ms"], [[1601, 2000]])
        self.assertFalse(trace.events()["finalized_ms"])
        blank = patch_message(2, "finalized", "")
        blank["segments"][0]["id"] = "replacement"
        trace.apply(blank, 5)
        self.assertFalse(trace.events()["last_revision_ms"])
        self.assertFalse(trace.events()["finalized_ms"])

    def test_non_speech_labels_do_not_count_as_drafts_or_corrections(self):
        trace = live._Timeline(0)
        trace.sent = [1, 2]
        for i, state in enumerate(("draft", "finalized")):
            msg = patch_message(i, state, "音频中断")
            msg["segments"][0]["kind"] = "gap"
            trace.apply(msg, 2.5 + i)
        self.assertIsNone(trace.first_at)
        self.assertFalse(any(trace.events().values()))
        trace.apply(patch_message(2, "provisional"), 4)
        self.assertEqual(trace.events()["correction_ms"], [[1601, 2000]])

    def test_bad_offsets_out_of_order_patch_and_incomplete_save_fail(self):
        with self.assertRaisesRegex(ValueError, "unsent audio"):
            live._Timeline(0).apply(patch_message(0), 2)
        trace = live._Timeline(0)
        trace.sent = [1, 2]
        with self.assertRaisesRegex(ValueError, "current document"):
            trace.apply(patch_message(1), 2)
        trace.apply(patch_message(0, "finalized"), 3)
        done = dict(saved=True, complete=True, issues=[], doc_version=1, acked_audio_samples=1601,
                    recognized_samples=1601, transcript="讲课")
        self.assertEqual(trace.finish(done, 1601), "讲课")
        for bad in (dict(complete=False), dict(transcript="讲"), dict(recognized_samples=1600),
                    dict(issues=["pending"]), dict(doc_version=2)):
            with self.assertRaises(ValueError):
                trace.finish({**done, **bad}, 1601)


class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_unpaced_draft_only_replay_measures_throughput(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        wav = directory / "demo.wav"
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, live.RATE, 0, "NONE", ""))
            out.writeframes(struct.pack("<h", 7000) * 16000)
        recog = self.enterContext(patch.object(asr_server, "create_recognizer")).return_value
        recog.returns_full_text = True
        recog.recognize.side_effect = ["先", "先声", "先生", "先生好"]
        result = await live.run(asr_server, {"qwen_backend": "none"}, wav, unpaced=True, include_text=True)
        self.assertTrue(result["unpaced"])
        self.assertNotIn("first_draft_ms", result)
        self.assertAlmostEqual(result["rtf"], result["wall_sec"], delta=0.0001)
        self.assertEqual(result["rendered_text"], "先生好")

    async def test_partial_last_packet_real_socket_and_no_private_text_by_default(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        wav = directory / "class.wav"
        pcm = struct.pack("<h", 7000) * 7831
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, live.RATE, 0, "NONE", ""))
            out.writeframes(pcm)
        original = asr_server.RECORDINGS, asr_server.CONFIG_PATH
        config = dict(model="local", token="untouched", draft_ms=300, min_segment_seconds=1,
                      max_segment_seconds=2, silence_seconds=0.2, silence_threshold=0.003)
        recog = self.enterContext(patch.object(asr_server, "StreamingRecognizer")).return_value
        recog.recognize.side_effect = lambda session, frame, final: "" if final else "上课"
        corr = self.enterContext(patch.object(asr_server, "create_corrector")).return_value
        corr.correct.return_value = "上课。"
        result = await live.run(asr_server, config, wav, include_events=True)
        corr.close.assert_called_once_with()
        corr.executor.shutdown.assert_not_called()
        self.assertEqual(result["samples"], 7831)
        self.assertGreaterEqual(result["startup_ms"], 0)
        self.assertEqual(result["send_lag_ms"]["count"], 5)
        self.assertEqual(result["pcm_sha256"], hashlib.sha256(pcm).hexdigest())
        self.assertGreater(result["patches"], 0)
        self.assertIsNotNone(result["first_draft_ms"])
        for field in ("draft_ms", "correction_ms", "last_revision_ms", "finalized_ms"):
            self.assertEqual(result[field]["count"], len(result["events"][field]))
            for end, delay in result["events"][field]:
                self.assertTrue(0 < end <= result["samples"])
                self.assertGreaterEqual(delay, 0)
        self.assertNotIn("上课", json.dumps(result, ensure_ascii=False))
        self.assertNotIn("rendered_text", result)
        self.assertNotIn("first_pass", result)
        self.assertNotIn("draft_updates", result)
        for field in ("visible_drafts_sha256", "first_corrections_sha256"):
            self.assertEqual(len(result[field]), 64)
        self.assertEqual((asr_server.RECORDINGS, asr_server.CONFIG_PATH), original)
        self.assertEqual(config["token"], "untouched")
        self.assertEqual(list(directory.iterdir()), [wav])

        visible = await live.run(asr_server, config, wav, include_first_pass=True, include_drafts=True)
        self.assertTrue(visible["draft_updates"])
        self.assertEqual(len(visible["draft_updates"]), result["draft_ms"]["count"])
        self.assertNotIn("rendered_text", visible)
        self.assertEqual(visible["first_pass"], [[0, 7831, "上课。"]])
        for key in ("visible_drafts_sha256", "first_corrections_sha256"):
            self.assertEqual(result[key], visible[key])

        (directory / "class.txt").write_text("上课", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "saved audio"):
            live._verify_files(directory, "class", 7831, hashlib.sha256(pcm[:-2]), "上课")
        with self.assertRaisesRegex(ValueError, "saved text"):
            live._verify_files(directory, "class", 7831, hashlib.sha256(pcm), "上课。")
