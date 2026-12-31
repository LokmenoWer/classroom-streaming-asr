import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_harness


class EvalHarnessTests(unittest.TestCase):
    def test_replay_without_qwen_uses_last_revision_and_finalizes(self):
        import asr_server

        with (
            patch.object(eval_harness, "_read_wav_pcm16_slice", return_value=(b"\x10\x27" * 16000, 1)),
            patch.object(asr_server, "load_config", return_value={"qwen_backend": "none"}),
            patch.object(asr_server, "create_recognizer") as factory,
        ):
            recognizer = factory.return_value
            recognizer.returns_full_text = True
            recognizer.recognize.side_effect = ["好", "好的", "", "好的同学"]
            report = eval_harness.run_real_wav_benchmark(Path("demo.wav"))
        self.assertEqual(report["rendered_text"], "好的同学")
        self.assertEqual(report["qwen_calls"], 0)
        self.assertEqual(report["segments"][0]["state"], "finalized")
        self.assertFalse(report["stuck_pending_segments"])

    def test_real_wav_cli_uses_separate_config_for_both_models(self):
        from contextlib import redirect_stdout
        from io import StringIO

        import asr_server

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cpu.json"
            config = {"model": "draft", "draft_threads": 2, "qwen_backend": "test", "context": "课堂"}
            path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
            out = StringIO()
            with (
                patch.object(eval_harness, "_read_wav_pcm16_slice", return_value=(b"\x10\x27" * 16000, 1)),
                patch.object(asr_server, "load_config") as default,
                patch.object(asr_server, "StreamingRecognizer") as draft,
                patch.object(asr_server, "create_corrector") as create,
                redirect_stdout(out),
            ):
                draft.return_value.recognize.return_value = ""
                create.return_value = Mock(spec=["correct", "close"])
                create.return_value.correct.return_value = "测试"
                result = eval_harness.main(["--real-wav", "demo.wav", "--config", str(path), "--json"])
            self.assertEqual(result, 0)
            self.assertGreater(json.loads(out.getvalue())["qwen_calls"], 0)
            default.assert_not_called()
            draft.assert_called_once_with("draft", "cpu", 2)
            create.assert_called_once_with(config)
            create.return_value.close.assert_called_once_with(wait=False)

    def test_real_wav_closes_corrector_if_recognizer_fails_to_load(self):
        import asr_server

        with (
            patch.object(eval_harness, "_read_wav_pcm16_slice", return_value=(bytes(32000), 1)),
            patch.object(asr_server, "load_config", return_value={"model": "fake"}),
            patch.object(asr_server, "create_corrector") as create,
            patch.object(asr_server, "StreamingRecognizer", side_effect=RuntimeError("draft failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "draft failed"):
                eval_harness.run_real_wav_benchmark(Path("demo.wav"))
        create.return_value.close.assert_called_once_with(wait=False)

    def test_config_requires_real_wav(self):
        from contextlib import redirect_stderr
        from io import StringIO

        err = StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as exc:
            eval_harness.main(["--synthetic", "--config", "test.json"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--config requires --real-wav", err.getvalue())

    def test_replay_fingerprint_covers_only_the_selected_mono_samples(self):
        import asr_server

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "stereo.wav"
            with wave.open(str(wav), "wb") as wf:
                wf.setparams((2, 2, 16000, 0, "NONE", ""))
                wf.writeframes(bytes(16000 * 4))
                wf.writeframes(b"\x10\x27\x00\x00" * 16000)
                wf.writeframes(bytes(16000 * 4))
            with (
                patch.object(asr_server, "load_config", return_value={"model": "fake"}),
                patch.object(asr_server, "StreamingRecognizer") as draft,
                patch.object(asr_server, "create_corrector") as corrector,
            ):
                draft.return_value.recognize.return_value = ""
                corrector.return_value = Mock(spec=["correct"])
                corrector.return_value.correct.return_value = "测试"
                report = eval_harness.run_real_wav_benchmark(wav, start_sec=1, duration_sec=1)
                draft.return_value.recognize.side_effect = ["甲", "乙", "", ""]
                split = eval_harness.run_real_wav_benchmark(wav, start_sec=1, duration_sec=1)
                draft.return_value.recognize.side_effect = ["甲乙", "", "", ""]
                joined = eval_harness.run_real_wav_benchmark(wav, start_sec=1, duration_sec=1)
            self.assertGreater(report["replay_sec"], 0)
            self.assertNotEqual(split["draft_sha256"], joined["draft_sha256"])
            self.assertEqual(report["failed_count"], 0)
            self.assertEqual(report["pcm_sha256"], hashlib.sha256(b"\x10\x27" * 16000).hexdigest())

    def test_real_wav_json_keeps_model_banners_out_and_scores_slice_reference(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        def replay(*args, **kwargs):
            print("model version banner")
            return {"rendered_text": "甲。", "failed_count": 0, "stuck_pending_segments": []}

        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.txt"
            ref.write_text("甲。乙。", encoding="utf-8")
            out, err = StringIO(), StringIO()
            with patch.object(eval_harness, "run_real_wav_benchmark", side_effect=replay):
                with redirect_stdout(out), redirect_stderr(err):
                    result = eval_harness.main(["--real-wav", "demo.wav", "--ref", str(ref), "--json"])
            self.assertEqual(result, 0)
            self.assertIn("model version banner", err.getvalue())
            report = json.loads(out.getvalue())
            self.assertEqual(report["cer"], 0.5)
            self.assertEqual(report["missed_splits"], 1)

    def test_reference_metrics_count_missing_sentences_and_numeric_errors(self):
        missing = eval_harness.evaluate_boundaries("第一题。第二题。", "")
        self.assertEqual(missing.missed_splits, 2)
        self.assertEqual(missing.missed_split_rate, 1.0)
        partial = eval_harness.evaluate_boundaries("甲。乙。丙。", "甲。丙。")
        self.assertEqual((partial.missed_splits, partial.false_splits), (1, 0))
        self.assertEqual(eval_harness.evaluate_word_fixes("值是-3.14%", "值是-3.14%", "值是314"), (0, 3))
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            ref = Path(tmp) / "ref.txt"
            with wave.open(str(wav), "wb") as wf:
                wf.setparams((1, 2, 16000, 0, "NONE", ""))
                wf.writeframes(bytes(16000))
            ref.write_text("值是-3.14%。", encoding="utf-8")
            metrics = eval_harness.evaluate_wav_and_reference(wav, ref, hypothesis_text="值是3.14%。")
            self.assertEqual(metrics.character_errors, 1)
            self.assertEqual(metrics.cer, 1 / 8)
            self.assertEqual(metrics.scenarios_passed, 0)
            self.assertTrue(metrics.scenario_results[0]["boundaries_exact"])
            self.assertIn("CER: 12.50%", eval_harness._format_report(metrics))
            ref.write_text("", encoding="utf-8")
            extra = eval_harness.evaluate_wav_and_reference(wav, ref, hypothesis_text="噪声")
            self.assertEqual(extra.character_errors, 2)
            self.assertIsNone(extra.cer)

    def test_reference_segment_count_streams_one_channel_and_rejects_wrong_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            with wave.open(str(wav), "wb") as wf:
                wf.setparams((2, 2, 16000, 0, "NONE", ""))
                # 11s of quiet left channel, loud right channel.
                wf.writeframes(b"\x00\x00\xff\x7f" * (11 * 16000))
            with patch.object(eval_harness, "_read_mono", wraps=eval_harness._read_mono) as reads:
                self.assertEqual(eval_harness._count_segments(wav), 2)
                self.assertTrue(all(call.args[1] <= 16000 for call in reads.call_args_list))
            with wave.open(str(wav), "wb") as wf:
                wf.setparams((1, 2, 8000, 0, "NONE", ""))
                wf.writeframes(bytes(1600))
            with self.assertRaisesRegex(ValueError, "16000Hz"):
                eval_harness._count_segments(wav)

    def test_synthetic_benchmark_passes_all_five_scenarios(self):
        metrics = eval_harness.run_synthetic_benchmark()
        self.assertEqual(metrics.scenarios_total, 5)
        self.assertEqual(metrics.scenarios_passed, 5, msg=str(metrics.scenario_results))
        self.assertEqual(metrics.false_splits, 0)
        self.assertEqual(metrics.missed_splits, 0)
        self.assertGreaterEqual(metrics.correct_fixes, 1)
        self.assertEqual(metrics.wrong_fixes, 0)
        for key in ("numbers", "negation", "domain_terms", "real_repetition", "long_sentences"):
            self.assertIn(key, metrics.slices)
            self.assertEqual(metrics.slices[key]["passed"], metrics.slices[key]["total"])
        # Synthetic runs must NOT report fake hardcoded latency numbers.
        self.assertFalse(metrics.latency_measured)
        self.assertIsNone(metrics.first_token_latency_p50_ms)
        self.assertIsNone(metrics.first_token_latency_p95_ms)
        self.assertIsNone(metrics.time_to_finalization_p50_ms)
        self.assertIsNone(metrics.time_to_finalization_p95_ms)

    def test_boundary_and_word_fix_metrics_preserve_punctuation(self):
        # False split detected when extra period inserted.
        b_false = eval_harness.evaluate_boundaries(
            "我们先看这个函数的图像。",
            "我们先看这个函数。的图像。",
        )
        self.assertEqual(b_false.false_splits, 1)
        self.assertEqual(b_false.missed_splits, 0)

        # Missed split detected when period dropped.
        b_miss = eval_harness.evaluate_boundaries(
            "我们先看这个函数。它有两个零点。",
            "我们先看这个函数它有两个零点。",
        )
        self.assertEqual(b_miss.missed_splits, 1)
        self.assertEqual(b_miss.false_splits, 0)

        # Correct vs wrong fixes.
        c_ok, w_ok = eval_harness.evaluate_word_fixes("求函数的导数。", "求函数的倒数。", "求函数的导数。")
        self.assertGreater(c_ok, 0)
        self.assertEqual(w_ok, 0)

        c_bad, w_bad = eval_harness.evaluate_word_fixes("求函数的倒数。", "求函数的倒数。", "求函数的导数。")
        self.assertEqual(c_bad, 0)
        self.assertGreater(w_bad, 0)

    def test_cli_synthetic_json_and_wav_mode(self):
        from io import StringIO
        from contextlib import redirect_stdout

        buf = StringIO()
        with redirect_stdout(buf):
            code = eval_harness.main(["--synthetic", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["scenarios_passed"], 5)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sample.wav"
            ref_path = Path(tmp) / "ref.txt"
            hyp_path = Path(tmp) / "hyp.txt"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setparams((1, 2, 16000, 0, "NONE", ""))
                wf.writeframes(bytes(16000 * 2))
            ref_path.write_text("这是第一句。第二句包含数字 3.14。", encoding="utf-8")
            hyp_path.write_text("这是第一句。第二句包含数字 3.14。", encoding="utf-8")
            metrics = eval_harness.evaluate_wav_and_reference(wav_path, ref_path, hyp_path)
            self.assertEqual(metrics.false_splits, 0)
            self.assertEqual(metrics.missed_splits, 0)
            self.assertTrue(metrics.slices["numbers"]["present"])
            # Explicit hypothesis_text works; missing hypothesis MUST raise ValueError.
            metrics_inline = eval_harness.evaluate_wav_and_reference(
                wav_path, ref_path, hypothesis_text="这是第一句。第二句包含数字 3.14。"
            )
            self.assertEqual(metrics_inline.false_splits, 0)
            with self.assertRaises(ValueError):
                eval_harness.evaluate_wav_and_reference(wav_path, ref_path)
            with self.assertRaises(ValueError):
                eval_harness.evaluate_wav_and_reference(wav_path, ref_path, Path(tmp) / "missing.txt")

    def test_word_fixes_per_hunk_classification(self):
        # 2 correct fixes + 1 wrong fix must return (2, 1), never (3, 0).
        c_mix, w_mix = eval_harness.evaluate_word_fixes(
            "甲X丙Y戊己",
            "甲乙丙丁戊己",
            "甲X丙Y戊Z",
        )
        self.assertEqual((c_mix, w_mix), (2, 1))

        # Insertion fix classified accurately.
        c_ins, w_ins = eval_harness.evaluate_word_fixes(
            "我们看这个函数。",
            "我们看函数。",
            "我们看这个函数。",
        )
        self.assertEqual((c_ins, w_ins), (1, 0))

    def test_boundaries_ignore_decimals_ellipses_abbreviations_and_support_variants(self):
        b = eval_harness.evaluate_boundaries(
            "Dr. Smith checked Fig. 2 and pi is 3.14... Done.",
            "Dr. Smith checked Fig. 2 and pi is 3.14... Done.",
        )
        self.assertEqual(b.ref_boundaries, 1)
        self.assertEqual(b.hyp_boundaries, 1)
        self.assertEqual(b.false_splits, 0)
        self.assertEqual(b.missed_splits, 0)

        # Multiple acceptable reference variants select minimum (false_splits + missed_splits).
        b_var = eval_harness.evaluate_boundaries(
            [
                "我们先看这个函数。它有两个零点。",
                "我们先看这个函数，它有两个零点。",
            ],
            "我们先看这个函数，它有两个零点。",
        )
        self.assertEqual(b_var.false_splits, 0)
        self.assertEqual(b_var.missed_splits, 0)

    def test_read_wav_pcm16_slice_and_real_report_formatter(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "stereo.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setparams((2, 2, 16000, 0, "NONE", ""))
                wf.writeframes(bytes(16000 * 4 * 4))  # 4s stereo (4 bytes/frame)
            pcm, dur = eval_harness._read_wav_pcm16_slice(wav_path, start_sec=1.0, duration_sec=2.0)
            self.assertAlmostEqual(dur, 2.0, places=3)
            self.assertEqual(len(pcm), 16000 * 2 * 2)

        report_text = eval_harness._format_real_wav_report({
            "wav_path": "demo.wav",
            "start_sec": 90.0,
            "duration_sec": 120.0,
            "segments_total": 8,
            "uncertain_count": 0,
            "uncertain_ratio": 0.0,
            "failed_count": 0,
            "failed_segments": [],
            "stuck_pending_segments": [],
            "qwen_calls": 10,
            "qwen_calls_per_100s": 8.33,
            "qwen_total_sec": 9.5,
            "qwen_avg_ms": 950.0,
            "draft_recognize_count": 400,
            "draft_avg_ms": 18.2,
            "draft_p95_ms": 29.5,
            "unfinalized_window_sec": 42.0,
            "boundary_revisions": [{
                "prev_id": "seg_0001",
                "next_id": "seg_0002",
                "mode": "patch_2unit",
                "retracted_period": True,
                "before_prev": "我们先看这个函数。",
                "before_next": "的图像。",
                "after_prev": "我们先看这个函数",
                "after_next": "的图像。",
            }],
            "period_retractions": 1,
            "context_hints_used": [],
            "hallucination_qintangge_count": 0,
            "segments": [{
                "id": "seg_0001",
                "start_sec": 0.0,
                "end_sec": 12.0,
                "state": "finalized",
                "uncertain": False,
                "failed": False,
                "text": "我们先看这个函数",
            }],
        })
        self.assertIn("period_retractions=1", report_text)
        self.assertIn("RETRACT_PERIOD", report_text)
        self.assertIn("Unfinalized window before save: 42.0s", report_text)


if __name__ == "__main__":
    unittest.main()
