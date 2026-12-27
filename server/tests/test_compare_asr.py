import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import compare_asr


class CompareAsrTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.argv = [tmp.name, "--prefix", "test", "--before", "base", "--after", "tuned", "--reference", "ref1"]

    def write_clip(self, stem, reference, before, after):
        (self.directory / f"{stem}.ref1.txt").write_text(reference, encoding="utf-8")
        for label, text in (("base", before), ("tuned", after)):
            report = {"rendered_text": text, "start_sec": 0, "wav_path": f"{stem}.wav",
                      "pcm_sha256": "a" * 64}
            (self.directory / f"{stem}.{label}.json").write_text(json.dumps(report), encoding="utf-8")

    def assert_cli_error(self, message):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            compare_asr.main(self.argv)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, err.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_split_keeps_alignment_even_at_a_repeated_syllable(self):
        self.write_clip("test", "甲，乙乙丙！", "甲乙丙", "甲乙乙丙")
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(compare_asr.main(self.argv + ["--split-at", "2", "--deletion-bounds"]), 0)
        data = json.loads(out.getvalue())
        clip = data["clips"][0]
        left, right = clip["sections"]
        self.assertEqual([(r["start"], r["end"]) for r in (left, right)], [(0, 2), (2, 4)])
        self.assertEqual(clip["deletion_changes"]["recovered"], 1)
        self.assertEqual(sum(r["deletion_changes"]["recovered"] for r in (left, right)), 1)
        for part in (left, right):
            self.assertEqual(part["after"]["character_errors"], 0)
            self.assertEqual(part["invariant_changes"]["recovered"], 0)
            self.assertEqual(part["invariant_changes"]["ambiguous_before"], 1)

    def test_split_assigns_insertions_to_next_character_or_final_section(self):
        self.write_clip("test", "甲乙丙丁", "先甲乙中丙丁后", "甲错丙")
        data = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1", split_at=2)
        left, right = data["clips"][0]["sections"]
        self.assertEqual(left["before"]["insertions"], 1)
        self.assertEqual(right["before"]["insertions"], 2)
        self.assertEqual(left["after"]["substitutions"], 1)
        self.assertEqual(right["after"]["deletions"], 1)
        self.assertEqual(right["deletion_changes"]["lost_correct"], 1)
        self.assertNotIn("invariant_changes", left)
        self.assertEqual(right["after"]["cer"], 0.5)

    def test_split_rejects_ambiguous_or_empty_sections(self):
        self.write_clip("test01", "啊甲，乙。", "甲乙", "甲乙")
        self.argv.extend(["--ignore-fillers", "--split-at", "0"])
        self.assert_cli_error("inside the normalized reference")
        self.argv[-1] = "2"
        self.assert_cli_error("inside the normalized reference")
        self.argv[-1] = "1"
        self.write_clip("test02", "丙丁", "丙丁", "丙丁")
        self.assert_cli_error("exactly one recording")

    def test_first_visible_corrections_score_separately_from_save(self):
        self.write_clip("test", "甲乙", "甲乙", "甲乙")
        for tag, early in (("base", "丙"), ("tuned", "乙")):
            path = self.directory / f"test.{tag}.json"
            original = json.loads(path.read_text())
            original.update(samples=80, correction_ms={"count": 2}, first_pass=[[35, 80, early], [0, 35, "甲"]],
                            first_corrections_sha256=tag, visible_drafts_sha256="same")
            path.write_text(json.dumps(original))
        for flags in ([], ["--first-pass"]):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(compare_asr.main(self.argv + flags), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(bool(report.get("first_pass")), bool(flags))
            total = report["total"]
            self.assertEqual(total["before"]["substitutions"], int(bool(flags)))
            self.assertEqual(total["after"]["character_errors"], 0)
            self.assertTrue(total["same_visible_drafts"])
            self.assertFalse(total["same_first_corrections"])
            self.assertNotIn("丙", json.dumps(report, ensure_ascii=False))

    def test_never_substitute_saved_text_for_bad_first_pass(self):
        self.write_clip("test", "课", "课", "课")
        self.argv.append("--first-pass")
        self.assert_cli_error("incomplete first_pass")
        path = self.directory / "test.base.json"
        for row, reason in (([1, 6, "下"], "overlapping"), ([5, 6, ""], "invalid"),
                            ([5, 11, "下"], "invalid"), ([True, 8, "下"], "invalid"), ([5, "课"], "invalid")):
            with self.subTest(row=row):
                path.write_text(json.dumps({"samples": 10, "correction_ms": {"count": 2},
                                            "first_pass": [[0, 5, "上"], row]}))
                self.assert_cli_error(reason)
        self.assertEqual(compare_asr._first_pass_text(
            {"samples": 10, "correction_ms": {"count": 0}, "first_pass": []}, "silent"), "")

    def readings(self):
        # Corrections can arrive out of order. Count the last hypothesis
        # for each cut, never concatenate every partial update.
        return {
            "samples": 300, "rendered_text": "终稿",
            "draft_updates": [[0, 35, "甲"], [0, 90, "甲错"], [100, 150, "误"], [100, 150, "错丁"]],
            "draft_ms": {"count": 4, "max": 150},
            "first_pass": [[100, 300, "丙丁"], [0, 100, "甲乙"]],
            "correction_ms": {"count": 2}, "events": {"correction_ms": [[300, 801], [100, 800]]},
        }

    def test_drafts_and_first_corrections_under_a_budget_are_separate(self):
        one, two = self.readings(), self.readings()
        two["draft_updates"][1][2] = "甲乙"
        two["events"]["correction_ms"][0][1] = 750
        self.assertEqual(compare_asr._draft_text(one, "test"), "甲错错丁")
        self.assertEqual(compare_asr._draft_text(one, "test", 800), "甲乙错丁")
        self.write_clip("test", "甲乙丙丁", "", "")
        for label, sample in (("base", one), ("tuned", two)):
            (self.directory / f"test.{label}.json").write_text(json.dumps(sample))
        for args, result_key, errors in [(["--drafts"], "drafts", (2, 1)),
                                         (["--budget-ms", "800"], "budget_ms", (1, 0))]:
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(compare_asr.main(self.argv + args), 0)
            report = json.loads(out.getvalue())
            self.assertTrue(report[result_key])
            if result_key == "budget_ms":
                expected = {"before": 1, "after": 2, "cuts": 2}
                self.assertEqual(report["clips"][0]["on_time"], expected)
                self.assertEqual(report["total"]["on_time"], expected)
            else:
                self.assertNotIn("on_time", report["total"])
            self.assertEqual(tuple(report["total"][k]["character_errors"] for k in ("before", "after")), errors)
            for private in ("终稿", "甲", "乙", "错"):
                self.assertNotIn(private, out.getvalue())
        two["first_pass"][0][0] = 110
        two["draft_updates"] = [[0, 35, "甲"], [0, 90, "甲乙"], [110, 150, "错"], [110, 150, "丙丁"]]
        (self.directory / "test.tuned.json").write_text(json.dumps(two))
        self.argv += ["--budget-ms", "800"]
        self.assert_cli_error("matching audio cuts")

    def test_pending_refresh_uses_its_own_time_and_never_counts_as_a_correction(self):
        report = self.readings()
        report["refresh_updates"] = [[100, 300, "改丁"]]
        report["refresh_ms"] = {"count": 1}
        report["events"]["refresh_ms"] = [[300, 400]]
        for ms, expected in [(None, "甲错错丁"), (399, "甲错错丁"), (400, "甲错改丁"),
                             (800, "甲乙改丁"), (801, "甲乙丙丁")]:
            self.assertEqual(compare_asr._draft_text(report, "test", ms), expected)
        for stamp in ([300, 802], [290, 400], [300, -1]):
            report["events"]["refresh_ms"] = [stamp]
            with self.assertRaisesRegex(ValueError, "refresh"):
                compare_asr._draft_text(report, "test", 800)
        del report["refresh_updates"]
        with self.assertRaisesRegex(ValueError, "refresh_updates"):
            compare_asr._draft_text(report, "test", 800)

    def test_budget_never_reads_a_future_draft_or_mismatched_time(self):
        for changes, reason in [
            (dict(draft_ms={"count": 4, "max": 2000}), "after the selected budget"),
            (dict(draft_ms={"count": 3}), "incomplete draft_updates"),
            (dict(events={}), "missing correction times"),
            (dict(events={"correction_ms": [[100, 100], [300, 400]]}), "mismatched"),
            (dict(events={"correction_ms": [[300, 800], [100, -1]]}), "mismatched"),
            (dict(draft_updates=[[0, 70, "甲"], [0, 50, "甲乙"]], draft_ms={"count": 2}), "backwards"),
            (dict(draft_updates=[[0, 102, "甲"]], draft_ms={"count": 1, "max": 1}), "past its cut"),
            (dict(draft_updates=[[5, 18, "甲"]], draft_ms={"count": 1, "max": 1}), "matching first"),
            (dict(draft_updates=[[0, 70, "甲"], [50, 90, "乙"]], draft_ms={"count": 2}), "overlapping"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                compare_asr._draft_text(self.readings() | changes, "clip", 800)
        silent = self.readings() | {"draft_ms": {"count": 0}, "draft_updates": []}
        self.assertEqual(compare_asr._draft_text(silent, "speech", 800), "甲乙")
        self.assertEqual(compare_asr._draft_text(silent, "speech"), "")
        self.argv.extend(["--budget-ms", "-1"])
        self.assert_cli_error("nonnegative integer")
        self.argv.append("--drafts")
        self.assert_cli_error("Select only one")

    def test_paired_counts_and_reference_weighted_cer(self):
        self.write_clip("test.2", "A，值是−3.14％。", "a值为3.14%", "a值是-3.14%")
        self.write_clip("test.1", "甲", "", "甲乙")
        (self.directory / "other.base.json").touch()
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(compare_asr.main(self.argv), 0)
        report = json.loads(out.getvalue())
        self.assertNotIn("甲", json.dumps(report, ensure_ascii=False))
        self.assertEqual([clip["id"] for clip in report["clips"]], ["test.1", "test.2"])
        short, long = report["clips"]
        self.assertEqual(short["before"]["deletions"], 1)
        self.assertEqual(short["after"]["insertions"], 1)
        self.assertEqual(long["after"]["cer"], 0)
        total = report["total"]
        self.assertEqual(total["reference_chars"], 10)
        self.assertEqual(total["before"], {
            "substitutions": 1, "deletions": 2, "insertions": 0, "character_errors": 3, "cer": 0.3,
        })
        self.assertEqual(total["after"]["cer"], 0.1)
        self.assertAlmostEqual(total["cer_delta"], -0.2)
        self.assertFalse(total["same_text"])
        self.assertNotIn("same_draft", total)
        self.assertNotIn("replay_sec", total)

    def test_number_formatting_is_optional_symmetric_and_preserves_wrong_values(self):
        self.write_clip(
            "test1", "一九三七年九月二十三日，负百分之七十六。",
            "1937年9月23日，-76%。", "1937年9月24日，76%。",
        )
        self.write_clip("test2", "嗯，结果是3.10。", "结果是三点一零。", "结果是三点一。")
        raw = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertNotIn("normalize_numbers", raw)
        self.assertGreater(raw["total"]["before"]["deletions"], 0)
        out = StringIO()
        with redirect_stdout(out):
            compare_asr.main(self.argv + ["--normalize-numbers", "--ignore-fillers", "--deletion-bounds"])
        report = json.loads(out.getvalue())
        self.assertTrue(report["normalize_numbers"])
        self.assertEqual(report["total"]["before"]["character_errors"], 0)
        self.assertEqual(report["total"]["after"]["deletions"], 2)
        self.assertEqual(report["total"]["after"]["substitutions"], 1)
        self.assertEqual(report["total"]["deletion_bounds"]["after"], {"min": 2, "max": 2})
        self.assertFalse(report["total"]["same_text"])

    def test_comparison_checks_draft_even_if_rendered_text_is_identical(self):
        for stem in ("test1", "test2"):
            self.write_clip(stem, "甲", "甲", "甲")
            for label, elapsed in (("base", 1.2), ("tuned", 0.8)):
                path = self.directory / f"{stem}.{label}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                data.update(replay_sec=elapsed, draft_sha256="a" if stem == "test1" else label)
                path.write_text(json.dumps(data), encoding="utf-8")
        result = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertTrue(result["total"]["same_text"])
        self.assertFalse(result["total"]["same_draft"])
        self.assertTrue(result["clips"][0]["same_draft"])
        self.assertEqual(result["total"]["replay_sec"], {"before": 2.4, "after": 1.6})

    def test_ignore_fillers_realigns_both_sides_and_keeps_the_raw_text_check(self):
        self.write_clip("test1", "嗯，甲呃乙啊丙", "甲乙丙", "嗯，甲呃乙啊丙哎")
        self.write_clip("test2", "甲，哦，不是乙", "甲是乙", "甲不是乙")
        raw = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertNotIn("ignored_characters", raw)
        self.assertEqual(raw["clips"][0]["before"]["deletions"], 3)
        self.assertEqual(raw["clips"][0]["after"]["insertions"], 1)
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(compare_asr.main(self.argv + ["--ignore-fillers"]), 0)
        filtered = json.loads(out.getvalue())
        self.assertEqual(filtered["ignored_characters"], "呃嗯啊哦哎")
        self.assertEqual(filtered["total"]["reference_chars"], 7)
        self.assertEqual(filtered["total"]["before"]["deletions"], 1)
        self.assertEqual(filtered["total"]["deletion_changes"]["recovered"], 1)
        self.assertEqual(filtered["total"]["after"]["cer"], 0.0)
        self.assertFalse(filtered["clips"][0]["same_text"])

    def test_filler_only_reference_is_not_silently_excluded(self):
        self.write_clip("test1", "嗯，啊", "嗯", "啊")
        self.argv.append("--ignore-fillers")
        self.assert_cli_error("empty reference")

    def test_deletion_bounds_include_ambiguous_edits_without_changing_cer(self):
        # 甲乙 -> 乙甲 admits two substitutions or one deletion and one insertion.
        self.write_clip("test1", "甲，嗯乙", "乙甲", "甲乙")
        self.write_clip("test2", "甲乙丙", "啊", "丙")
        plain = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1", ignore_fillers=True)
        self.assertNotIn("deletion_bounds", plain["total"])
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(compare_asr.main(self.argv + ["--ignore-fillers", "--deletion-bounds"]), 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["clips"][0]["deletion_bounds"]["before"], {"min": 0, "max": 1})
        self.assertEqual(data["clips"][1]["deletion_bounds"]["before"], {"min": 3, "max": 3})
        self.assertEqual(data["total"]["deletion_bounds"], {
            "before": {"min": 3, "max": 4}, "after": {"min": 2, "max": 2},
        })
        for row in [*data["clips"], data["total"]]:
            row.pop("deletion_bounds")
            row.pop("deletion_agreement")
            row.pop("invariant_changes")
        self.assertEqual(plain, data)

    def test_forward_and_reverse_paths_identify_different_copies_of_a_repeat(self):
        self.write_clip("test1", "要好好学", "要好学", "要好好学")
        self.write_clip("test2", "要好好学", "要好好学", "要好学")
        self.write_clip("test3", "甲乙丙丁戊", "甲丙丁戊", "甲乙丙戊")
        self.write_clip("test4", "甲乙丙", "甲丙", "甲丁丙")
        report = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1", deletion_bounds=True)
        total = report["total"]
        self.assertEqual(total["deletion_changes"]["recovered"], 2)
        self.assertEqual(total["deletion_changes"]["lost_correct"], 2)
        self.assertEqual(total["deletion_agreement"], {"recovered": 1, "lost_correct": 1})
        self.assertEqual(total["invariant_changes"], {
            "recovered": 1, "lost_correct": 1,
            "fixed_substitution": 0, "new_substitution": 0,
            "ambiguous_before": 2, "ambiguous_after": 2,
        })
        for i, row in enumerate(report["clips"]):
            self.assertEqual(row["deletion_agreement"], {"recovered": int(i == 2), "lost_correct": int(i == 2)})

    def test_deletion_bounds_prioritize_fewer_edits_over_fewer_deletions(self):
        for ref, text, edits, deleted in (
            ("甲乙丙丁", "乙丙丁甲", 2, 1), ("甲", "甲乙乙乙", 3, 0),
            ("甲甲甲", "甲", 2, 2), ("甲乙", "甲乙", 0, 0),
        ):
            with self.subTest(ref=ref, text=text):
                self.assertEqual(compare_asr._deletion_bounds(ref, text, edits),
                                 {"min": deleted, "max": deleted})

    def test_a_deletion_becoming_a_substitution_is_not_a_recovered_character(self):
        self.write_clip("test1", "甲乙丙", "甲丙", "甲，乙丙")
        self.write_clip("test2", "甲乙丙", "甲丙", "甲丁丙")
        self.write_clip("test3", "甲乙丙", "甲乙丙", "甲丙")
        self.write_clip("test4", "甲乙丙", "甲丁丙", "甲丙")
        self.write_clip("test5", "甲乙丙", "甲丙", "甲丙")
        result = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertEqual(result["clips"][0]["deletion_changes"]["recovered"], 1)
        self.assertEqual(result["clips"][1]["deletion_changes"]["recovered"], 0)
        self.assertEqual(result["total"]["deletion_changes"], {
            "recovered": 1, "still_missing": 1, "now_substituted": 1,
            "lost_correct": 1, "lost_substitution": 1,
        })
        self.assertEqual(result["total"]["before"]["deletions"], 3)
        self.assertEqual(result["total"]["after"]["deletions"], 3)
        self.assertEqual(result["total"]["clip_outcomes"]["character_errors"],
                         {"improved": 1, "unchanged": 3, "worsened": 1})
        self.assertEqual(result["total"]["clip_outcomes"]["deletions"],
                         {"improved": 2, "unchanged": 1, "worsened": 2})

    def test_transition_rows_reveal_new_errors_even_when_another_word_was_fixed(self):
        for i, old in enumerate(("乙", "", "丁")):
            for j, new in enumerate(("乙", "", "戊")):
                self.write_clip(f"test{i}{j}", "甲乙丙", "甲" + old + "丙", "甲" + new + "丙")
        self.write_clip("testextra", "甲乙", "甲多乙", "甲乙")
        result = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertEqual(result["total"]["reference_transitions"], {
            "correct": {"correct": 21, "deleted": 1, "substituted": 1},
            "deleted": {"correct": 1, "deleted": 1, "substituted": 1},
            "substituted": {"correct": 1, "deleted": 1, "substituted": 1},
        })
        self.assertEqual(result["total"]["before"]["insertions"], 1)
        for clip in result["clips"]:
            matrix = clip["reference_transitions"]
            self.assertEqual(sum(sum(row.values()) for row in matrix.values()), clip["reference_chars"])
            self.assertEqual(sum(matrix["deleted"].values()), clip["before"]["deletions"])
            self.assertEqual(sum(row["substituted"] for row in matrix.values()), clip["after"]["substitutions"])

    def test_live_pair_keeps_each_latency_distribution_separate_and_private(self):
        times = {"count": 3, "mean": 45.0, "median": 37, "p95": 71, "p99": 71}
        for stem in ("test1", "test2"):
            self.write_clip(stem, "这是原文", "这是原文", "这是原文")
            for label, save in (("base", 611), ("tuned", 412)):
                path = self.directory / f"{stem}.{label}.json"
                doc = json.loads(path.read_text())
                doc.update(samples=21522, first_draft_ms=384.1, save_ms=save,
                           draft_ms=dict(times, note="私密"), correction_ms={"count": 0},
                           send_lag_ms=dict(times, p95=-1))
                path.write_text(json.dumps(doc))
        result = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertNotIn("live", result["total"])
        for clip in result["clips"]:
            for side, save in (("before", 611), ("after", 412)):
                self.assertEqual(clip["live"][side],
                                 {"draft_ms": times, "first_draft_ms": 384.1, "save_ms": save})
        path = self.directory / "test2.base.json"
        path.write_text(json.dumps(dict(doc, samples=21523)))
        self.assert_cli_error("mismatched samples")

    def test_missing_pair_is_an_error_even_with_other_complete_clips(self):
        self.assert_cli_error("No matching files")
        self.write_clip("test1", "甲", "甲", "甲")
        for suffix in ("ref1.txt", "base.json", "tuned.json"):
            with self.subTest(suffix=suffix):
                self.write_clip("test2", "乙", "乙", "乙")
                (self.directory / f"test2.{suffix}").unlink()
                self.assert_cli_error(f"test2.{suffix}")

    def test_last_revisions_and_finalizations_are_compared_separately(self):
        stats = dict(count=1, mean=5, median=5, p95=5, p99=5, max=5, note="私密")
        def report(a, b):
            return dict(samples=100, pcm_sha256="same", rendered_text="讲课",
                        last_revision_ms=stats, finalized_ms=stats,
                        events={"last_revision_ms": [[80, a]], "finalized_ms": [[80, b]]})

        live = compare_asr._replay_comparison(report(8, 11), report(6, 12))["live"]
        self.assertEqual(live["paired"]["last_revision_ms"]["median_delta_ms"], -2)
        self.assertEqual(live["paired"]["finalized_ms"]["median_delta_ms"], 1)
        self.assertEqual(live["after"]["last_revision_ms"]["max"], 5)
        self.assertNotIn("私密", json.dumps(live, ensure_ascii=False))

    def test_paired_live_updates_exclude_duplicate_offsets_and_changed_boundaries(self):
        self.write_clip("test", "录音", "录音", "录音")
        for label, events in (
            ("base", [[10, 48], [20, 60], [20, 50], [30, 70], [40, 33]]),
            ("tuned", [[30, 73], [10, 35], [20, 30], [50, 30]]),
        ):
            path = self.directory / f"test.{label}.json"
            doc = json.loads(path.read_text())
            doc.update(samples=50, events={"draft_ms": events},
                       draft_ms=dict(count=len(events), mean=45, median=33, p95=73, p99=73))
            path.write_text(json.dumps(doc))
        result = compare_asr.compare(self.directory, "test", "base", "tuned", "ref1")
        self.assertEqual(result["clips"][0]["live"]["paired"]["draft_ms"], {
            "matched": 2, "unmatched_before": 3, "unmatched_after": 2, "faster": 1,
            "slower": 1, "median_delta_ms": -5,
        })
        events[0][0] = 51
        path.write_text(json.dumps(doc))
        self.assert_cli_error("Invalid draft_ms event")
        events.pop()
        path.write_text(json.dumps(doc))
        self.assert_cli_error("Invalid draft_ms event count")

    def test_rejects_empty_reference_invalid_report_and_mismatched_slice(self):
        self.write_clip("test1", "。\n！", "甲", "乙")
        self.assert_cli_error("empty reference")
        self.write_clip("test1", "甲", "甲", "乙")
        for data, error in (
            ("{", "invalid JSON"),
            ('{"rendered_text": null}', "rendered_text"),
            ('{"rendered_text": "甲", "start_sec": 1}', "mismatched start_sec"),
            ('{"rendered_text": "甲", "wav_path": "test2.wav"}', "mismatched wav_path"),
            (json.dumps({"rendered_text": "甲", "pcm_sha256": "b" * 64}), "mismatched pcm_sha256"),
        ):
            with self.subTest(data=data):
                (self.directory / "test1.base.json").write_text(data, encoding="utf-8")
                self.assert_cli_error(error)


if __name__ == "__main__":
    unittest.main()
