import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from document import (
    LectureDocument,
    UserEditPatch,
    merge_asr_with_user_edits,
)


class MergeAnchorTests(unittest.TestCase):
    def test_anchor_edit_survives_mid_sentence_insertion(self):
        old_asr = "求这个函数的倒数"
        user_text = "求这个函数的导数"
        edits = [
            UserEditPatch(
                old_text="倒数",
                new_text="导数",
                left_context="求这个函数的",
                right_context="",
                start_hint=6,
                end_hint=8,
            )
        ]
        new_asr = "求这个函数在零点处的倒数"
        merged, conflict = merge_asr_with_user_edits(old_asr, user_text, new_asr, edits)
        self.assertEqual(merged, "求这个函数在零点处的导数")
        self.assertFalse(conflict)

    def test_deletion_tombstone_prevents_restoration_and_keeps_punct(self):
        old_asr = "这个这个函数"
        user_text = "这个函数"
        edits = [
            UserEditPatch(
                old_text="这个",
                new_text="",
                left_context="",
                right_context="这个函数",
                start_hint=0,
                end_hint=2,
            )
        ]
        merged1, conflict1 = merge_asr_with_user_edits(old_asr, user_text, "这个这个函数", edits)
        self.assertEqual(merged1, "这个函数")
        self.assertFalse(conflict1)

        merged2, conflict2 = merge_asr_with_user_edits(old_asr, user_text, "这个这个函数。", edits)
        self.assertEqual(merged2, "这个函数。")
        self.assertFalse(conflict2)

    def test_full_segment_deletion_tombstone(self):
        old_asr = "我们看看这个"
        edits = [UserEditPatch(old_text="我们看看这个", new_text="", start_hint=0, end_hint=6)]
        merged, conflict = merge_asr_with_user_edits(old_asr, "", "我们看看这个。", edits)
        self.assertEqual(merged, "")
        self.assertFalse(conflict)

        merged_tail, conflict_tail = merge_asr_with_user_edits(old_asr, "", "我们看看这个概念", edits)
        self.assertEqual(merged_tail, "概念")
        self.assertFalse(conflict_tail)

    def test_ambiguous_duplicate_context_sets_conflict_and_appends_suffix(self):
        old_asr = "看这个和这个"
        user_text = "看那个和这个"
        edits = [
            UserEditPatch(
                old_text="这个",
                new_text="那个",
                left_context="看",
                right_context="和这个",
                start_hint=1,
                end_hint=3,
            )
        ]
        new_asr = "看这个和这个，看这个和这个。补充说明"
        merged, conflict = merge_asr_with_user_edits(old_asr, user_text, new_asr, edits)
        self.assertTrue(conflict)
        self.assertTrue(merged.startswith("看那个和这个"))
        self.assertTrue(merged.endswith("。补充说明"))

    def test_zero_match_conflict_preserves_user_and_appends_unambiguous_suffix(self):
        old_asr = "求这个函数的倒数"
        user_text = "求这个函数的导数"
        edits = [
            UserEditPatch(
                old_text="倒数",
                new_text="导数",
                left_context="求这个函数的",
                right_context="",
                start_hint=6,
                end_hint=8,
            )
        ]
        new_asr = "完全不同的识别结果然后求极值"
        merged, conflict = merge_asr_with_user_edits(old_asr, user_text, new_asr, edits)
        self.assertTrue(conflict)
        self.assertTrue(merged.startswith("求这个函数的导数"))


class LectureDocumentTests(unittest.TestCase):
    def test_title_before_first_word_inserts_into_empty_client_document(self):
        doc = LectureDocument("title")
        status, first = doc.apply_client_edit("title", 0, [
            {"start": 0, "end": 0, "old_text": "", "new_text": "课堂笔记\n"}
        ])
        self.assertEqual(status, "applied")
        self.assertEqual((first["replace_from_index"], first["replace_delete_count"]), (0, 0))
        self.assertEqual(first["acked_edit_ids"], ["title"])
        doc.update_draft(doc.next_seg_id(), 0, 4800, "第一题")
        self.assertEqual(doc.rendered_text(), "课堂笔记\n第一题")

    def test_history_roundtrip_across_draft_growth_breaks_and_middle_edit(self):
        doc = LectureDocument("history")
        for i in range(40):
            doc.update_draft(f"seg_{i:04d}", i * 100, i * 100 + 100, f"{i}😀求倒数。")
        version = doc.doc_version
        base = doc.rendered_text()
        doc.insert_paragraph_break("seg_0005", 600)
        doc.update_draft("seg_0007", 700, 800, "前面的内容改变了长度。")
        doc.apply_client_edit("mid", doc.doc_version, [
            {"start": 0, "end": 1, "old_text": "0", "new_text": "第零题"}
        ])
        for i in range(10):
            doc.update_draft("seg_0039", 3900, 4000 + i, f"结尾补充{i}")
        state = json.loads(json.dumps(doc.to_dict()))
        restored = LectureDocument.from_dict(state)
        self.assertEqual(len(restored._version_history), 25)
        for ver, entries in restored._version_history.items():
            self.assertEqual(entries, doc._version_history[ver])
            self.assertEqual(restored._version_text(ver), doc._version_text(ver))
        self.assertEqual(restored._version_text(version), base)
        self.assertEqual(restored._version_text(doc.doc_version), doc.rendered_text())
        self.assertEqual(restored._version_history[doc.doc_version], doc._build_version_history_entry())
        # Older state files contained full versions without suffix compression.
        state.pop("previous_versions")
        state["version_history"] = {str(k): list(v) for k, v in restored._version_history.items()}
        legacy = LectureDocument.from_dict(state)
        self.assertEqual(legacy._version_history, restored._version_history)
        target = base.index("倒数", base.index("27😀"))
        for loaded in (restored, legacy):
            with patch("document.SequenceMatcher", side_effect=AssertionError("Unexpected full-text diff")):
                status, _ = loaded.apply_client_edit("late", version, [
                    {"start": target, "end": target + 2, "old_text": "倒数", "new_text": "导数"}
                ])
            self.assertEqual(status, "applied")
            self.assertEqual(loaded.get_segment("seg_0027").text, "27😀求导数。")
            self.assertEqual(loaded.rendered_text().count("导数"), 1)

    def test_evicted_base_does_not_patch_unrelated_number_at_old_offset(self):
        doc = LectureDocument("history", max_history=2)
        doc.update_draft("seg_0001", 0, 8000, "温度是5度")
        version = doc.doc_version
        doc.update_draft("seg_0001", 0, 16000, "打开第5章。温度是5度")
        doc.update_draft("seg_0002", 16000, 17000, "。")
        status, _ = doc.apply_client_edit("late", version, [
            {"start": 3, "end": 4, "old_text": "5", "new_text": "7",
             "left_context": "温度是", "right_context": "度"}
        ])
        self.assertEqual(status, "applied")
        self.assertEqual(doc.rendered_text(), "打开第5章。温度是7度。")

    def test_edit_draft_then_refine_and_later_repeat_segment(self):
        doc = LectureDocument("lec_1")
        patch1 = doc.update_draft("seg_0001", 0, 16000, "这个这个函数")
        self.assertIsNotNone(patch1)
        self.assertEqual(doc.rendered_text(), "这个这个函数")

        status, edit_patch = doc.apply_client_edit(
            "e1",
            doc.doc_version,
            [
                {
                    "start": 0,
                    "end": 2,
                    "old_text": "这个",
                    "new_text": "",
                    "left_context": "",
                    "right_context": "这个函数",
                }
            ],
        )
        self.assertEqual(status, "applied")
        self.assertEqual(edit_patch["acked_edit_ids"], ["e1"])
        self.assertEqual(doc.rendered_text(), "这个函数")

        # Duplicate edit_id is idempotent.
        dup_status, dup_patch = doc.apply_client_edit("e1", 1, [{"start": 0, "end": 2, "old_text": "这个", "new_text": ""}])
        self.assertEqual(dup_status, "duplicate")
        self.assertIsNone(dup_patch)

        # Late ASR on seg_0001 must not restore deleted "这个".
        p_asr = doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "这个这个函数。", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        self.assertIsNotNone(p_asr)
        self.assertEqual(doc.rendered_text(), "这个函数。")

        # A later segment genuinely saying "这个" must still display "这个".
        doc.update_draft("seg_0002", 16000, 32000, "这个")
        self.assertEqual(doc.rendered_text(), "这个函数。这个")

        # Echoing back the already-merged segment text (e.g. CorrectorEngine metadata update)
        # must NEVER apply the deletion tombstone a second time to the surviving "这个".
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "这个函数。", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        self.assertEqual(doc.rendered_text(), "这个函数。这个")

    def test_delete_entire_segment_keeps_segment_and_tombstone(self):
        doc = LectureDocument("lec_del")
        doc.update_draft("seg_0001", 0, 8000, "废话一句")
        status, _ = doc.apply_client_edit(
            "e_del",
            doc.doc_version,
            [{"start": 0, "end": 4, "old_text": "废话一句", "new_text": "", "left_context": "", "right_context": ""}],
        )
        self.assertEqual(status, "applied")
        seg = doc.get_segment("seg_0001")
        self.assertIsNotNone(seg)
        self.assertEqual(seg.text, "")
        self.assertTrue(seg.user_touched_boundary)
        self.assertEqual(len(seg.user_edits), 1)

        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "废话一句。", "state": "provisional", "sample_start": 0, "sample_end": 8000}],
        )
        self.assertEqual(doc.rendered_text(), "")

    def test_stale_asr_version_and_finalized_guard(self):
        doc = LectureDocument("lec_guard")
        doc.update_draft("seg_0001", 0, 8000, "你好")
        seg = doc.get_segment("seg_0001")
        old_ver = seg.asr_version

        doc.apply_client_edit(
            "e1",
            doc.doc_version,
            [{"start": 0, "end": 2, "old_text": "你好", "new_text": "您好", "left_context": "", "right_context": ""}],
        )
        # Expected old asr_version must be ignored.
        ignored = doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "你好世界", "state": "provisional", "sample_start": 0, "sample_end": 8000}],
            expected_asr_versions={"seg_0001": old_ver},
        )
        self.assertIsNone(ignored)
        self.assertEqual(doc.rendered_text(), "您好")

        doc.finalize_segments(["seg_0001"])
        ignored_final = doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "覆盖", "state": "provisional", "sample_start": 0, "sample_end": 8000}],
        )
        self.assertIsNone(ignored_final)
        self.assertEqual(doc.rendered_text(), "您好")

    def test_conflict_blocks_auto_finalization_but_force_save_allows(self):
        doc = LectureDocument("lec_conflict")
        doc.update_draft("seg_0001", 0, 8000, "看这个和这个")
        doc.apply_client_edit(
            "e1",
            doc.doc_version,
            [{"start": 1, "end": 3, "old_text": "这个", "new_text": "那个", "left_context": "看", "right_context": "和这个"}],
        )
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "看这个和这个，看这个和这个。结尾", "state": "finalized", "sample_start": 0, "sample_end": 8000}],
        )
        seg = doc.get_segment("seg_0001")
        self.assertTrue(seg.edit_conflict)
        self.assertNotEqual(seg.state, "finalized")
        self.assertIsNone(doc.finalize_segments(["seg_0001"], force_save=False))
        self.assertIsNotNone(doc.finalize_segments(["seg_0001"], force_save=True))
        self.assertEqual(doc.get_segment("seg_0001").state, "finalized")

    def test_deferred_edit_retries_on_update_draft_and_apply_asr_update(self):
        doc = LectureDocument("lec_defer")
        # Edit arrives before segment text exists.
        status, patch = doc.apply_client_edit(
            "e_early",
            1,
            [{"start": 0, "end": 2, "old_text": "倒数", "new_text": "导数", "left_context": "", "right_context": ""}],
        )
        self.assertEqual(status, "deferred")
        self.assertIsNone(patch)
        self.assertEqual(len(doc.pending_edits), 1)

        # Draft arrives containing "倒数" -> deferred edit auto-applies atomically!
        shadow = []
        p2 = doc.update_draft("seg_0001", 0, 8000, "倒数定义")
        self.assertEqual(doc.rendered_text(), "导数定义")
        self.assertIn("e_early", p2["acked_edit_ids"])
        self.assertEqual(doc.pending_edits, [])
        # Verify patch slice indices match pre-mutation shadow list length (0).
        self.assertEqual(p2["replace_from_index"], 0)
        self.assertEqual(p2["replace_delete_count"], 0)
        shadow[p2["replace_from_index"]:p2["replace_from_index"] + p2["replace_delete_count"]] = p2["segments"]
        self.assertEqual("".join(s["text"] for s in shadow), doc.rendered_text())

        # Also test deferred retry via apply_asr_update.
        status2, _ = doc.apply_client_edit(
            "e_early2",
            doc.doc_version,
            [{"start": 0, "end": 2, "old_text": "极值", "new_text": "最值", "left_context": "", "right_context": ""}],
        )
        self.assertEqual(status2, "deferred")
        p3 = doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "导数定义与极值", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        self.assertEqual(doc.rendered_text(), "导数定义与最值")
        self.assertIn("e_early2", p3["acked_edit_ids"])
        shadow[p3["replace_from_index"]:p3["replace_from_index"] + p3["replace_delete_count"]] = p3["segments"]
        self.assertEqual("".join(s["text"] for s in shadow), doc.rendered_text())

    def test_emoji_unicode_codepoint_indices_and_history_mapping(self):
        doc = LectureDocument("lec_emoji")
        doc.update_draft("seg_0001", 0, 8000, "😀你好世界")
        base_ver = doc.doc_version
        # In Python/Unicode code points: 😀 is index 0, 你 is 1, 好 is 2.
        status, _ = doc.apply_client_edit(
            "e_emoji",
            base_ver,
            [{"start": 1, "end": 3, "old_text": "你好", "new_text": "您好", "left_context": "😀", "right_context": "世界"}],
        )
        self.assertEqual(status, "applied")
        self.assertEqual(doc.rendered_text(), "😀您好世界")

        # Edit based on stale version before draft extended.
        doc.update_draft("seg_0001", 0, 16000, "😀你好世界！")
        status2, _ = doc.apply_client_edit(
            "e_stale_base",
            base_ver,
            [{"start": 3, "end": 5, "old_text": "世界", "new_text": "课堂", "left_context": "好", "right_context": ""}],
        )
        self.assertEqual(status2, "applied")
        self.assertEqual(doc.rendered_text(), "😀您好课堂！")

    def test_bounded_history_eviction_and_serialization_roundtrip(self):
        doc = LectureDocument("lec_hist", max_history=5)
        for i in range(12):
            doc.update_draft("seg_0001", 0, 8000 + i, f"第{i}次")
        self.assertLessEqual(len(doc._version_texts), 5)

        doc.insert_paragraph_break("seg_0001", 9000)
        doc.record_pause_marker("pm_1", 9000, "manual")
        doc.record_audio_gap("gap_1", 10000, 500, "mic_error")
        data = doc.to_dict()
        restored = LectureDocument.from_dict(data)
        self.assertEqual(restored.rendered_text(), doc.rendered_text())
        self.assertEqual(restored.doc_version, doc.doc_version)
        self.assertEqual(len(restored.pause_markers), 1)
        self.assertEqual(len(restored.audio_gaps), 1)
        self.assertEqual(restored.completed_event_ids, ["pm_1", "gap_1"])

    def test_user_touched_boundary_detection(self):
        doc = LectureDocument("lec_bnd")
        doc.update_draft("seg_0001", 0, 8000, "我们先看这个函数")
        doc.apply_client_edit(
            "e_period",
            doc.doc_version,
            [{"start": 8, "end": 8, "old_text": "", "new_text": "。", "left_context": "函数", "right_context": ""}],
        )
        self.assertTrue(doc.get_segment("seg_0001").user_touched_boundary)

        doc.update_draft("seg_0002", 8000, 16000, "另一个句子")
        doc.apply_client_edit(
            "e_nl",
            doc.doc_version,
            [{"start": len(doc.rendered_text()), "end": len(doc.rendered_text()), "old_text": "", "new_text": "\n", "left_context": "句子", "right_context": ""}],
        )
        self.assertTrue(doc.get_segment("seg_0002").user_touched_boundary)

    def test_history_older_than_window_falls_back_to_context(self):
        doc = LectureDocument("lec_old", max_history=3)
        doc.update_draft("seg_0001", 0, 8000, "求函数的倒数和极值")
        old_ver = doc.doc_version
        for i in range(6):
            doc.update_draft("seg_0002", 8000, 16000 + i, f"补充{i}")
        status, _ = doc.apply_client_edit(
            "e_ctx",
            old_ver,
            [{"start": 4, "end": 6, "old_text": "倒数", "new_text": "导数", "left_context": "函数的", "right_context": "和极值"}],
        )
        self.assertEqual(status, "applied")
        self.assertIn("函数的导数和极值", doc.rendered_text())

    def test_multi_unit_apply_asr_update_preserves_edit(self):
        doc = LectureDocument("lec_split")
        doc.update_draft("seg_0001", 0, 16000, "求函数的倒数它有两个零点")
        doc.apply_client_edit(
            "e1",
            doc.doc_version,
            [{"start": 4, "end": 6, "old_text": "倒数", "new_text": "导数", "left_context": "函数的", "right_context": "它有"}],
        )
        patch = doc.apply_asr_update(
            ["seg_0001"],
            [
                {"text": "求函数的倒数。", "state": "provisional", "sample_start": 0, "sample_end": 8000},
                {"text": "它有两个零点。", "state": "provisional", "sample_start": 8000, "sample_end": 16000},
            ],
        )
        self.assertIsNotNone(patch)
        self.assertEqual(doc.rendered_text(), "求函数的导数。它有两个零点。")
        self.assertEqual(len(doc.segments), 2)

    def test_surgical_2_to_2_boundary_shift_preserves_prev_edit_without_duplication(self):
        doc = LectureDocument("lec_2to2_prev")
        doc.update_draft("seg_0001", 0, 8000, "求函数的倒数。")
        doc.update_draft("seg_0002", 8000, 16000, "它有两个零点")
        # User corrects "倒数" -> "导数" on prev segment.
        status, _ = doc.apply_client_edit(
            "e_prev",
            doc.doc_version,
            [{"start": 4, "end": 6, "old_text": "倒数", "new_text": "导数", "left_context": "函数的", "right_context": "。"}],
        )
        self.assertEqual(status, "applied")

        # Qwen retracts period and shifts "倒数" across the cut into seg_0002.
        patch = doc.apply_asr_update(
            ["seg_0001", "seg_0002"],
            [
                {"id": "seg_0001", "text": "求函数的", "state": "provisional", "sample_start": 0, "sample_end": 6000},
                {"id": "seg_0002", "text": "倒数它有两个零点。", "state": "provisional", "sample_start": 6000, "sample_end": 16000},
            ],
        )
        self.assertIsNotNone(patch)
        self.assertEqual(len(doc.segments), 2)
        self.assertEqual([s.id for s in doc.segments], ["seg_0001", "seg_0002"])
        self.assertEqual(doc.rendered_text(), "求函数的导数它有两个零点。")
        self.assertFalse(any(s.edit_conflict for s in doc.segments))

    def test_surgical_2_to_2_boundary_shift_preserves_edits_on_both_segments_and_metadata(self):
        doc = LectureDocument("lec_2to2_both")
        doc.update_draft("seg_0001", 0, 8000, "求函数的倒数，如果")
        doc.update_draft("seg_0002", 8000, 16000, "它有二个零点")
        status1, _ = doc.apply_client_edit(
            "e_1",
            doc.doc_version,
            [{"start": 4, "end": 6, "old_text": "倒数", "new_text": "导数", "left_context": "函数的", "right_context": "，"}],
        )
        self.assertEqual(status1, "applied")
        txt = doc.rendered_text()
        idx_two = txt.index("二个")
        status2, _ = doc.apply_client_edit(
            "e_2",
            doc.doc_version,
            [{"start": idx_two, "end": idx_two + 2, "old_text": "二个", "new_text": "两个", "left_context": "它有", "right_context": "零点"}],
        )
        self.assertEqual(status2, "applied")
        doc.get_segment("seg_0002").user_touched_boundary = True

        # Shift "，如果" from seg_0001 to seg_0002 in a 2-to-2 surgical boundary update.
        patch = doc.apply_asr_update(
            ["seg_0001", "seg_0002"],
            [
                {"id": "seg_0001", "text": "求函数的倒数", "state": "provisional", "sample_start": 0, "sample_end": 6500},
                {"id": "seg_0002", "text": "，如果它有二个零点。", "state": "provisional", "sample_start": 6500, "sample_end": 16000},
            ],
        )
        self.assertIsNotNone(patch)
        self.assertEqual(doc.rendered_text(), "求函数的导数，如果它有两个零点。")
        self.assertFalse(doc.get_segment("seg_0001").user_touched_boundary)
        self.assertTrue(doc.get_segment("seg_0002").user_touched_boundary)
        self.assertEqual(doc.get_segment("seg_0001").sample_end, 6500)
        self.assertEqual(doc.get_segment("seg_0002").sample_start, 6500)

    def test_surgical_2_to_2_preserves_full_deletion_tombstone_on_prev(self):
        doc = LectureDocument("lec_2to2_del")
        doc.update_draft("seg_0001", 0, 4000, "嗯")
        doc.update_draft("seg_0002", 4000, 12000, "你好世界")
        doc.apply_client_edit(
            "e_del_prev",
            doc.doc_version,
            [{"start": 0, "end": 1, "old_text": "嗯", "new_text": "", "left_context": "", "right_context": "你好"}],
        )
        patch = doc.apply_asr_update(
            ["seg_0001", "seg_0002"],
            [
                {"id": "seg_0001", "text": "嗯你", "state": "provisional", "sample_start": 0, "sample_end": 5000},
                {"id": "seg_0002", "text": "好世界。", "state": "provisional", "sample_start": 5000, "sample_end": 12000},
            ],
        )
        self.assertIsNotNone(patch)
        self.assertEqual(doc.rendered_text(), "你好世界。")

    def test_minimal_conflict_merge_preserves_surrounding_qwen_corrections(self):
        old_asr = "建设是大思件，简难，挡中央接受"
        user_edits_manual = [
            UserEditPatch(
                old_text="简难",
                new_text="艰难【手改】",
                left_context="建设是大思件，",
                right_context="，挡中央接受",
                start_hint=7,
                end_hint=9,
            )
        ]
        user_text_manual = "建设是大思件，艰难【手改】，挡中央接受"
        new_asr = "理论建设四大思想，艰难，党中央接受"
        merged, conflict = merge_asr_with_user_edits(old_asr, user_text_manual, new_asr, user_edits_manual)
        self.assertTrue(conflict)
        self.assertEqual(merged, "理论建设四大思想，艰难【手改】，党中央接受")

        user_edits_alt = [
            UserEditPatch(
                old_text="简难",
                new_text="艰辛",
                left_context="建设是大思件，",
                right_context="，挡中央接受",
                start_hint=7,
                end_hint=9,
            )
        ]
        user_text_alt = "建设是大思件，艰辛，挡中央接受"
        merged2, conflict2 = merge_asr_with_user_edits(old_asr, user_text_alt, new_asr, user_edits_alt)
        self.assertTrue(conflict2)
        self.assertEqual(merged2, "理论建设四大思想，艰辛，党中央接受")

    def test_minimal_conflict_merge_keeps_other_non_conflicting_user_edits(self):
        old_asr = "建设是大思件，简难，挡中央接受，今天学倒数"
        user_text = "建设是大思件，艰辛，挡中央接受，今天学导数"
        edits = [
            UserEditPatch(
                old_text="简难",
                new_text="艰辛",
                left_context="大思件，",
                right_context="，挡中央",
                start_hint=7,
                end_hint=9,
            ),
            UserEditPatch(
                old_text="倒数",
                new_text="导数",
                left_context="今天学",
                right_context="",
                start_hint=18,
                end_hint=20,
            ),
        ]
        new_asr = "理论建设四大思想，艰难，党中央接受，今天学倒数。"
        merged, conflict = merge_asr_with_user_edits(old_asr, user_text, new_asr, edits)
        self.assertTrue(conflict)
        self.assertEqual(merged, "理论建设四大思想，艰辛，党中央接受，今天学导数。")

    def test_late_edit_scoped_to_segment_avoids_later_duplicate_and_rewrites_hunk(self):
        # Case 1: "温度是5度" -> "温度是6度，打开第5章"
        doc = LectureDocument("lec_temp_dup")
        doc.update_draft("seg_0001", 0, 16000, "温度是5度")
        base_ver = doc.doc_version
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "温度是6度，打开第5章", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        status, patch = doc.apply_client_edit(
            "e_temp_1",
            base_ver,
            [{"start": 3, "end": 4, "old_text": "5", "new_text": "7", "left_context": "温度是", "right_context": "度"}],
        )
        self.assertEqual(status, "conflict_kept_user")
        self.assertIsNotNone(patch)
        self.assertEqual(doc.rendered_text(), "温度是7度，打开第5章")
        self.assertTrue(doc.get_segment("seg_0001").edit_conflict)

        # Case 2: "温度是5度" -> "温度是6度"
        doc2 = LectureDocument("lec_temp_only")
        doc2.update_draft("seg_0001", 0, 16000, "温度是5度")
        base_ver2 = doc2.doc_version
        doc2.apply_asr_update(
            ["seg_0001"],
            [{"text": "温度是6度", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        status2, _ = doc2.apply_client_edit(
            "e_temp_2",
            base_ver2,
            [{"start": 3, "end": 4, "old_text": "5", "new_text": "7", "left_context": "温度是", "right_context": "度"}],
        )
        self.assertEqual(status2, "conflict_kept_user")
        self.assertEqual(doc2.rendered_text(), "温度是7度")
        self.assertTrue(doc2.get_segment("seg_0001").edit_conflict)

        # Case 3: "求倒数" -> "求道数" + later unrelated segment "分数的倒数"
        doc3 = LectureDocument("lec_daoshu")
        doc3.update_draft("seg_0001", 0, 16000, "求倒数")
        base_ver3 = doc3.doc_version
        doc3.apply_asr_update(
            ["seg_0001"],
            [{"text": "求道数", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        doc3.update_draft("seg_0002", 16000, 32000, "分数的倒数")
        status3, _ = doc3.apply_client_edit(
            "e_ds",
            base_ver3,
            [{"start": 1, "end": 3, "old_text": "倒数", "new_text": "导数", "left_context": "求", "right_context": ""}],
        )
        self.assertEqual(status3, "conflict_kept_user")
        self.assertEqual(doc3.get_segment("seg_0001").text, "求导数")
        self.assertTrue(doc3.get_segment("seg_0001").edit_conflict)
        self.assertEqual(doc3.get_segment("seg_0002").text, "分数的倒数")
        self.assertFalse(doc3.get_segment("seg_0002").edit_conflict)

    def test_late_edit_unanchored_rewrite_returns_terminal_conflict(self):
        doc = LectureDocument("lec_unanchored")
        doc.update_draft("seg_0001", 0, 16000, "求倒数")
        base_ver = doc.doc_version
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "完全不同的另一句话", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        doc.update_draft("seg_0002", 16000, 32000, "分数的倒数")
        status, _ = doc.apply_client_edit(
            "e_unanc",
            base_ver,
            [{"start": 1, "end": 3, "old_text": "倒数", "new_text": "导数", "left_context": "求", "right_context": ""}],
        )
        self.assertEqual(status, "conflict")
        self.assertEqual(doc.get_segment("seg_0001").text, "完全不同的另一句话")
        self.assertTrue(doc.get_segment("seg_0001").edit_conflict)
        self.assertEqual(doc.get_segment("seg_0002").text, "分数的倒数")
        self.assertFalse(doc.get_segment("seg_0002").edit_conflict)
        self.assertEqual(doc.pending_edits, [])
        dup_status, _ = doc.apply_client_edit(
            "e_unanc",
            base_ver,
            [{"start": 1, "end": 3, "old_text": "倒数", "new_text": "导数", "left_context": "求", "right_context": ""}],
        )
        self.assertEqual(dup_status, "duplicate")

    def test_1_to_2_split_auto_allocates_tail_id_and_finalizes_prefix(self):
        doc = LectureDocument("lec_1to2")
        doc.update_draft("seg_0001", 0, 32000, "这道题有两个已知条件。第一个条件是")
        seg = doc.get_segment("seg_0001")
        pre_ver = doc.doc_version
        patch = doc.apply_asr_update(
            [seg.id],
            [
                {
                    "id": seg.id,
                    "text": "这道题有两个已知条件。",
                    "state": "finalized",
                    "sample_start": 0,
                    "sample_end": 20000,
                },
                {
                    "id": None,
                    "text": "第一个条件是",
                    "state": "provisional",
                    "sample_start": 20000,
                    "sample_end": 32000,
                },
            ],
            expected_asr_versions={seg.id: seg.asr_version},
        )
        self.assertIsNotNone(patch)
        self.assertEqual(doc.doc_version, pre_ver + 1)
        self.assertEqual(len(doc.segments), 2)
        self.assertEqual(doc.segments[0].id, "seg_0001")
        self.assertEqual(doc.segments[0].state, "finalized")
        self.assertEqual((doc.segments[0].sample_start, doc.segments[0].sample_end), (0, 20000))
        self.assertNotEqual(doc.segments[1].id, "seg_0001")
        self.assertEqual(doc.segments[1].state, "provisional")
        self.assertEqual((doc.segments[1].sample_start, doc.segments[1].sample_end), (20000, 32000))
        self.assertEqual(doc.rendered_text(), "这道题有两个已知条件。第一个条件是")

    def test_rollback_preserves_version_history_on_persist_failure(self):
        doc = LectureDocument("lec_rb")
        doc.update_draft("seg_0001", 0, 16000, "温度是5度")
        v1 = doc.doc_version
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "温度是6度", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        snap = doc.snapshot_for_rollback()
        status, _ = doc.apply_client_edit(
            "e_rb",
            v1,
            [{"start": 3, "end": 4, "old_text": "5", "new_text": "7", "left_context": "温度是", "right_context": "度"}],
        )
        self.assertEqual(status, "conflict_kept_user")
        doc.restore_from_rollback(snap)
        self.assertEqual(doc.rendered_text(), "温度是6度")
        self.assertNotIn("e_rb", doc.applied_edit_ids)
        self.assertIn(v1, doc._version_history)

    def test_single_seg_single_char_late_edit_does_not_corrupt_later_clause(self):
        # Client-provided context
        doc = LectureDocument("lec_c5c_client")
        doc.update_draft("seg_0001", 0, 16000, "求倒数")
        base_ver = doc.doc_version
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "求道数。然后我们看分数的倒数。", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        status, patch = doc.apply_client_edit(
            "e_c5c_1",
            base_ver,
            [{"start": 1, "end": 2, "old_text": "倒", "new_text": "【导】", "left_context": "求", "right_context": "数"}],
        )
        self.assertEqual(status, "conflict_kept_user")
        self.assertIsNotNone(patch)
        self.assertEqual(doc.rendered_text(), "求【导】数。然后我们看分数的倒数。")
        self.assertTrue(doc.get_segment("seg_0001").edit_conflict)

        # Server-derived context (client omits left/right context)
        doc2 = LectureDocument("lec_c5c_server")
        doc2.update_draft("seg_0001", 0, 16000, "求倒数")
        base_ver2 = doc2.doc_version
        doc2.apply_asr_update(
            ["seg_0001"],
            [{"text": "求道数。然后我们看分数的倒数。", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        status2, _ = doc2.apply_client_edit(
            "e_c5c_2",
            base_ver2,
            [{"start": 1, "end": 2, "old_text": "倒", "new_text": "【导】", "left_context": "", "right_context": ""}],
        )
        self.assertEqual(status2, "conflict_kept_user")
        self.assertEqual(doc2.rendered_text(), "求【导】数。然后我们看分数的倒数。")
        self.assertTrue(doc2.get_segment("seg_0001").edit_conflict)

    def test_single_seg_single_char_late_edit_full_rewrite_returns_conflict(self):
        doc = LectureDocument("lec_c5c_rewrite")
        doc.update_draft("seg_0001", 0, 16000, "求倒数")
        base_ver = doc.doc_version
        doc.apply_asr_update(
            ["seg_0001"],
            [{"text": "完全换了说法。然后我们看分数的倒数。", "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        status, _ = doc.apply_client_edit(
            "e_c5c_rw",
            base_ver,
            [{"start": 1, "end": 2, "old_text": "倒", "new_text": "【导】", "left_context": "求", "right_context": "数"}],
        )
        self.assertEqual(status, "conflict")
        self.assertEqual(doc.rendered_text(), "完全换了说法。然后我们看分数的倒数。")
        self.assertTrue(doc.get_segment("seg_0001").edit_conflict)
        self.assertEqual(doc.pending_edits, [])

    def test_metadata_update_echoing_merged_text_does_not_duplicate_user_edit(self):
        # Single-segment defense-in-depth
        doc = LectureDocument("lec_meta_1")
        doc.update_draft("seg_0001", 0, 16000, "建设是大思件但是")
        doc.apply_client_edit(
            "e_m1",
            doc.doc_version,
            [{"start": 3, "end": 5, "old_text": "大思", "new_text": "大思【手改】", "left_context": "建设是", "right_context": "件但是"}],
        )
        self.assertEqual(doc.get_segment("seg_0001").text, "建设是大思【手改】件但是")
        doc.apply_asr_update(
            ["seg_0001"],
            [{"id": "seg_0001", "text": doc.get_segment("seg_0001").text, "state": "provisional", "sample_start": 0, "sample_end": 16000}],
        )
        seg = doc.get_segment("seg_0001")
        self.assertEqual(seg.text.count("【手改】"), 1)
        self.assertNotIn("【手改】", seg.last_asr_text)

        # Multi-segment same_count defense-in-depth
        doc2 = LectureDocument("lec_meta_2")
        doc2.update_draft("seg_0001", 0, 16000, "建设是大思件但是")
        doc2.update_draft("seg_0002", 16000, 32000, "后来被接受")
        doc2.apply_client_edit(
            "e_m2",
            doc2.doc_version,
            [{"start": 3, "end": 5, "old_text": "大思", "new_text": "大思【手改】", "left_context": "建设是", "right_context": "件但是"}],
        )
        s1_text = doc2.get_segment("seg_0001").text
        s2_text = doc2.get_segment("seg_0002").text
        doc2.apply_asr_update(
            ["seg_0001", "seg_0002"],
            [
                {"id": "seg_0001", "text": s1_text, "state": "provisional", "sample_start": 0, "sample_end": 16000},
                {"id": "seg_0002", "text": s2_text, "state": "provisional", "sample_start": 16000, "sample_end": 32000},
            ],
        )
        seg1 = doc2.get_segment("seg_0001")
        self.assertEqual(seg1.text.count("【手改】"), 1)
        self.assertNotIn("【手改】", seg1.last_asr_text)


if __name__ == "__main__":
    unittest.main()
