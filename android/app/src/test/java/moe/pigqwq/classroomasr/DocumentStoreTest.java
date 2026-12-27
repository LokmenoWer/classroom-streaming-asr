package moe.pigqwq.classroomasr;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.junit.Test;

import java.util.List;

import static org.junit.Assert.*;

public class DocumentStoreTest {

    private static JSONObject segJson(String id, String text, String state, String kind) throws JSONException {
        return new JSONObject()
                .put("id", id)
                .put("text", text)
                .put("state", state)
                .put("kind", kind)
                .put("sample_start", 0)
                .put("sample_end", 16000)
                .put("asr_version", 1)
                .put("uncertain", false);
    }

    private static ProtocolCodec.ServerMessage snapshot(int version, String text) throws JSONException {
        return ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "doc_snapshot").put("doc_version", version)
                .put("segments", new JSONArray().put(segJson("s1", text, "draft", "speech"))).toString());
    }

    @Test
    public void progressReusesImmutableSegmentsUntilPatchSnapshotOrReset() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(snapshot(1, "求倒数"));
        List<DocumentStore.DocSegment> original = store.getSegments();
        assertThrows(UnsupportedOperationException.class, original::clear);
        String originalText = store.getBaseText();
        store.updateAudioProgress(300, 100);
        store.enqueueLocalEdit("e", "求导数");
        assertSame(original, store.getSegments());
        assertEquals(DocumentStore.PatchResult.APPLIED, store.applyPatch(
                ProtocolCodec.decodeServerMessage(new JSONObject()
                        .put("type", "doc_patch").put("base_version", 1).put("doc_version", 2)
                        .put("replace_from_index", 0).put("replace_delete_count", 1)
                        .put("segments", new JSONArray().put(segJson("s1", "求倒数", "finalized", "speech")))
                        .toString())));
        assertSame(originalText, store.getBaseText());
        assertEquals("求导数", store.getDisplayedText());
        assertEquals("draft", original.get(0).state);
        assertEquals("finalized", store.getSegments().get(0).state);
        store.applySnapshot(snapshot(3, "求导数。"));
        assertEquals("求导数。", store.getSegments().get(0).text);
        store.reset();
        assertTrue(store.getSegments().isEmpty());
        assertEquals("求倒数", original.get(0).text);
    }

    @Test
    public void staleOrMissingSnapshotDoesNotEraseNewerText() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(snapshot(4, "最新"));
        store.applySnapshot(snapshot(3, "旧"));
        store.applyReady(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "ready").put("snapshot", snapshot(2, "旧").raw).toString()));
        store.applyReady(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "ready").put("snapshot", new JSONObject().put("doc_version", 4)).toString()));
        store.applySnapshot(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "paused").put("doc_version", 4).put("acked_audio_samples", 16000).toString()));
        assertEquals("最新", store.getDisplayedText());
        assertEquals(4, store.getDocVersion());
        assertEquals(16000, store.getAckedAudioSamples());
    }

    @Test
    public void transcriptOnlySaveStillDisplaysSavedText() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "done").put("doc_version", 4).put("transcript", "完整文稿").toString()));
        assertEquals("完整文稿", store.getDisplayedText());
    }

    @Test
    public void lateCorrectionDoesNotChangeUnrelatedDigitOrLoseServerExpansion() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(snapshot(2, "温度是6度，打开第5章"));
        store.enqueueLocalEdit("e", 1, "温度是5度", "温度是7度");
        assertEquals("温度是7度，打开第5章", store.getDisplayedText());
        store.applySnapshot(snapshot(3, "温度为六摄氏度，打开第5章"));
        assertEquals("温度为六摄氏度，打开第5章", store.getDisplayedText());
        assertEquals(1, store.getPendingEditCount());
    }

    @Test
    public void insertionFollowsOriginalContextWhenServerPrependsText() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(snapshot(2, "😀前言。求导数。"));
        store.enqueueLocalEdit("insert", 1, "求导数", "求一阶导数");
        assertEquals("😀前言。求一阶导数。", store.getDisplayedText());
        store.applySnapshot(snapshot(3, "😀前言。求一阶导数。"));
        assertEquals("😀前言。求一阶导数。", store.getDisplayedText());
        store.applySnapshot(snapshot(4, "😀前言。求一阶道数。"));
        assertEquals("😀前言。求一阶道数。", store.getDisplayedText());
        store.applySnapshot(snapshot(5, "😀前言。计算一阶导数。"));
        assertEquals("😀前言。计算一阶导数。", store.getDisplayedText());
    }

    @Test
    public void conflictAfterPatchIsCountedOnceAndDuplicateEditIsIgnored() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(snapshot(1, "求倒数"));
        store.enqueueLocalEdit("e", "求导数");
        assertNull(store.enqueueLocalEdit("e", "不应显示"));
        assertEquals("求导数", store.getDisplayedText());
        store.applyPatch(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "doc_patch").put("base_version", 1).put("doc_version", 2)
                .put("acked_edit_ids", new JSONArray().put("e"))
                .put("replace_from_index", 0).put("replace_delete_count", 1)
                .put("segments", new JSONArray().put(segJson("s1", "求导数", "draft", "speech"))).toString()));
        assertFalse(store.hasPendingEdits());
        ProtocolCodec.ServerMessage ack = ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("edit_id", "e").put("status", "conflict_kept_user").toString());
        store.applyEditAck(ack);
        store.applyEditAck(ack);
        assertEquals(1, store.getEditConflictCount());
        assertNull(store.enqueueLocalEdit("e", "不应显示"));
        assertEquals("求导数", store.getDisplayedText());
    }

    @Test
    public void localEditOverlayNeverRevertsUntilAtomicAck() throws JSONException {
        DocumentStore store = new DocumentStore();
        JSONObject ready = new JSONObject()
                .put("type", "ready")
                .put("protocol_version", 2)
                .put("lecture_id", "lec1")
                .put("acked_audio_samples", 16000)
                .put("recognized_samples", 16000)
                .put("snapshot", new JSONObject()
                        .put("doc_version", 1)
                        .put("segments", new JSONArray()
                                .put(segJson("s1", "求这个函数的倒数", "draft", "speech"))));
        store.applyReady(ProtocolCodec.decodeServerMessage(ready.toString()));
        assertEquals("求这个函数的倒数", store.getDisplayedText());

        // User edits 倒数 -> 导数 locally.
        DocumentStore.PendingEdit edit = store.enqueueLocalEdit("e1", "求这个函数的导数");
        assertNotNull(edit);
        assertEquals(1, store.getPendingEditCount());
        assertEquals("求这个函数的导数", store.getDisplayedText());

        // Server sends doc_patch updating ASR tail WITHOUT acking e1 yet.
        JSONObject patch1 = new JSONObject()
                .put("type", "doc_patch")
                .put("protocol_version", 2)
                .put("lecture_id", "lec1")
                .put("base_version", 1)
                .put("doc_version", 2)
                .put("acked_audio_samples", 32000)
                .put("recognized_samples", 24000)
                .put("acked_edit_ids", new JSONArray())
                .put("replace_from_index", 0)
                .put("replace_delete_count", 1)
                .put("segments", new JSONArray()
                        .put(segJson("s1", "求这个函数的倒数在零点处", "provisional", "speech")));
        assertEquals(DocumentStore.PatchResult.APPLIED,
                store.applyPatch(ProtocolCodec.decodeServerMessage(patch1.toString())));
        // Overlay MUST preserve user's "导数" even though server hasn't acked e1 yet!
        assertEquals("求这个函数的导数在零点处", store.getDisplayedText());
        assertEquals(1, store.getPendingEditCount());

        // Server now sends merged doc_patch WITH acked_edit_ids: ["e1"].
        JSONObject patch2 = new JSONObject()
                .put("type", "doc_patch")
                .put("protocol_version", 2)
                .put("lecture_id", "lec1")
                .put("base_version", 2)
                .put("doc_version", 3)
                .put("acked_audio_samples", 48000)
                .put("recognized_samples", 48000)
                .put("acked_edit_ids", new JSONArray().put("e1"))
                .put("replace_from_index", 0)
                .put("replace_delete_count", 1)
                .put("segments", new JSONArray()
                        .put(segJson("s1", "求这个函数的导数在零点处。", "provisional", "speech")));
        assertEquals(DocumentStore.PatchResult.APPLIED,
                store.applyPatch(ProtocolCodec.decodeServerMessage(patch2.toString())));
        assertEquals(0, store.getPendingEditCount());
        assertTrue(store.isEditApplied("e1"));
        assertEquals("求这个函数的导数在零点处。", store.getDisplayedText());
        assertEquals(3, store.getDocVersion());
    }

    @Test
    public void versionGapTriggersNeedsResync() throws JSONException {
        DocumentStore store = new DocumentStore();
        JSONObject snap = new JSONObject()
                .put("type", "doc_snapshot")
                .put("protocol_version", 2)
                .put("lecture_id", "lec1")
                .put("doc_version", 2)
                .put("acked_audio_samples", 0)
                .put("recognized_samples", 0)
                .put("segments", new JSONArray().put(segJson("s1", "你好", "finalized", "speech")));
        store.applySnapshot(ProtocolCodec.decodeServerMessage(snap.toString()));

        JSONObject gapPatch = new JSONObject()
                .put("type", "doc_patch")
                .put("protocol_version", 2)
                .put("lecture_id", "lec1")
                .put("base_version", 4)
                .put("doc_version", 5)
                .put("replace_from_index", 0)
                .put("replace_delete_count", 1)
                .put("segments", new JSONArray().put(segJson("s1", "跳过", "draft", "speech")));
        assertEquals(DocumentStore.PatchResult.NEEDS_RESYNC,
                store.applyPatch(ProtocolCodec.decodeServerMessage(gapPatch.toString())));
        assertTrue(store.needsResync());
        assertEquals("你好", store.getDisplayedText());
        assertEquals(2, store.getDocVersion());
    }

    @Test
    public void editAckStatusesHandledCorrectly() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.enqueueLocalEdit("e_def", "甲");
        store.enqueueLocalEdit("e_app", "甲乙");
        store.enqueueLocalEdit("e_dup", "甲乙丙");
        store.enqueueLocalEdit("e_con", "甲乙丙丁");
        assertEquals(4, store.getPendingEditCount());

        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e_def").put("status", "deferred").put("doc_version", 1).toString()));
        assertEquals(4, store.getPendingEditCount()); // kept pending!

        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e_app").put("status", "applied").put("doc_version", 2).toString()));
        assertEquals(3, store.getPendingEditCount());

        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e_dup").put("status", "duplicate").put("doc_version", 2).toString()));
        assertEquals(2, store.getPendingEditCount());

        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e_con").put("status", "conflict_kept_user").put("doc_version", 3).toString()));
        assertEquals(1, store.getPendingEditCount());
        assertEquals("e_def", store.getPendingEdits().get(0).editId);
    }

    @Test
    public void stalePatchIgnoredButStillProcessesAckedEdits() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.applySnapshot(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "doc_snapshot").put("protocol_version", 2).put("lecture_id", "l")
                .put("doc_version", 5).put("acked_audio_samples", 100).put("recognized_samples", 100)
                .put("segments", new JSONArray().put(segJson("s1", "新文本", "finalized", "speech"))).toString()));
        store.enqueueLocalEdit("e5", "新文本!");

        JSONObject stale = new JSONObject()
                .put("type", "doc_patch").put("protocol_version", 2).put("lecture_id", "l")
                .put("base_version", 4).put("doc_version", 5)
                .put("acked_audio_samples", 80).put("recognized_samples", 80)
                .put("acked_edit_ids", new JSONArray().put("e5"))
                .put("replace_from_index", 0).put("replace_delete_count", 1)
                .put("segments", new JSONArray().put(segJson("s1", "旧文本", "draft", "speech")));
        assertEquals(DocumentStore.PatchResult.STALE_IGNORED,
                store.applyPatch(ProtocolCodec.decodeServerMessage(stale.toString())));
        assertEquals("新文本", store.getDisplayedText());
        assertEquals(100L, store.getAckedAudioSamples()); // monotonic!
        assertEquals(0, store.getPendingEditCount());
    }

    @Test
    public void explicitBaseVersionEditOverlaysOntoExpandedServerText() throws JSONException {
        DocumentStore store = new DocumentStore();
        // Server starts at v1: "求倒数"
        store.applyReady(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "ready").put("protocol_version", 2).put("lecture_id", "lec_ime")
                .put("acked_audio_samples", 16000).put("recognized_samples", 16000)
                .put("snapshot", new JSONObject()
                        .put("doc_version", 1)
                        .put("segments", new JSONArray()
                                .put(segJson("s1", "求倒数", "draft", "speech"))))
                .toString()));

        // While user is composing in IME (frozen baseVersion=1, baseText="求倒数"),
        // server expands confirmed text to v2: "求倒数。再看下一题。"
        assertEquals(DocumentStore.PatchResult.APPLIED,
                store.applyPatch(ProtocolCodec.decodeServerMessage(new JSONObject()
                        .put("type", "doc_patch").put("protocol_version", 2).put("lecture_id", "lec_ime")
                        .put("base_version", 1).put("doc_version", 2)
                        .put("acked_audio_samples", 32000).put("recognized_samples", 32000)
                        .put("replace_from_index", 0).put("replace_delete_count", 1)
                        .put("segments", new JSONArray()
                                .put(segJson("s1", "求倒数。再看下一题。", "provisional", "speech")))
                        .toString())));

        // User commits "求导数" against frozen pre-composition base (v1, "求倒数").
        DocumentStore.PendingEdit edit = store.enqueueLocalEdit("e_ime", 1, "求倒数", "求导数");
        assertNotNull(edit);
        assertEquals(1, edit.baseVersion);
        assertEquals(1, edit.ops.size());
        DiffEngine.EditOp op = edit.ops.get(0);
        assertEquals(1, op.start);
        assertEquals(2, op.end);
        assertEquals("倒", op.oldText);
        assertEquals("导", op.newText);
        // Overlay MUST preserve server's expansion "。再看下一题。"!
        assertEquals("求导数。再看下一题。", store.getDisplayedText());
        assertEquals("求倒数。再看下一题。", store.getBaseText());
    }

    @Test
    public void round3EditAckStatusesTrackDeferredPersistFailedAndConflicts() throws JSONException {
        DocumentStore store = new DocumentStore();
        store.enqueueLocalEdit("e1", 1, "甲乙", "甲丙");
        store.enqueueLocalEdit("e2", 1, "乙", "丁");
        assertFalse(store.areAllPendingEditsDeferred());
        assertFalse(store.hasEditConflict());
        assertEquals(0, store.getEditConflictCount());

        // e1 deferred -> still pending, but not all deferred yet.
        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e1").put("status", "deferred").toString()));
        assertEquals(2, store.getPendingEditCount());
        assertTrue(store.getDeferredEditIds().contains("e1"));
        assertFalse(store.areAllPendingEditsDeferred());

        // e2 deferred -> all pending edits are now deferred.
        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e2").put("status", "deferred").toString()));
        assertTrue(store.areAllPendingEditsDeferred());

        // e2 persist_failed -> kept pending and removed from deferredEditIds so it retries!
        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e2").put("status", "persist_failed").toString()));
        assertEquals(2, store.getPendingEditCount());
        assertFalse(store.getDeferredEditIds().contains("e2"));
        assertFalse(store.areAllPendingEditsDeferred());

        // e1 conflict -> terminal, removed from pending & deferred, marks conflict!
        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e1").put("status", "conflict").toString()));
        assertEquals(1, store.getPendingEditCount());
        assertFalse(store.getDeferredEditIds().contains("e1"));
        assertTrue(store.hasEditConflict());
        assertEquals(1, store.getEditConflictCount());

        // Duplicate conflict ack for e1 must NOT double-count.
        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e1").put("status", "conflict").toString()));
        assertEquals(1, store.getEditConflictCount());

        // e2 conflict_kept_user -> terminal, removed from pending, increments conflict count.
        store.applyEditAck(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "l")
                .put("edit_id", "e2").put("status", "conflict_kept_user").toString()));
        assertEquals(0, store.getPendingEditCount());
        assertTrue(store.hasEditConflict());
        assertEquals(2, store.getEditConflictCount());
    }
}
