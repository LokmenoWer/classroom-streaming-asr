package moe.pigqwq.classroomasr;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.*;

public class SyncSessionControllerTest {
    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    private static final class FakeTransport implements SyncSessionController.Transport {
        final List<String> connectedUrls = new ArrayList<>();
        String lastToken;
        final List<String> sentTypes = new ArrayList<>();
        final List<String> sentTexts = new ArrayList<>();
        final List<byte[]> sentBinaries = new ArrayList<>();
        final List<String> sendOrder = new ArrayList<>();
        boolean failSends;

        @Override
        public void connect(String serverUrl, String token) {
            connectedUrls.add(serverUrl);
            lastToken = token;
        }

        @Override
        public boolean sendText(String json) {
            if (failSends) return false;
            sentTexts.add(json);
            try {
                String t = new JSONObject(json).getString("type");
                sentTypes.add(t);
                sendOrder.add("json:" + t);
            } catch (JSONException e) {
                throw new AssertionError(e);
            }
            return true;
        }

        @Override
        public boolean sendBinary(byte[] data) {
            if (failSends) return false;
            sentBinaries.add(data);
            ProtocolCodec.AudioFrame f = ProtocolCodec.decodeAudioFrame(data);
            sendOrder.add("audio:" + f.startSample + ".." + (f.startSample + f.pcm.length / 2));
            return true;
        }

        @Override
        public void close(int code, String reason) {
        }

        void clearSent() {
            sentTypes.clear();
            sentTexts.clear();
            sentBinaries.clear();
            sendOrder.clear();
        }
    }

    private static final class FakeScheduler implements SyncSessionController.Scheduler {
        final List<Long> delays = new ArrayList<>();
        Runnable lastTask;

        @Override
        public void scheduleReconnect(long delayMillis, Runnable task) {
            delays.add(delayMillis);
            lastTask = task;
        }

        @Override
        public void cancelReconnect() {
            lastTask = null;
        }

        void runScheduled() {
            Runnable t = lastTask;
            lastTask = null;
            if (t != null) t.run();
        }
    }

    private static String readyJson(String lectureId, long acked, long recognized,
                                    int docVer, String text) throws JSONException {
        JSONArray segs = new JSONArray();
        if (text != null && !text.isEmpty()) {
            segs.put(new JSONObject()
                    .put("id", "s1").put("text", text).put("state", "draft")
                    .put("kind", "speech").put("sample_start", 0).put("sample_end", acked)
                    .put("asr_version", 1).put("uncertain", false));
        }
        return new JSONObject()
                .put("type", "ready").put("protocol_version", 2).put("lecture_id", lectureId)
                .put("recording", true).put("acked_audio_samples", acked)
                .put("recognized_samples", recognized).put("doc_version", docVer)
                .put("applied_edit_ids", new JSONArray()).put("completed_event_ids", new JSONArray())
                .put("state", "recording")
                .put("snapshot", new JSONObject().put("doc_version", docVer).put("segments", segs).put("transcript", text))
                .toString();
    }

    private static byte[] pcmSamples(int n) {
        return new byte[n * 2];
    }

    @Test
    public void offlineResumeOpensOnlyOneConnectionWithUpdatedToken() throws Exception {
        try (AudioBacklog backlog = new AudioBacklog(tmp.newFolder("resume"))) {
            FakeTransport transport = new FakeTransport();
            FakeScheduler scheduler = new FakeScheduler();
            SyncSessionController ctrl = new SyncSessionController(backlog, new DocumentStore(),
                    transport, () -> 0L, scheduler);
            String url = "ws://host:14514/ws";
            ctrl.startNewLecture(url, "old", "lec");
            int gen = ctrl.getCurrentConnectionGen();
            ctrl.onTransportOpen(gen);
            ctrl.onTransportMessage(gen, readyJson("lec", 0, 0, 0, ""));
            ctrl.onTransportFailure(gen, "offline");
            ctrl.pause("manual");
            assertFalse(ctrl.resume("ws://different:14514/ws", "new"));
            assertTrue(ctrl.resume(url, "new"));
            scheduler.runScheduled();
            assertEquals(2, transport.connectedUrls.size());
            assertEquals("new", transport.lastToken);
            assertTrue(ctrl.getSnapshot().recordingActive);
        }
    }

    @Test
    public void failedEditDuringSaveRetriesOnceThenKeepsEditableDraft() throws Exception {
        try (AudioBacklog backlog = new AudioBacklog(tmp.newFolder("persist"))) {
            FakeTransport transport = new FakeTransport();
            SyncSessionController ctrl = new SyncSessionController(backlog, new DocumentStore(),
                    transport, () -> 0L, new FakeScheduler());
            ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec");
            int gen = ctrl.getCurrentConnectionGen();
            ctrl.onTransportOpen(gen);
            ctrl.onTransportMessage(gen, readyJson("lec", 0, 0, 1, "求倒数"));
            DocumentStore.PendingEdit edit = ctrl.submitLocalEdit("求导数");
            ctrl.requestSave();
            transport.clearSent();
            String failure = new JSONObject().put("type", "edit_ack")
                    .put("edit_id", edit.editId).put("status", "persist_failed").toString();
            ctrl.onTransportMessage(gen, failure);
            assertEquals(1, transport.sentTexts.size());
            assertEquals(edit.editId, new JSONObject(transport.sentTexts.get(0)).getString("edit_id"));
            ctrl.onTransportMessage(gen, failure);
            assertEquals(1, transport.sentTexts.size());
            assertTrue(ctrl.getSnapshot().saveIncompletePaused);
            assertEquals(SyncSessionController.SessionState.PAUSED, ctrl.getSnapshot().sessionState);
            assertEquals(1, ctrl.getSnapshot().pendingEditCount);
            assertEquals("求导数", ctrl.getSnapshot().displayedText);
            ctrl.requestSave();
            ctrl.onTransportMessage(gen, new JSONObject().put("type", "doc_patch")
                    .put("base_version", 1).put("doc_version", 2).put("replace_delete_count", 1)
                    .put("segments", new JSONArray().put(new JSONObject().put("id", "s1").put("text", "求导数")))
                    .put("acked_edit_ids", new JSONArray().put(edit.editId)).toString());
            assertTrue(transport.sentTypes.contains("save"));
            assertEquals(0, ctrl.getSnapshot().pendingEditCount);
        }
    }

    @Test
    public void partialAcknowledgementOnlyOpensItsOwnAudioWindow() throws Exception {
        try (AudioBacklog backlog = new AudioBacklog(tmp.newFolder("window"))) {
            FakeTransport transport = new FakeTransport();
            SyncSessionController ctrl = new SyncSessionController(backlog, new DocumentStore(),
                    transport, () -> 0L, new FakeScheduler());
            ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec");
            int gen = ctrl.getCurrentConnectionGen();
            ctrl.onTransportOpen(gen);
            ctrl.onTransportMessage(gen, readyJson("lec", 0, 0, 0, ""));
            byte[] pcm = pcmSamples(17 * AudioBacklog.SAMPLE_RATE);
            ctrl.onAudioCaptured(pcm, 0, pcm.length);
            assertEquals(16, transport.sentBinaries.size());
            ctrl.onTransportMessage(gen, new JSONObject().put("type", "audio_ack")
                    .put("acked_audio_samples", 120).toString());
            assertEquals(17, transport.sentBinaries.size());
            ProtocolCodec.AudioFrame last = ProtocolCodec.decodeAudioFrame(transport.sentBinaries.get(16));
            assertEquals(16L * AudioBacklog.SAMPLE_RATE, last.startSample);
            assertEquals(240, last.pcm.length);
        }
    }

    @Test
    public void disconnectKeepsRecordingAndUsesExponentialBackoff() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b1"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 1000L, scheduler);

        assertTrue(ctrl.startNewLecture("ws://192.168.1.10:14514/ws", "tok", "lec_a"));
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_a", 0, 0, 0, ""));

        // Disconnect 5 times in a row -> backoff 1s, 2s, 4s, 8s, 15s (capped)
        long[] expected = {1000L, 2000L, 4000L, 8000L, 15000L, 15000L};
        for (long exp : expected) {
            int g = ctrl.getCurrentConnectionGen();
            ctrl.onTransportFailure(g, "network lost");
            assertTrue("Recording must stay active across disconnects!", ctrl.getSnapshot().recordingActive);
            assertEquals(SyncSessionController.SessionState.RECORDING, ctrl.getSnapshot().sessionState);
            assertEquals(exp, (long) scheduler.delays.get(scheduler.delays.size() - 1));
            // Capture audio while offline.
            ctrl.onAudioCaptured(pcmSamples(1600), 0, 3200);
            scheduler.runScheduled();
        }
        assertEquals(6 * 1600L, backlog.getTotalCapturedSamples());
        assertEquals(6L, Math.round(ctrl.getSnapshot().queuedSeconds * 10)); // 0.6s queued
    }

    @Test
    public void reconnectReplaysEditsFirstThenEventsAndAudioInStrictSampleOrder() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b2"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_replay");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_replay", 0, 0, 1, "求倒数"));

        // Capture 1s of audio online and ack it.
        ctrl.onAudioCaptured(pcmSamples(16000), 0, 32000);
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "audio_ack").put("protocol_version", 2).put("lecture_id", "lec_replay")
                .put("acked_audio_samples", 16000).put("recognized_samples", 8000).toString());

        // Distinct queued vs recognition lag check.
        assertEquals(0.0, ctrl.getSnapshot().queuedSeconds, 0.001);
        assertEquals(0.5, ctrl.getSnapshot().recognitionLagSeconds, 0.001);

        // Drop connection.
        ctrl.onTransportFailure(g1, "wifi dropped");

        // Offline actions: capture 0.5s audio (16000..24000), pause at 24000, edit text, resume at 24000, capture 0.5s (24000..32000).
        ctrl.onAudioCaptured(pcmSamples(8000), 0, 16000);
        ctrl.pause("manual");
        ctrl.submitLocalEdit("求导数");
        ctrl.resume();
        ctrl.onAudioCaptured(pcmSamples(8000), 0, 16000);

        // Reconnect.
        transport.clearSent();
        scheduler.runScheduled();
        int g2 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g2);
        ctrl.onTransportMessage(g2, readyJson("lec_replay", 16000, 16000, 1, "求倒数"));

        // Verify strict ordering: start -> edit -> audio:16000..24000 -> pause -> resume -> audio:24000..32000
        assertEquals("json:start", transport.sendOrder.get(0));
        assertEquals("json:edit", transport.sendOrder.get(1));
        assertEquals("audio:16000..24000", transport.sendOrder.get(2));
        assertEquals("json:pause", transport.sendOrder.get(3));
        assertEquals("json:resume", transport.sendOrder.get(4));
        assertEquals("audio:24000..32000", transport.sendOrder.get(5));
        assertEquals("求导数", ctrl.getSnapshot().displayedText);
    }

    @Test
    public void syncOnlyModeAndServerSwitchGuard() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b3"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://serverA:14514/ws", "tok", "lec_guard");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_guard", 0, 0, 1, "初始"));
        ctrl.onTransportFailure(g1, "offline");
        ctrl.pause("manual");
        ctrl.submitLocalEdit("已修改");

        // Attempt to start or sync against serverB MUST be blocked!
        assertTrue(ctrl.isBoundToDifferentServer("ws://serverB:14514/ws"));
        assertFalse(ctrl.startNewLecture("ws://serverB:14514/ws", "tok2"));
        assertFalse(ctrl.syncOnly("ws://serverB:14514/ws", "tok2"));
        assertEquals(SyncSessionController.SyncState.SERVER_MISMATCH, ctrl.getSnapshot().syncState);

        // syncOnly to original serverA sends start with sync_only=true and does NOT reopen recording!
        transport.clearSent();
        assertTrue(ctrl.syncOnly("ws://serverA:14514/ws", "tok"));
        int g2 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g2);
        JSONObject start = new JSONObject(transport.sentTexts.get(0));
        assertTrue(start.getBoolean("sync_only"));
        assertFalse(ctrl.getSnapshot().recordingActive);
        assertEquals(SyncSessionController.SessionState.PAUSED, ctrl.getSnapshot().sessionState);

        // discardLocally unbinds serverA so serverB is now allowed.
        ctrl.discardLocally();
        assertFalse(ctrl.isBoundToDifferentServer("ws://serverB:14514/ws"));
        assertTrue(ctrl.startNewLecture("ws://serverB:14514/ws", "tok2", "lec_b"));
    }

    @Test
    public void incompleteSaveNeverClaimsComplete() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b4"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_gap");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_gap", 0, 0, 1, "一段文字"));
        ctrl.onAudioInterruption(400L, "mic_error");
        ctrl.requestSave();

        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_gap")
                .put("recording", false).put("doc_version", 2)
                .put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("acked_edit_ids", new JSONArray()).put("segments", new JSONArray())
                .put("transcript", "一段文字")
                .put("saved", true)
                .put("complete", false)
                .put("issues", new JSONArray().put("audio_gaps:1").put("failed_segments:1"))
                .put("gaps", new JSONArray().put(new JSONObject().put("duration_ms", 400)))
                .put("failed_segments", new JSONArray().put("seg_0001"))
                .toString());

        SyncSessionController.SessionSnapshot snap = ctrl.getSnapshot();
        assertEquals(SyncSessionController.SessionState.DONE, snap.sessionState);
        assertFalse(snap.saveComplete);
        assertFalse(snap.saveIncompletePaused);
        assertTrue(snap.serverSaved);
        assertTrue(snap.hasAudioGap);
        assertEquals(1, snap.failedSegments.size());
        assertFalse(snap.incompleteIssues.isEmpty());
        assertEquals("已保存到电脑（部分不完整，文稿已保留）", snap.statusMessage);
        String warning = SyncSessionController.formatWarningSummary(snap);
        assertNotNull(warning);
        assertFalse("Must not leak raw code: " + warning, warning.contains("failed_segments:"));
        assertFalse("Must not leak raw code: " + warning, warning.contains("audio_gaps:"));
        assertTrue(warning.contains("校正失败"));
        assertTrue(warning.contains("录音中断或缺失 1 处"));
        // Starting a new lecture is allowed cleanly after saved=true DONE.
        assertTrue(ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_after_incomplete"));
    }

    @Test
    public void savedFalseStaysPausedThenRetrySaveSucceeds() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_retry"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_retry");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_retry", 0, 0, 1, "一段文字"));

        // Capture 2s of audio, only 1s acked on first save attempt.
        ctrl.onAudioCaptured(pcmSamples(32000), 0, 64000);
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "audio_ack").put("protocol_version", 2).put("lecture_id", "lec_retry")
                .put("acked_audio_samples", 16000).put("recognized_samples", 16000).toString());

        transport.clearSent();
        ctrl.requestSave();
        // Simulate server returning done(saved=false) because audio was missing.
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_retry")
                .put("doc_version", 1).put("acked_audio_samples", 16000).put("recognized_samples", 16000)
                .put("segments", new JSONArray()).put("transcript", "一段文字")
                .put("saved", false).put("complete", false)
                .put("issues", new JSONArray().put("missing_audio:16000<32000"))
                .toString());

        SyncSessionController.SessionSnapshot pausedSnap = ctrl.getSnapshot();
        assertEquals(SyncSessionController.SessionState.PAUSED, pausedSnap.sessionState);
        assertTrue(pausedSnap.saveIncompletePaused);
        assertFalse(pausedSnap.serverSaved);
        assertFalse(pausedSnap.saveComplete);
        assertEquals("保存未完成，仍有未上传音频或修改，可重试或强制结束", pausedSnap.statusMessage);
        String warning = SyncSessionController.formatWarningSummary(pausedSnap);
        assertNotNull(warning);
        assertFalse("Must not leak raw missing_audio code: " + warning, warning.contains("missing_audio:"));
        assertTrue(warning.contains("1.0 秒音频未上传"));

        // Now retry save and server acks remaining audio.
        transport.clearSent();
        ctrl.requestSave();
        // Remaining audio frame should be re-sent cleanly.
        assertFalse(transport.sentBinaries.isEmpty());
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "audio_ack").put("protocol_version", 2).put("lecture_id", "lec_retry")
                .put("acked_audio_samples", 32000).put("recognized_samples", 32000).toString());

        assertTrue(transport.sentTypes.contains("save"));
        JSONObject saveMsg = new JSONObject(transport.sentTexts.get(transport.sentTexts.size() - 1));
        assertFalse(saveMsg.getBoolean("force"));

        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_retry")
                .put("doc_version", 2).put("acked_audio_samples", 32000).put("recognized_samples", 32000)
                .put("segments", new JSONArray()).put("transcript", "一段文字")
                .put("saved", true).put("complete", true)
                .put("issues", new JSONArray()).toString());

        SyncSessionController.SessionSnapshot doneSnap = ctrl.getSnapshot();
        assertEquals(SyncSessionController.SessionState.DONE, doneSnap.sessionState);
        assertTrue(doneSnap.saveComplete);
        assertFalse(doneSnap.saveIncompletePaused);
        assertEquals("已完成 · 录音和文字已完整保存到电脑", doneSnap.statusMessage);
        HistoryData.Detail receipt = HistoryArchive.receipt(doneSnap);
        assertEquals("一段文字", receipt.text);
        assertEquals("lec_retry", receipt.item.id);
        assertEquals(32000, receipt.item.duration);
        assertFalse(receipt.item.incomplete);
        assertFalse(receipt.item.edit);
        assertEquals(0, receipt.item.audio);
    }

    @Test
    public void savedFalseThenForceSaveExitsCleanlyAndAllowsNewLecture() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_force"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_force");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_force", 0, 0, 1, "保留文稿"));

        // Capture un-acked audio.
        ctrl.onAudioCaptured(pcmSamples(16000), 0, 32000);
        ctrl.requestSave();
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_force")
                .put("doc_version", 1).put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("segments", new JSONArray()).put("transcript", "保留文稿")
                .put("saved", false).put("complete", false)
                .put("issues", new JSONArray().put("missing_audio:0<16000"))
                .toString());

        assertEquals(SyncSessionController.SessionState.PAUSED, ctrl.getSnapshot().sessionState);
        assertTrue(ctrl.getSnapshot().saveIncompletePaused);

        // User chooses force save -> MUST send save with force=true immediately even without audio_ack!
        transport.clearSent();
        ctrl.requestForceSave();
        assertTrue("Expected save message on force save", transport.sentTypes.contains("save"));
        JSONObject saveMsg = null;
        for (String t : transport.sentTexts) {
            JSONObject obj = new JSONObject(t);
            if ("save".equals(obj.getString("type"))) {
                saveMsg = obj;
                break;
            }
        }
        assertNotNull(saveMsg);
        assertTrue(saveMsg.getBoolean("force"));

        JSONArray keptSegs = new JSONArray().put(new JSONObject()
                .put("id", "s1").put("text", "保留文稿").put("state", "corrected")
                .put("kind", "speech").put("sample_start", 0).put("sample_end", 0)
                .put("asr_version", 1).put("uncertain", false));
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_force")
                .put("doc_version", 1).put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("segments", keptSegs).put("transcript", "保留文稿")
                .put("saved", true).put("complete", false)
                .put("issues", new JSONArray().put("failed_segments:1"))
                .put("failed_segments", new JSONArray().put("seg_0001"))
                .toString());

        SyncSessionController.SessionSnapshot doneSnap = ctrl.getSnapshot();
        assertEquals(SyncSessionController.SessionState.DONE, doneSnap.sessionState);
        assertTrue(doneSnap.serverSaved);
        assertFalse(doneSnap.saveComplete);
        assertFalse(doneSnap.saveIncompletePaused);
        assertEquals("已保存到电脑（部分不完整，文稿已保留）", doneSnap.statusMessage);
        assertEquals("保留文稿", doneSnap.displayedText);
        // Must not trap user: starting a new lecture works cleanly.
        assertTrue(ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_next"));
    }

    @Test
    public void recoverableLocalBlocksNormalDoneUntilForceSave() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_local"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_local");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_local", 0, 0, 1, "原文"));
        ctrl.submitLocalEdit("修改后");
        ctrl.requestSave();

        // Server claims saved=true, complete=true, but client still has pending edit!
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_local")
                .put("doc_version", 1).put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("segments", new JSONArray()).put("transcript", "原文")
                .put("saved", true).put("complete", true)
                .put("issues", new JSONArray()).toString());

        assertEquals(SyncSessionController.SessionState.PAUSED, ctrl.getSnapshot().sessionState);
        assertTrue(ctrl.getSnapshot().saveIncompletePaused);
        assertFalse(ctrl.getSnapshot().saveComplete);

        // Force save allows exiting cleanly without trapping user.
        ctrl.requestForceSave();
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_local")
                .put("doc_version", 1).put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("segments", new JSONArray()).put("transcript", "原文")
                .put("saved", true).put("complete", true)
                .put("issues", new JSONArray()).toString());

        assertEquals(SyncSessionController.SessionState.DONE, ctrl.getSnapshot().sessionState);
        assertFalse(ctrl.getSnapshot().saveComplete);
        assertEquals("已保存到电脑（部分不完整，文稿已保留）", ctrl.getSnapshot().statusMessage);
    }

    @Test
    public void formatIssuesProducesReadableChineseWithoutDuplicates() {
        assertEquals("有 2 段校正失败（已保留原文）", SyncSessionController.formatIssue("failed_segments:2"));
        assertEquals("录音中断或缺失 3 处", SyncSessionController.formatIssue("audio_gaps:3"));
        assertEquals("尚有约 1.5 秒音频未上传到电脑", SyncSessionController.formatIssue("missing_audio:16000<40000"));
        List<String> list = java.util.Arrays.asList("failed_segments:1", "failed_segments:1", "audio_gaps:2");
        String joined = SyncSessionController.formatIssues(list);
        assertEquals("有 1 段校正失败（已保留原文）；录音中断或缺失 2 处", joined);
        assertFalse(joined.contains("failed_segments:"));
        assertFalse(joined.contains("audio_gaps:"));
    }

    @Test
    public void versionGapInPatchSendsSyncRequest() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b5"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_sync");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_sync", 0, 0, 1, "你好"));

        transport.clearSent();
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "doc_patch").put("protocol_version", 2).put("lecture_id", "lec_sync")
                .put("base_version", 5).put("doc_version", 6)
                .put("replace_from_index", 0).put("replace_delete_count", 1)
                .put("segments", new JSONArray()).toString());

        assertTrue(transport.sentTypes.contains("sync_request"));
    }

    @Test
    public void staleConnectionGenCallbacksIgnored() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b6"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_gen");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportFailure(g1, "drop");
        scheduler.runScheduled();
        int g2 = ctrl.getCurrentConnectionGen();
        assertTrue(g2 > g1);
        ctrl.onTransportOpen(g2);
        ctrl.onTransportMessage(g2, readyJson("lec_gen", 0, 0, 1, "ok"));

        // Late failure from old connection g1 must NOT disconnect g2!
        ctrl.onTransportFailure(g1, "stale failure");
        assertTrue(ctrl.getSnapshot().connected);
        assertTrue(ctrl.getSnapshot().ready);
    }

    @Test
    public void imeBaseVersionEditDuringServerExpansionSendsOnlyDelta() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_ime"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_ime");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_ime", 16000, 16000, 1, "求倒数"));

        // Server expands text while user is composing against v1 "求倒数".
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "doc_patch").put("protocol_version", 2).put("lecture_id", "lec_ime")
                .put("base_version", 1).put("doc_version", 2)
                .put("acked_audio_samples", 32000).put("recognized_samples", 32000)
                .put("replace_from_index", 0).put("replace_delete_count", 1)
                .put("segments", new JSONArray().put(new JSONObject()
                        .put("id", "s1").put("text", "求倒数。再看下一题。").put("state", "provisional")
                        .put("kind", "speech").put("sample_start", 0).put("sample_end", 32000)
                        .put("asr_version", 2).put("uncertain", false)))
                .toString());

        transport.clearSent();
        DocumentStore.PendingEdit edit = ctrl.submitLocalEdit(1, "求倒数", "求导数");
        assertNotNull(edit);
        assertEquals("求导数。再看下一题。", ctrl.getSnapshot().displayedText);
        assertEquals(1, transport.sentTexts.size());
        JSONObject editMsg = new JSONObject(transport.sentTexts.get(0));
        assertEquals("edit", editMsg.getString("type"));
        assertEquals(1, editMsg.getInt("base_version"));
        JSONObject op = editMsg.getJSONArray("ops").getJSONObject(0);
        assertEquals("倒", op.getString("old_text"));
        assertEquals("导", op.getString("new_text"));
    }

    @Test
    public void lostDoneAcrossDisconnectRetriesIdempotentSaveOnReadyStateSaved() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_lost_done"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_lost");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_lost", 0, 0, 1, "保存前文字"));

        transport.clearSent();
        ctrl.requestSave();
        assertTrue(transport.sentTypes.contains("save"));
        assertEquals(SyncSessionController.SessionState.SAVING, ctrl.getSnapshot().sessionState);

        // Disconnect before `done` arrives!
        ctrl.onTransportFailure(g1, "socket dropped before done");
        assertEquals(SyncSessionController.SessionState.SAVING, ctrl.getSnapshot().sessionState);
        assertNotNull("Reconnect must be scheduled while pendingSave", scheduler.lastTask);

        // Reconnect: server reports ready with state="saved".
        transport.clearSent();
        scheduler.runScheduled();
        int g2 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g2);
        ctrl.onTransportMessage(g2, new JSONObject()
                .put("type", "ready").put("protocol_version", 2).put("lecture_id", "lec_lost")
                .put("recording", false).put("state", "saved")
                .put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("doc_version", 1)
                .put("snapshot", new JSONObject().put("doc_version", 1).put("segments", new JSONArray())
                        .put("transcript", "保存前文字"))
                .toString());

        assertTrue("Expected idempotent save retry after ready(state=saved)", transport.sentTypes.contains("save"));

        ctrl.onTransportMessage(g2, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_lost")
                .put("doc_version", 1).put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("segments", new JSONArray()).put("transcript", "保存前文字")
                .put("saved", true).put("complete", true)
                .put("issues", new JSONArray()).toString());

        assertEquals(SyncSessionController.SessionState.DONE, ctrl.getSnapshot().sessionState);
        assertTrue(ctrl.getSnapshot().saveComplete);
    }

    @Test
    public void deferredAndConflictEditAcksAllowSaveWithoutHanging() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_deferred"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_def");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_def", 0, 0, 1, "原文内容"));

        DocumentStore.PendingEdit eDef = ctrl.submitLocalEdit(1, "原文内容", "原改内容");
        DocumentStore.PendingEdit eCon = ctrl.submitLocalEdit(1, "原改内容", "原冲内容");
        assertNotNull(eDef);
        assertNotNull(eCon);

        transport.clearSent();
        ctrl.requestSave();
        // Neither edit acked yet -> normal save MUST wait (not just sentEditsThisConn)!
        assertFalse("Normal save must wait for unsettled edits", transport.sentTypes.contains("save"));

        // Mark eDef as deferred -> still waiting for eCon.
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "lec_def")
                .put("edit_id", eDef.editId).put("status", "deferred").toString());
        assertFalse(transport.sentTypes.contains("save"));

        // Mark eCon as persist_failed -> MUST still wait!
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "lec_def")
                .put("edit_id", eCon.editId).put("status", "persist_failed").toString());
        assertFalse(transport.sentTypes.contains("save"));

        // Now eCon becomes terminal "conflict" -> only deferred eDef remains, so save MUST proceed!
        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "edit_ack").put("protocol_version", 2).put("lecture_id", "lec_def")
                .put("edit_id", eCon.editId).put("status", "conflict").toString());
        assertTrue("Normal save must proceed when all remaining edits are deferred",
                transport.sentTypes.contains("save"));
        assertTrue(ctrl.getSnapshot().hasEditConflict);
        assertEquals(1, ctrl.getSnapshot().editConflictCount);

        ctrl.onTransportMessage(g1, new JSONObject()
                .put("type", "done").put("protocol_version", 2).put("lecture_id", "lec_def")
                .put("doc_version", 2).put("acked_audio_samples", 0).put("recognized_samples", 0)
                .put("segments", new JSONArray()).put("transcript", "原文内容")
                .put("saved", true).put("complete", false)
                .put("issues", new JSONArray().put("edit_conflicts:1").put("pending_edits:1")).toString());

        assertEquals(SyncSessionController.SessionState.DONE, ctrl.getSnapshot().sessionState);
        assertFalse(ctrl.getSnapshot().saveComplete);
        String warning = SyncSessionController.formatWarningSummary(ctrl.getSnapshot());
        assertNotNull(warning);
        assertTrue(warning.contains("冲突"));
        assertTrue(warning.contains("本地修改尚未应用"));
        assertFalse(warning.contains("edit_conflicts:"));
        assertFalse(warning.contains("pending_edits:"));
    }

    @Test
    public void pausedDisconnectWithUnsyncedDataAutoRetriesReconnect() throws Exception {
        AudioBacklog backlog = new AudioBacklog(tmp.newFolder("b_paused_retry"));
        DocumentStore doc = new DocumentStore();
        FakeTransport transport = new FakeTransport();
        FakeScheduler scheduler = new FakeScheduler();
        SyncSessionController ctrl = new SyncSessionController(backlog, doc, transport, () -> 0L, scheduler);

        ctrl.startNewLecture("ws://host:14514/ws", "tok", "lec_pr");
        int g1 = ctrl.getCurrentConnectionGen();
        ctrl.onTransportOpen(g1);
        ctrl.onTransportMessage(g1, readyJson("lec_pr", 0, 0, 1, "初始"));

        // Capture unsynced audio, pause locally, then disconnect.
        ctrl.onAudioCaptured(pcmSamples(1600), 0, 3200);
        ctrl.pause("manual");
        ctrl.submitLocalEdit(1, "初始", "改后");
        ctrl.onTransportFailure(g1, "wifi lost while paused");

        assertEquals(SyncSessionController.SessionState.PAUSED, ctrl.getSnapshot().sessionState);
        assertNotNull("Paused disconnect with unsynced audio/edits MUST schedule reconnect",
                scheduler.lastTask);
        int genBefore = ctrl.getCurrentConnectionGen();
        scheduler.runScheduled();
        assertTrue("Scheduled reconnect must open new connection gen",
                ctrl.getCurrentConnectionGen() > genBefore);
    }

    @Test
    public void failedEarlyCorrectionDoesNotInflateLiveLagOrChangeTheSavedReceipt() throws Exception {
        try (AudioBacklog backlog = new AudioBacklog(tmp.newFolder("live_lag"))) {
            SyncSessionController ctrl = new SyncSessionController(backlog, new DocumentStore(),
                    new FakeTransport(), () -> 42L, new FakeScheduler());
            ctrl.startNewLecture("ws://host/ws", "tok", "lec_lag");
            int gen = ctrl.getCurrentConnectionGen();
            ctrl.onTransportOpen(gen);
            ctrl.onTransportMessage(gen, readyJson("lec_lag", 0, 0, 0, ""));
            ctrl.onAudioCaptured(pcmSamples(48000), 0, 96000);
            ctrl.onTransportMessage(gen, new JSONObject().put("type", "progress")
                    .put("acked_audio_samples", 40000).put("recognized_samples", 0)
                    .put("processed_samples", 24000).toString());
            assertEquals(1.0, ctrl.getSnapshot().recognitionLagSeconds, 0.001);
            assertEquals(0.5, ctrl.getSnapshot().queuedSeconds, 0.001);
            ctrl.onTransportMessage(gen, new JSONObject().put("type", "doc_patch")
                    .put("base_version", 0).put("doc_version", 1).put("replace_from_index", 0)
                    .put("segments", new JSONArray().put(new JSONObject().put("id", "live")
                            .put("text", "新句").put("sample_start", 24000).put("sample_end", 36000))).toString());
            assertEquals(0.25, ctrl.getSnapshot().recognitionLagSeconds, 0.001);
            assertEquals(0, ctrl.getSnapshot().recognizedSamples);
            assertThrows(org.json.JSONException.class, () -> HistoryArchive.receipt(ctrl.getSnapshot()));
            ctrl.discardLocally();
            ctrl.startNewLecture("ws://host/ws", "tok", "lec_next");
            int fresh = ctrl.getCurrentConnectionGen();
            ctrl.onTransportOpen(fresh);
            ctrl.onTransportMessage(fresh, readyJson("lec_next", 0, 0, 0, ""));
            ctrl.onAudioCaptured(pcmSamples(16000), 0, 32000);
            ctrl.onTransportMessage(fresh, new JSONObject().put("type", "audio_ack")
                    .put("acked_audio_samples", 16000).put("recognized_samples", 0).toString());
            assertEquals(1, ctrl.getSnapshot().recognitionLagSeconds, 0.001);
        }
    }

    @Test
    public void formatIssuesRound3TagsProduceReadableChinese() {
        assertEquals("有 2 处修改与识别结果冲突（已标出，请核对）",
                SyncSessionController.formatIssue("edit_conflicts:2"));
        assertEquals("仍有 3 处本地修改尚未应用",
                SyncSessionController.formatIssue("pending_edits:3"));
        assertEquals("有 1 段音频尚未完成识别",
                SyncSessionController.formatIssue("unprocessed_segments:1"));
        assertEquals("尚有约 2.0 秒录音未完成覆盖识别",
                SyncSessionController.formatIssue("uncovered_audio:16000<48000"));
        assertEquals("部分录音区间尚未完成识别覆盖",
                SyncSessionController.formatIssue("uncovered_audio:gap"));
        assertEquals("仍有约 12 秒录音未被识别覆盖",
                SyncSessionController.formatIssue("uncovered_audio:192000"));
        assertEquals("仍有约 24 秒录音未被识别覆盖",
                SyncSessionController.formatIssue("uncovered_audio:375520"));
    }
}
