package moe.pigqwq.classroomasr;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;

/**
 * Pure-Java Protocol v2 session state machine.
 * - Single lecture_id bound to (serverUrl, lecture_id).
 * - Never stops recording on WebSocket disconnect; buffers audio + timeline events.
 * - Exponential reconnect backoff: 1s -> 2s -> 4s -> 8s -> 15s.
 * - Reconnect replays pending edits FIRST, then timeline events and ASR2 audio
 *   chunks in strict sample order.
 * - Supports sync_only mode when paused offline with pending edits/audio.
 */
public final class SyncSessionController {

    public enum SessionState {
        IDLE,
        CONNECTING,
        RECORDING,
        PAUSED,
        SAVING,
        DONE,
        ERROR
    }

    public enum SyncState {
        SYNCED,
        PENDING,
        SYNCING,
        DISCONNECTED,
        SERVER_MISMATCH
    }

    public interface Transport {
        void connect(String serverUrl, String token);
        boolean sendText(String json);
        boolean sendBinary(byte[] data);
        void close(int code, String reason);
    }

    public interface Clock {
        long nowMillis();
    }

    public interface Scheduler {
        void scheduleReconnect(long delayMillis, Runnable task);
        void cancelReconnect();
    }

    public interface Listener {
        void onSnapshotChanged(SessionSnapshot snapshot);
        void onNotice(String message);
    }

    public static final class TimelineEvent {
        public final String eventId;
        public final String type; // "pause", "resume", "audio_gap"
        public final long sampleOffset;
        public final String reason;
        public final long durationMs;
        boolean everSent;

        TimelineEvent(String eventId, String type, long sampleOffset, String reason, long durationMs) {
            this.eventId = eventId;
            this.type = type;
            this.sampleOffset = sampleOffset;
            this.reason = reason;
            this.durationMs = durationMs;
        }
    }

    public static final class SessionSnapshot {
        public final SessionState sessionState;
        public final SyncState syncState;
        public final String lectureId;
        public final String boundServerUrl;
        public final String statusMessage;
        public final String displayedText;
        public final List<DocumentStore.DocSegment> segments;
        public final int docVersion;
        public final long totalCapturedSamples;
        public final long ackedAudioSamples;
        public final long recognizedSamples;
        public final double queuedSeconds;
        public final double recognitionLagSeconds;
        public final int pendingEditCount;
        public final int pendingEventCount;
        public final boolean connected;
        public final boolean ready;
        public final boolean recordingActive;
        public final boolean syncOnly;
        public final boolean hasAudioGap;
        public final boolean hasStorageError;
        public final boolean saveComplete;
        public final boolean saveIncompletePaused;
        public final boolean serverSaved;
        public final boolean hasEditConflict;
        public final int editConflictCount;
        public final List<String> incompleteIssues;
        public final List<String> failedSegments;
        public final long startedAtMillis;

        SessionSnapshot(SessionState sessionState, SyncState syncState, String lectureId,
                        String boundServerUrl, String statusMessage, String displayedText,
                        List<DocumentStore.DocSegment> segments, int docVersion,
                        long totalCapturedSamples, long ackedAudioSamples, long recognizedSamples,
                        double queuedSeconds, double recognitionLagSeconds,
                        int pendingEditCount, int pendingEventCount,
                        boolean connected, boolean ready, boolean recordingActive,
                        boolean syncOnly, boolean hasAudioGap, boolean hasStorageError,
                        boolean saveComplete, boolean saveIncompletePaused, boolean serverSaved,
                        boolean hasEditConflict, int editConflictCount,
                        List<String> incompleteIssues,
                        List<String> failedSegments, long startedAtMillis) {
            this.sessionState = sessionState;
            this.syncState = syncState;
            this.lectureId = lectureId;
            this.boundServerUrl = boundServerUrl;
            this.statusMessage = statusMessage;
            this.displayedText = displayedText;
            this.segments = segments;
            this.docVersion = docVersion;
            this.totalCapturedSamples = totalCapturedSamples;
            this.ackedAudioSamples = ackedAudioSamples;
            this.recognizedSamples = recognizedSamples;
            this.queuedSeconds = queuedSeconds;
            this.recognitionLagSeconds = recognitionLagSeconds;
            this.pendingEditCount = pendingEditCount;
            this.pendingEventCount = pendingEventCount;
            this.connected = connected;
            this.ready = ready;
            this.recordingActive = recordingActive;
            this.syncOnly = syncOnly;
            this.hasAudioGap = hasAudioGap;
            this.hasStorageError = hasStorageError;
            this.saveComplete = saveComplete;
            this.saveIncompletePaused = saveIncompletePaused;
            this.serverSaved = serverSaved;
            this.hasEditConflict = hasEditConflict;
            this.editConflictCount = editConflictCount;
            this.incompleteIssues = incompleteIssues;
            this.failedSegments = failedSegments;
            this.startedAtMillis = startedAtMillis;
        }
    }

    public static final long MAX_BACKOFF_MILLIS = 15_000L;
    public static final long INITIAL_BACKOFF_MILLIS = 1_000L;
    public static final long MAX_IN_FLIGHT_AUDIO_BYTES = 16L * ProtocolCodec.MAX_AUDIO_CHUNK_BYTES; // 16s

    private final AudioBacklog backlog;
    private final DocumentStore document;
    private final Transport transport;
    private final Clock clock;
    private final Scheduler scheduler;
    private Listener listener;

    private SessionState sessionState = SessionState.IDLE;
    private String lectureId = "";
    private String boundServerUrl = "";
    private String boundToken = "";
    private String statusMessage = "准备就绪";

    private boolean connected;
    private boolean ready;
    private boolean recordingRequested;
    private boolean pausedLocally;
    private boolean pendingSave;
    private boolean saveSent;
    private boolean forceSaveRequested;
    private boolean saveIncompletePaused;
    private boolean lastServerSaved = true;
    private boolean serverAlreadySaved;
    private boolean syncOnlyMode;
    private boolean serverMismatch;
    private boolean hasAudioGap;
    private boolean hasStorageError;
    private boolean lastSaveComplete = true;
    private boolean intentionalClose;

    private long startedAtMillis;
    private long nextSendSample;
    // A failed early correction may leave the old server's recognized_samples
    // at zero even while the latest speech continues to be transcribed.
    private long processedThrough;
    private int reconnectAttempts;
    private int connectionGen;
    private int idCounter;

    private final List<TimelineEvent> pendingEvents = new ArrayList<>();
    private final Set<String> sentEditsThisConn = new LinkedHashSet<>();
    private final Set<String> retriedDuringSave = new LinkedHashSet<>();
    private final Set<String> sentEventsThisConn = new LinkedHashSet<>();
    private final List<String> incompleteIssues = new ArrayList<>();
    private final List<String> failedSegments = new ArrayList<>();
    private final List<JSONObject> serverGaps = new ArrayList<>();

    public SyncSessionController(AudioBacklog backlog, DocumentStore document,
                                 Transport transport, Clock clock, Scheduler scheduler) {
        this.backlog = backlog;
        this.document = document;
        this.transport = transport;
        this.clock = clock;
        this.scheduler = scheduler;
    }

    public synchronized void setListener(Listener listener) {
        this.listener = listener;
        if (listener != null) {
            listener.onSnapshotChanged(buildSnapshotLocked());
        }
    }

    public synchronized boolean isBoundToDifferentServer(String serverUrl) {
        if (lectureId.isEmpty() || sessionState == SessionState.IDLE || sessionState == SessionState.DONE) {
            return false;
        }
        if (!hasUnsyncedDataLocked() && !recordingRequested && sessionState != SessionState.PAUSED) {
            return false;
        }
        return !normalizeUrl(serverUrl).equals(normalizeUrl(boundServerUrl));
    }

    public synchronized boolean hasUnsyncedData() {
        return hasUnsyncedDataLocked();
    }

    private boolean hasUnsyncedDataLocked() {
        if (lectureId.isEmpty()) {
            return false;
        }
        return backlog.getQueuedSamples() > 0
                || document.hasPendingEdits()
                || !pendingEvents.isEmpty()
                || pendingSave;
    }

    public synchronized boolean startNewLecture(String serverUrl, String token) {
        return startNewLecture(serverUrl, token, generateLectureId());
    }

    public synchronized boolean startNewLecture(String serverUrl, String token, String newLectureId) {
        if (isBoundToDifferentServer(serverUrl)) {
            serverMismatch = true;
            statusMessage = "当前课堂尚未同步到原服务器，已阻止发送到新服务器";
            notifyNotice("当前课堂绑定在 " + boundServerUrl + "，请先同步或放弃本地未同步内容");
            notifySnapshotLocked();
            return false;
        }
        scheduler.cancelReconnect();
        resetStateForNewLectureLocked(serverUrl, token, newLectureId);
        sessionState = SessionState.CONNECTING;
        recordingRequested = true;
        pausedLocally = false;
        syncOnlyMode = false;
        statusMessage = "正在连接电脑…";
        openTransportLocked();
        notifySnapshotLocked();
        return true;
    }

    public synchronized boolean reconnectIfNeeded(String serverUrl, String token) {
        if (lectureId.isEmpty() || sessionState == SessionState.IDLE || sessionState == SessionState.DONE) {
            return false;
        }
        if (serverUrl != null && !serverUrl.isEmpty()
                && !normalizeUrl(serverUrl).equals(normalizeUrl(boundServerUrl))) {
            serverMismatch = true;
            statusMessage = "服务器地址已变更，已阻止将旧课堂发送至新服务器";
            notifyNotice("请切回原服务器 " + boundServerUrl + " 同步，或先放弃未同步内容");
            notifySnapshotLocked();
            return false;
        }
        serverMismatch = false;
        if (token != null && !token.isEmpty()) {
            boundToken = token;
        }
        if (connected) {
            return true;
        }
        scheduler.cancelReconnect();
        openTransportLocked();
        notifySnapshotLocked();
        return true;
    }

    public synchronized boolean syncOnly(String serverUrl, String token) {
        if (lectureId.isEmpty() || sessionState == SessionState.IDLE || sessionState == SessionState.DONE) {
            return false;
        }
        if (serverUrl != null && !serverUrl.isEmpty()
                && !normalizeUrl(serverUrl).equals(normalizeUrl(boundServerUrl))) {
            serverMismatch = true;
            statusMessage = "服务器地址已变更，已阻止将旧课堂同步至新服务器";
            notifyNotice("无法自动同步到新服务器，请切回 " + boundServerUrl);
            notifySnapshotLocked();
            return false;
        }
        serverMismatch = false;
        if (token != null && !token.isEmpty()) {
            boundToken = token;
        }
        syncOnlyMode = true;
        recordingRequested = false;
        pausedLocally = true;
        statusMessage = "正在同步离线修改与音频…";
        if (connected && ready) {
            pumpOutgoingLocked();
        } else if (!connected) {
            scheduler.cancelReconnect();
            openTransportLocked();
        }
        notifySnapshotLocked();
        return true;
    }

    public synchronized void onTransportOpen(int connGen) {
        if (connGen != connectionGen) {
            return;
        }
        connected = true;
        ready = false;
        serverMismatch = false;
        sentEditsThisConn.clear();
        sentEventsThisConn.clear();
        try {
            String startJson = ProtocolCodec.encodeStart(
                    lectureId,
                    document.getDocVersion(),
                    backlog.getTotalCapturedSamples(),
                    syncOnlyMode
            );
            if (!transport.sendText(startJson)) {
                handleDisconnectLocked(connGen, "发送启动消息失败");
                return;
            }
        } catch (JSONException e) {
            handleDisconnectLocked(connGen, "启动参数编码失败");
            return;
        }
        notifySnapshotLocked();
    }

    public synchronized void onTransportMessage(int connGen, String json) {
        if (connGen != connectionGen || intentionalClose) {
            return;
        }
        final ProtocolCodec.ServerMessage msg;
        try {
            msg = ProtocolCodec.decodeServerMessage(json);
        } catch (JSONException e) {
            statusMessage = "电脑返回了无法解析的数据";
            notifyNotice(statusMessage);
            notifySnapshotLocked();
            return;
        }
        if (!msg.lectureId.isEmpty() && !lectureId.isEmpty() && !msg.lectureId.equals(lectureId)) {
            return; // Ignore messages belonging to another lecture.
        }

        if (msg.processedSamples > processedThrough) {
            processedThrough = Math.min(msg.processedSamples, backlog.getTotalCapturedSamples());
        }
        if (msg.hasSnapshot && msg.docVersion >= document.getDocVersion()) trackSpeech(msg);
        switch (msg.type) {
            case "ready":
                handleReadyLocked(msg);
                break;
            case "audio_ack":
                handleAudioAckLocked(msg);
                break;
            case "doc_snapshot":
                document.applySnapshot(msg);
                backlog.ackUpTo(document.getAckedAudioSamples());
                pumpOutgoingLocked();
                break;
            case "doc_patch":
                handleDocPatchLocked(msg);
                break;
            case "edit_ack":
                document.applyEditAck(msg);
                if ("conflict_kept_user".equals(msg.status) || "conflict".equals(msg.status)) {
                    notifyNotice("部分修改与最新识别结果存在冲突，请核对文稿");
                } else if ("persist_failed".equals(msg.status) && !document.isEditApplied(msg.editId)) {
                    handleEditPersistFailureLocked(msg.editId);
                }
                pumpOutgoingLocked();
                break;
            case "event_ack":
                handleEventAckLocked(msg);
                break;
            case "progress":
                document.updateAudioProgress(msg.ackedAudioSamples, msg.recognizedSamples);
                backlog.ackUpTo(document.getAckedAudioSamples());
                break;
            case "paused":
                handlePausedLocked(msg);
                break;
            case "done":
                handleDoneLocked(msg);
                break;
            case "error":
                handleErrorLocked(msg);
                break;
            default:
                break;
        }
        notifySnapshotLocked();
    }

    public synchronized void onTransportFailure(int connGen, String reason) {
        if (connGen != connectionGen || intentionalClose) {
            return;
        }
        handleDisconnectLocked(connGen, reason == null || reason.isEmpty() ? "连接失败" : reason);
        notifySnapshotLocked();
    }

    public synchronized void onTransportClosed(int connGen, int code, String reason) {
        if (connGen != connectionGen || intentionalClose) {
            return;
        }
        handleDisconnectLocked(connGen, reason == null || reason.isEmpty() ? "连接已断开" : "连接已断开：" + reason);
        notifySnapshotLocked();
    }

    /**
     * Appends captured PCM16 audio into the file-backed backlog.
     * NEVER drops audio on disconnect; if disk is full, emits an audio_gap event.
     */
    public synchronized void onAudioCaptured(byte[] pcm, int offset, int length) {
        if (sessionState == SessionState.DONE || sessionState == SessionState.IDLE) {
            return;
        }
        try {
            backlog.append(pcm, offset, length);
        } catch (AudioBacklog.StorageFullException e) {
            hasStorageError = true;
            hasAudioGap = true;
            long approxMs = Math.max(1L, Math.round((length / (double) AudioBacklog.BYTES_PER_SECOND) * 1000.0));
            recordGapLocked(approxMs, "storage_full");
            statusMessage = "存储空间不足，部分录音未能缓存";
            notifyNotice(statusMessage);
            notifySnapshotLocked();
            return;
        } catch (IOException e) {
            hasAudioGap = true;
            long approxMs = Math.max(1L, Math.round((length / (double) AudioBacklog.BYTES_PER_SECOND) * 1000.0));
            recordGapLocked(approxMs, "mic_error");
            statusMessage = "音频缓存写入失败";
            notifyNotice(statusMessage);
            notifySnapshotLocked();
            return;
        }

        if (connected && ready && !syncOnlyMode) {
            pumpOutgoingLocked();
        }
        notifySnapshotLocked();
    }

    public synchronized void onAudioInterruption(long durationMs, String reason) {
        if (lectureId.isEmpty() || sessionState == SessionState.DONE || sessionState == SessionState.IDLE) {
            return;
        }
        hasAudioGap = true;
        recordGapLocked(Math.max(0L, durationMs), reason == null ? "interrupted" : reason);
        if (connected && ready) {
            pumpOutgoingLocked();
        }
        notifySnapshotLocked();
    }

    public synchronized DocumentStore.PendingEdit submitLocalEdit(String newDisplayedText) {
        return submitLocalEdit(document.getDocVersion(), document.getDisplayedText(), newDisplayedText);
    }

    public synchronized DocumentStore.PendingEdit submitLocalEdit(
            int baseVersion, String baseText, String newDisplayedText) {
        if (lectureId.isEmpty() || sessionState == SessionState.DONE || sessionState == SessionState.SAVING) {
            return null;
        }
        DocumentStore.PendingEdit edit = document.enqueueLocalEdit(
                nextId("edit"), baseVersion, baseText, newDisplayedText);
        if (edit == null) {
            return null;
        }
        if (connected && ready) {
            sendEditLocked(edit);
        }
        notifySnapshotLocked();
        return edit;
    }

    private void handleEditPersistFailureLocked(String editId) {
        if (!pendingSave || forceSaveRequested || saveSent) {
            notifyNotice("电脑未能保存修改，本地仍保留，保存时将重试");
            return;
        }
        if (retriedDuringSave.add(editId)) {
            // pumpOutgoingLocked resends the same idempotent edit once.
            sentEditsThisConn.remove(editId);
            return;
        }
        // A full disk must not trap the user in SAVING or cause a retry loop.
        pendingSave = false;
        lastSaveComplete = false;
        saveIncompletePaused = true;
        sessionState = SessionState.PAUSED;
        statusMessage = "电脑未能保存修改，本地仍保留，请检查电脑存储后重试";
        notifyNotice(statusMessage);
    }

    public synchronized void pause(String reason) {
        if (lectureId.isEmpty() || sessionState == SessionState.DONE || sessionState == SessionState.IDLE) {
            return;
        }
        pausedLocally = true;
        recordingRequested = false;
        sessionState = SessionState.PAUSED;
        TimelineEvent ev = new TimelineEvent(
                nextId("evt"), "pause", backlog.getTotalCapturedSamples(),
                reason == null ? "manual" : reason, 0L);
        pendingEvents.add(ev);
        statusMessage = connected ? "已暂停 · 可直接修改文字，再保存或继续转录" : "已离线暂停 · 修改与音频将在重连后同步";
        if (connected && ready) {
            pumpOutgoingLocked();
        }
        notifySnapshotLocked();
    }

    public synchronized void resume() {
        if (lectureId.isEmpty() || sessionState == SessionState.DONE || sessionState == SessionState.IDLE) {
            return;
        }
        pausedLocally = false;
        recordingRequested = true;
        syncOnlyMode = false;
        forceSaveRequested = false;
        saveIncompletePaused = false;
        sessionState = connected && ready ? SessionState.RECORDING : SessionState.CONNECTING;
        TimelineEvent ev = new TimelineEvent(
                nextId("evt"), "resume", backlog.getTotalCapturedSamples(), "manual", 0L);
        pendingEvents.add(ev);
        statusMessage = connected && ready ? "正在继续转录…" : "正在继续录音并等待重连…";
        if (connected && ready) {
            pumpOutgoingLocked();
        } else if (!connected && !serverMismatch) {
            scheduler.cancelReconnect();
            openTransportLocked();
        }
        notifySnapshotLocked();
    }

    public synchronized boolean resume(String serverUrl, String token) {
        if (sessionState != SessionState.PAUSED || isBoundToDifferentServer(serverUrl)) {
            return false;
        }
        boundToken = token == null ? "" : token;
        serverMismatch = false;
        resume();
        return true;
    }

    public synchronized void requestSave() {
        requestSaveInternal(false);
    }

    public synchronized void requestForceSave() {
        requestSaveInternal(true);
    }

    private void requestSaveInternal(boolean force) {
        if (lectureId.isEmpty() || sessionState == SessionState.DONE || sessionState == SessionState.IDLE) {
            return;
        }
        forceSaveRequested = force;
        saveIncompletePaused = false;
        pendingSave = true;
        saveSent = false;
        pausedLocally = true;
        recordingRequested = false;
        syncOnlyMode = true;
        sessionState = SessionState.SAVING;
        sentEditsThisConn.clear();
        retriedDuringSave.clear();
        statusMessage = force ? "正在强制结束并保存…" : "正在同步并保存…";
        if (connected && ready) {
            pumpOutgoingLocked();
        } else if (!connected && !serverMismatch) {
            scheduler.cancelReconnect();
            openTransportLocked();
        }
        notifySnapshotLocked();
    }

    public synchronized void discardLocally() {
        scheduler.cancelReconnect();
        intentionalClose = true;
        connectionGen++;
        connected = false;
        ready = false;
        try {
            transport.close(1000, "已放弃");
        } catch (Exception ignored) {
        }
        backlog.clear();
        document.reset();
        processedThrough = 0;
        pendingEvents.clear();
        sentEditsThisConn.clear();
        sentEventsThisConn.clear();
        retriedDuringSave.clear();
        incompleteIssues.clear();
        failedSegments.clear();
        serverGaps.clear();
        lectureId = "";
        boundServerUrl = "";
        boundToken = "";
        recordingRequested = false;
        pausedLocally = false;
        pendingSave = false;
        saveSent = false;
        forceSaveRequested = false;
        saveIncompletePaused = false;
        lastServerSaved = true;
        serverAlreadySaved = false;
        syncOnlyMode = false;
        serverMismatch = false;
        hasAudioGap = false;
        hasStorageError = false;
        lastSaveComplete = true;
        nextSendSample = 0;
        reconnectAttempts = 0;
        startedAtMillis = 0;
        sessionState = SessionState.IDLE;
        statusMessage = "准备就绪";
        notifySnapshotLocked();
    }

    public synchronized int getCurrentConnectionGen() {
        return connectionGen;
    }

    public synchronized SessionSnapshot getSnapshot() {
        return buildSnapshotLocked();
    }

    synchronized void refreshSaved(String address, String token, HistoryData.Detail detail) {
        if (sessionState != SessionState.DONE || !lectureId.equals(detail.item.id)
                || !boundServerUrl.equals(address) || !boundToken.equals(token) || detail.item.trashed
                || detail.item.unfinished || detail.item.version <= document.getDocVersion()) return;
        List<DocumentStore.DocSegment> saved = new ArrayList<>(detail.parts.size());
        for (HistoryData.Part part : detail.parts) {
            saved.add(new DocumentStore.DocSegment(part.id, part.text, "finalized",
                    part.speech ? "speech" : "break", part.start, part.end, 0, part.failed));
        }
        if (document.refreshSaved(detail.item.version, saved)) notifySnapshotLocked();
    }

    public static long computeBackoffMillis(int attempt) {
        if (attempt <= 0) {
            return INITIAL_BACKOFF_MILLIS;
        }
        long delay = INITIAL_BACKOFF_MILLIS;
        for (int i = 0; i < attempt; i++) {
            if (delay >= MAX_BACKOFF_MILLIS) {
                return MAX_BACKOFF_MILLIS;
            }
            delay = Math.min(MAX_BACKOFF_MILLIS, delay * 2L);
        }
        return delay;
    }

    private void resetStateForNewLectureLocked(String serverUrl, String token, String newLectureId) {
        intentionalClose = true;
        connectionGen++;
        connected = false;
        ready = false;
        backlog.clear();
        document.reset();
        processedThrough = 0;
        pendingEvents.clear();
        sentEditsThisConn.clear();
        sentEventsThisConn.clear();
        retriedDuringSave.clear();
        incompleteIssues.clear();
        failedSegments.clear();
        serverGaps.clear();

        this.lectureId = newLectureId;
        this.boundServerUrl = serverUrl == null ? "" : serverUrl.trim();
        this.boundToken = token == null ? "" : token.trim();
        this.hasAudioGap = false;
        this.hasStorageError = false;
        this.lastSaveComplete = true;
        this.lastServerSaved = true;
        this.serverAlreadySaved = false;
        this.saveIncompletePaused = false;
        this.forceSaveRequested = false;
        this.serverMismatch = false;
        this.pendingSave = false;
        this.saveSent = false;
        this.nextSendSample = 0;
        this.reconnectAttempts = 0;
        this.startedAtMillis = clock.nowMillis();
    }

    private void openTransportLocked() {
        intentionalClose = false;
        connectionGen++;
        connected = false;
        ready = false;
        saveSent = false;
        sentEditsThisConn.clear();
        sentEventsThisConn.clear();
        transport.connect(boundServerUrl, boundToken);
    }

    private void handleReadyLocked(ProtocolCodec.ServerMessage msg) {
        reconnectAttempts = 0;
        ready = true;
        serverAlreadySaved = "saved".equals(msg.state);
        document.applyReady(msg);
        if (document.needsResync()) {
            sendSyncRequestLocked();
        }
        backlog.ackUpTo(document.getAckedAudioSamples());
        nextSendSample = Math.max(backlog.getBaseSampleOffset(), document.getAckedAudioSamples());

        for (String evId : msg.completedEventIds) {
            markEventCompletedLocked(evId);
        }

        if (startedAtMillis == 0) {
            startedAtMillis = clock.nowMillis();
        }

        if (pendingSave) {
            sessionState = SessionState.SAVING;
            if (serverAlreadySaved) {
                saveSent = false;
                statusMessage = "正在确认电脑保存结果…";
            } else {
                statusMessage = "正在同步并保存…";
            }
        } else if (pausedLocally || syncOnlyMode) {
            sessionState = SessionState.PAUSED;
            statusMessage = hasUnsyncedDataLocked() ? "已暂停 · 正在同步离线内容…" : "已暂停 · 已与电脑同步";
        } else if (recordingRequested) {
            sessionState = SessionState.RECORDING;
            statusMessage = "正在转录 00:00";
        } else if ("paused".equals(msg.state)) {
            sessionState = SessionState.PAUSED;
            statusMessage = "已暂停";
        }

        // Strict reconnect replay: edits FIRST, then timeline events + audio in sample order.
        pumpOutgoingLocked();
    }

    private void handleAudioAckLocked(ProtocolCodec.ServerMessage msg) {
        document.updateAudioProgress(msg.ackedAudioSamples, msg.recognizedSamples);
        backlog.ackUpTo(document.getAckedAudioSamples());
        if (nextSendSample < backlog.getBaseSampleOffset()) {
            nextSendSample = backlog.getBaseSampleOffset();
        }
        pumpOutgoingLocked();
    }

    private void handleDocPatchLocked(ProtocolCodec.ServerMessage msg) {
        DocumentStore.PatchResult result = document.applyPatch(msg);
        if (result == DocumentStore.PatchResult.APPLIED) trackSpeech(msg);
        backlog.ackUpTo(document.getAckedAudioSamples());
        if (result == DocumentStore.PatchResult.NEEDS_RESYNC) {
            sendSyncRequestLocked();
        } else if (pendingSave) {
            pumpOutgoingLocked();
        }
    }

    private void trackSpeech(ProtocolCodec.ServerMessage msg) {
        long captured = backlog.getTotalCapturedSamples();
        for (DocumentStore.DocSegment part : msg.segments) {
            if ("speech".equals(part.kind) && part.sampleStart >= 0 && part.sampleEnd > part.sampleStart) {
                processedThrough = Math.max(processedThrough, Math.min(part.sampleEnd, captured));
            }
        }
    }

    private void handleEventAckLocked(ProtocolCodec.ServerMessage msg) {
        if (msg.eventId != null && !msg.eventId.isEmpty()) {
            markEventCompletedLocked(msg.eventId);
        }
        pumpOutgoingLocked();
    }

    private void handlePausedLocked(ProtocolCodec.ServerMessage msg) {
        document.applySnapshot(msg);
        backlog.ackUpTo(document.getAckedAudioSamples());
        if (msg.eventId != null && !msg.eventId.isEmpty()) {
            markEventCompletedLocked(msg.eventId);
        }
        if (!recordingRequested && !pendingSave) {
            sessionState = SessionState.PAUSED;
            statusMessage = hasUnsyncedDataLocked()
                    ? "已暂停 · 仍有待同步内容"
                    : "已暂停 · 可直接修改文字，再保存或继续转录";
        }
        pumpOutgoingLocked();
    }

    private void handleDoneLocked(ProtocolCodec.ServerMessage msg) {
        document.applySnapshot(msg);
        backlog.ackUpTo(document.getAckedAudioSamples());
        incompleteIssues.clear();
        incompleteIssues.addAll(msg.issues);
        failedSegments.clear();
        failedSegments.addAll(msg.failedSegments);
        serverGaps.clear();
        serverGaps.addAll(msg.gaps);
        if (!msg.gaps.isEmpty()) {
            hasAudioGap = true;
        }

        boolean hasMissingAudioIssue = ProtocolCodec.hasMissingAudioIssue(msg.issues);
        boolean serverSaved = msg.hasSavedField ? msg.saved : !hasMissingAudioIssue;
        boolean hasUnsettledPendingEdits = document.hasPendingEdits() && !document.areAllPendingEditsDeferred();
        boolean hasRecoverableLocal = backlog.getTotalCapturedSamples() > document.getAckedAudioSamples()
                || hasUnsettledPendingEdits;
        boolean wasForceSave = forceSaveRequested;

        lastServerSaved = serverSaved;
        serverAlreadySaved = serverSaved;
        pendingSave = false;
        saveSent = false;
        forceSaveRequested = false;

        if (!serverSaved || (hasRecoverableLocal && !wasForceSave)) {
            lastSaveComplete = false;
            saveIncompletePaused = true;
            recordingRequested = false;
            pausedLocally = true;
            syncOnlyMode = true;
            nextSendSample = Math.max(backlog.getBaseSampleOffset(), document.getAckedAudioSamples());
            sessionState = SessionState.PAUSED;
            statusMessage = "保存未完成，仍有未上传音频或修改，可重试或强制结束";
            return;
        }

        lastSaveComplete = msg.complete
                && !hasAudioGap
                && !hasRecoverableLocal
                && !document.hasPendingEdits()
                && !document.hasEditConflict()
                && failedSegments.isEmpty()
                && incompleteIssues.isEmpty();
        saveIncompletePaused = false;
        recordingRequested = false;
        pausedLocally = false;
        sessionState = SessionState.DONE;
        if (lastSaveComplete) {
            statusMessage = "已完成 · 录音和文字已完整保存到电脑";
        } else {
            statusMessage = "已保存到电脑（部分不完整，文稿已保留）";
        }
        scheduler.cancelReconnect();
        intentionalClose = true;
        connected = false;
        ready = false;
        try {
            transport.close(1000, "完成");
        } catch (Exception ignored) {
        }
    }

    private void handleErrorLocked(ProtocolCodec.ServerMessage msg) {
        String text = msg.message == null || msg.message.isEmpty() ? "识别服务错误" : msg.message;
        statusMessage = text;
        notifyNotice(text);
        if ("lecture_mismatch".equals(msg.code) || "auth_failed".equals(msg.code)) {
            scheduler.cancelReconnect();
        }
    }

    private void handleDisconnectLocked(int connGen, String reason) {
        connected = false;
        ready = false;
        saveSent = false;
        sentEditsThisConn.clear();
        sentEventsThisConn.clear();
        // NEVER pause or stop recording on disconnect!
        if (recordingRequested) {
            statusMessage = "连接已断开，录音继续本地缓存…";
        } else if (pendingSave) {
            statusMessage = "连接已断开，等待重连后完成保存…";
        } else if (hasUnsyncedDataLocked()) {
            statusMessage = "连接已断开，等待重连同步…";
        } else {
            statusMessage = reason;
        }
        if ((recordingRequested || hasUnsyncedDataLocked() || pendingSave)
                && !serverMismatch && sessionState != SessionState.DONE && sessionState != SessionState.IDLE) {
            long delay = computeBackoffMillis(reconnectAttempts++);
            final int scheduledGen = connGen;
            scheduler.scheduleReconnect(delay, () -> {
                synchronized (SyncSessionController.this) {
                    if (scheduledGen != connectionGen || intentionalClose || connected
                            || serverMismatch || sessionState == SessionState.DONE
                            || sessionState == SessionState.IDLE) {
                        return;
                    }
                    openTransportLocked();
                    notifySnapshotLocked();
                }
            });
        }
    }

    /**
     * Replays pending edits FIRST, then interleaves timeline events (pause, resume,
     * audio_gap) and ASR2 binary audio chunks in strict sample order.
     */
    private void pumpOutgoingLocked() {
        if (!connected || !ready) {
            return;
        }

        // 1. Pending edits FIRST.
        for (DocumentStore.PendingEdit edit : document.getPendingEdits()) {
            if (!sentEditsThisConn.contains(edit.editId)) {
                if (!sendEditLocked(edit)) {
                    return;
                }
            }
        }

        // 2. Timeline events and ASR2 audio chunks in strict sample order.
        long maxInFlightSamples = MAX_IN_FLIGHT_AUDIO_BYTES / AudioBacklog.BYTES_PER_SAMPLE;
        while (connected && ready) {
            TimelineEvent nextEvent = findNextUnsentEventLocked();
            if (nextEvent != null && nextEvent.sampleOffset <= nextSendSample) {
                if (!sendTimelineEventLocked(nextEvent)) {
                    return;
                }
                continue;
            }

            long acked = document.getAckedAudioSamples();
            long effectiveStart = Math.max(nextSendSample, backlog.getBaseSampleOffset());
            if (effectiveStart >= backlog.getTotalCapturedSamples()) {
                break;
            }
            long windowRemaining = maxInFlightSamples - (effectiveStart - acked);
            if (windowRemaining <= 0) {
                break; // Wait for audio_ack before pushing more audio into socket queue.
            }

            int maxBytes = (int) Math.min(ProtocolCodec.MAX_AUDIO_CHUNK_BYTES,
                    windowRemaining * AudioBacklog.BYTES_PER_SAMPLE);
            if (nextEvent != null && nextEvent.sampleOffset > effectiveStart) {
                long samplesUntilEvent = nextEvent.sampleOffset - effectiveStart;
                long bytesUntilEvent = samplesUntilEvent * AudioBacklog.BYTES_PER_SAMPLE;
                if (bytesUntilEvent < maxBytes) {
                    maxBytes = (int) bytesUntilEvent;
                }
            }

            AudioBacklog.Chunk chunk;
            try {
                chunk = backlog.peekChunk(maxBytes, effectiveStart);
            } catch (IOException e) {
                hasAudioGap = true;
                recordGapLocked(0L, "storage_full");
                notifyNotice("读取音频缓存失败");
                break;
            }
            if (chunk == null || chunk.data.length == 0) {
                break;
            }
            byte[] frame = ProtocolCodec.encodeAudioFrame(chunk.startSample, chunk.data);
            if (!transport.sendBinary(frame)) {
                handleDisconnectLocked(connectionGen, "网络发送队列已满");
                return;
            }
            nextSendSample = chunk.endSample();
        }

        // Also flush any remaining events whose offset equals total captured samples.
        TimelineEvent tailEvent;
        while (connected && ready && (tailEvent = findNextUnsentEventLocked()) != null
                && tailEvent.sampleOffset <= nextSendSample) {
            if (!sendTimelineEventLocked(tailEvent)) {
                return;
            }
        }

        // 3. Send save once all audio is acked, all timeline events are acked,
        // and all pending edits are resolved or explicitly deferred (or immediately
        // when force-saving or retrieving an idempotent done for an already-saved lecture).
        boolean editsReadyForSave = !document.hasPendingEdits() || document.areAllPendingEditsDeferred();
        boolean readyForNormalSave = backlog.getQueuedSamples() == 0
                && pendingEvents.isEmpty()
                && editsReadyForSave;
        if (pendingSave && !saveSent && connected && ready
                && (forceSaveRequested || serverAlreadySaved || readyForNormalSave)) {
            try {
                String saveJson = ProtocolCodec.encodeSave(
                        lectureId, backlog.getTotalCapturedSamples(), forceSaveRequested);
                if (transport.sendText(saveJson)) {
                    saveSent = true;
                    statusMessage = forceSaveRequested
                            ? "正在等待电脑强制结束并保存…"
                            : "正在等待电脑完成最后校验并保存…";
                } else {
                    handleDisconnectLocked(connectionGen, "发送保存请求失败");
                }
            } catch (JSONException e) {
                notifyNotice("保存请求编码失败");
            }
        }
    }

    private boolean sendEditLocked(DocumentStore.PendingEdit edit) {
        try {
            String json = edit.toJson(lectureId);
            if (!transport.sendText(json)) {
                handleDisconnectLocked(connectionGen, "发送编辑失败");
                return false;
            }
            sentEditsThisConn.add(edit.editId);
            return true;
        } catch (JSONException e) {
            notifyNotice("编辑编码失败");
            return false;
        }
    }

    private boolean sendTimelineEventLocked(TimelineEvent ev) {
        boolean isReplay = ev.everSent;
        String json;
        try {
            switch (ev.type) {
                case "pause":
                    json = ProtocolCodec.encodePause(lectureId, ev.eventId, ev.sampleOffset, ev.reason, isReplay);
                    break;
                case "resume":
                    json = ProtocolCodec.encodeResume(lectureId, ev.eventId, ev.sampleOffset, isReplay);
                    break;
                case "audio_gap":
                    json = ProtocolCodec.encodeAudioGap(lectureId, ev.eventId, ev.sampleOffset, ev.durationMs, ev.reason);
                    break;
                default:
                    sentEventsThisConn.add(ev.eventId);
                    return true;
            }
        } catch (JSONException e) {
            notifyNotice("事件编码失败");
            return false;
        }
        if (!transport.sendText(json)) {
            handleDisconnectLocked(connectionGen, "发送事件失败");
            return false;
        }
        ev.everSent = true;
        sentEventsThisConn.add(ev.eventId);
        return true;
    }

    private void sendSyncRequestLocked() {
        if (!connected || !ready) {
            return;
        }
        try {
            transport.sendText(ProtocolCodec.encodeSyncRequest(lectureId, document.getDocVersion()));
        } catch (JSONException ignored) {
        }
    }

    private TimelineEvent findNextUnsentEventLocked() {
        TimelineEvent best = null;
        for (TimelineEvent ev : pendingEvents) {
            if (sentEventsThisConn.contains(ev.eventId)) {
                continue;
            }
            if (best == null || ev.sampleOffset < best.sampleOffset) {
                best = ev;
            }
        }
        return best;
    }

    private void markEventCompletedLocked(String eventId) {
        if (eventId == null || eventId.isEmpty()) {
            return;
        }
        sentEventsThisConn.remove(eventId);
        Iterator<TimelineEvent> it = pendingEvents.iterator();
        while (it.hasNext()) {
            if (eventId.equals(it.next().eventId)) {
                it.remove();
            }
        }
    }

    private void recordGapLocked(long durationMs, String reason) {
        pendingEvents.add(new TimelineEvent(
                nextId("gap"), "audio_gap", backlog.getTotalCapturedSamples(), reason, durationMs));
    }

    private SessionSnapshot buildSnapshotLocked() {
        long total = backlog.getTotalCapturedSamples();
        long acked = document.getAckedAudioSamples();
        long recognized = document.getRecognizedSamples();
        double queuedSec = Math.max(0L, total - acked) / (double) AudioBacklog.SAMPLE_RATE;
        long through = Math.max(recognized, processedThrough);
        double lagSec = Math.max(0L, Math.min(acked, total) - through) / (double) AudioBacklog.SAMPLE_RATE;
        boolean unsynced = hasUnsyncedDataLocked();

        SyncState syncState;
        if (serverMismatch) {
            syncState = SyncState.SERVER_MISMATCH;
        } else if (!connected && unsynced) {
            syncState = SyncState.DISCONNECTED;
        } else if (connected && (unsynced || !ready)) {
            syncState = SyncState.SYNCING;
        } else if (unsynced) {
            syncState = SyncState.PENDING;
        } else {
            syncState = SyncState.SYNCED;
        }

        boolean complete = lastSaveComplete
                && !hasAudioGap
                && failedSegments.isEmpty()
                && incompleteIssues.isEmpty();

        return new SessionSnapshot(
                sessionState,
                syncState,
                lectureId,
                boundServerUrl,
                statusMessage,
                document.getDisplayedText(),
                document.getSegments(),
                document.getDocVersion(),
                total,
                acked,
                recognized,
                queuedSec,
                lagSec,
                document.getPendingEditCount(),
                pendingEvents.size(),
                connected,
                ready,
                recordingRequested && !pausedLocally,
                syncOnlyMode,
                hasAudioGap,
                hasStorageError,
                complete,
                saveIncompletePaused,
                lastServerSaved,
                document.hasEditConflict(),
                document.getEditConflictCount(),
                Collections.unmodifiableList(new ArrayList<>(incompleteIssues)),
                Collections.unmodifiableList(new ArrayList<>(failedSegments)),
                startedAtMillis
        );
    }

    /**
     * Converts raw server issue codes (e.g. "missing_audio:0<16000", "audio_gaps:2",
     * "failed_segments:1", "edit_conflicts:1", "pending_edits:1",
     * "unprocessed_segments:2", "uncovered_audio:...") into readable Chinese text
     * without duplicates or raw codes.
     */
    public static String formatIssue(String issue) {
        if (issue == null) {
            return "";
        }
        String trimmed = issue.trim();
        if (trimmed.isEmpty()) {
            return "";
        }
        if (trimmed.startsWith("missing_audio:")) {
            String rest = trimmed.substring("missing_audio:".length());
            int lt = rest.indexOf('<');
            if (lt > 0) {
                try {
                    long acked = Long.parseLong(rest.substring(0, lt).trim());
                    long total = Long.parseLong(rest.substring(lt + 1).trim());
                    long missingSamples = total - acked;
                    if (missingSamples > 0) {
                        double sec = missingSamples / (double) AudioBacklog.SAMPLE_RATE;
                        if (sec >= 0.1) {
                            return String.format(java.util.Locale.CHINA, "尚有约 %.1f 秒音频未上传到电脑", sec);
                        }
                    }
                } catch (NumberFormatException ignored) {
                }
            }
            return "仍有部分音频未上传到电脑";
        }
        if (trimmed.startsWith("audio_gaps:")) {
            String countStr = trimmed.substring("audio_gaps:".length()).trim();
            try {
                int count = Integer.parseInt(countStr);
                if (count > 0) {
                    return "录音中断或缺失 " + count + " 处";
                }
            } catch (NumberFormatException ignored) {
            }
            return "检测到录音中断或缺失片段";
        }
        if (trimmed.startsWith("failed_segments:")) {
            String countStr = trimmed.substring("failed_segments:".length()).trim();
            try {
                int count = Integer.parseInt(countStr);
                if (count > 0) {
                    return "有 " + count + " 段校正失败（已保留原文）";
                }
            } catch (NumberFormatException ignored) {
            }
            return "部分段落校正失败（已保留原文）";
        }
        if (trimmed.startsWith("edit_conflicts:")) {
            String countStr = trimmed.substring("edit_conflicts:".length()).trim();
            try {
                int count = Integer.parseInt(countStr);
                if (count > 0) {
                    return "有 " + count + " 处修改与识别结果冲突（已标出，请核对）";
                }
            } catch (NumberFormatException ignored) {
            }
            return "部分修改与识别结果冲突（请核对文稿）";
        }
        if (trimmed.startsWith("pending_edits:")) {
            String countStr = trimmed.substring("pending_edits:".length()).trim();
            try {
                int count = Integer.parseInt(countStr);
                if (count > 0) {
                    return "仍有 " + count + " 处本地修改尚未应用";
                }
            } catch (NumberFormatException ignored) {
            }
            return "仍有本地修改尚未应用";
        }
        if (trimmed.startsWith("unprocessed_segments:")) {
            String countStr = trimmed.substring("unprocessed_segments:".length()).trim();
            try {
                int count = Integer.parseInt(countStr);
                if (count > 0) {
                    return "有 " + count + " 段音频尚未完成识别";
                }
            } catch (NumberFormatException ignored) {
            }
            return "仍有部分音频尚未完成识别";
        }
        if (trimmed.startsWith("uncovered_audio:")) {
            String rest = trimmed.substring("uncovered_audio:".length()).trim();
            int lt = rest.indexOf('<');
            if (lt > 0) {
                try {
                    long covered = Long.parseLong(rest.substring(0, lt).trim());
                    long total = Long.parseLong(rest.substring(lt + 1).trim());
                    long missingSamples = total - covered;
                    if (missingSamples > 0) {
                        double sec = missingSamples / (double) AudioBacklog.SAMPLE_RATE;
                        if (sec >= 0.1) {
                            return String.format(java.util.Locale.CHINA, "尚有约 %.1f 秒录音未完成覆盖识别", sec);
                        }
                    }
                } catch (NumberFormatException ignored) {
                }
            }
            try {
                long samples = Long.parseLong(rest);
                if (samples > 0) {
                    long seconds = 1 + (samples - 1) / AudioBacklog.SAMPLE_RATE;
                    return "仍有约 " + seconds + " 秒录音未被识别覆盖";
                }
            } catch (NumberFormatException ignored) {
            }
            return "部分录音区间尚未完成识别覆盖";
        }
        return trimmed;
    }

    public static String formatIssues(List<String> issues) {
        if (issues == null || issues.isEmpty()) {
            return "";
        }
        Set<String> parts = new LinkedHashSet<>();
        for (String issue : issues) {
            String formatted = formatIssue(issue);
            if (!formatted.isEmpty()) {
                parts.add(formatted);
            }
        }
        return String.join("；", parts);
    }

    public static String formatWarningSummary(SessionSnapshot snap) {
        if (snap == null) {
            return null;
        }
        if (snap.syncState == SyncState.SERVER_MISMATCH) {
            return "服务器已变更，旧课堂已锁定，不会自动发送到新服务器。";
        }
        boolean hasGapIssue = false;
        boolean hasFailedIssue = false;
        boolean hasMissingIssue = false;
        boolean hasConflictIssue = false;
        boolean hasPendingEditsIssue = false;
        if (snap.incompleteIssues != null) {
            for (String issue : snap.incompleteIssues) {
                if (issue == null) {
                    continue;
                }
                if (issue.startsWith("audio_gaps:")) {
                    hasGapIssue = true;
                } else if (issue.startsWith("failed_segments:")) {
                    hasFailedIssue = true;
                } else if (issue.startsWith("missing_audio:")) {
                    hasMissingIssue = true;
                } else if (issue.startsWith("edit_conflicts:")) {
                    hasConflictIssue = true;
                } else if (issue.startsWith("pending_edits:")) {
                    hasPendingEditsIssue = true;
                }
            }
        }

        Set<String> parts = new LinkedHashSet<>();
        if (snap.hasStorageError) {
            parts.add("存储空间不足，部分音频未能缓存");
        } else if (snap.hasAudioGap && !hasGapIssue) {
            parts.add("检测到录音中断或缺失片段");
        }
        if (snap.failedSegments != null && !snap.failedSegments.isEmpty() && !hasFailedIssue) {
            parts.add("有 " + snap.failedSegments.size() + " 段校正失败（已保留原文）");
        }
        if (snap.hasEditConflict && !hasConflictIssue) {
            if (snap.editConflictCount > 0) {
                parts.add("有 " + snap.editConflictCount + " 处修改与识别结果冲突（已标出，请核对）");
            } else {
                parts.add("部分修改与识别结果冲突（请核对文稿）");
            }
        }
        if (snap.incompleteIssues != null) {
            for (String issue : snap.incompleteIssues) {
                String formatted = formatIssue(issue);
                if (!formatted.isEmpty()) {
                    parts.add(formatted);
                }
            }
        }
        if (snap.saveIncompletePaused && !hasMissingIssue) {
            if (snap.queuedSeconds > 0.05) {
                parts.add(String.format(java.util.Locale.CHINA, "尚有约 %.1f 秒音频未上传", snap.queuedSeconds));
            }
            if (snap.pendingEditCount > 0 && !hasPendingEditsIssue) {
                parts.add("仍有 " + snap.pendingEditCount + " 处本地修改未同步");
            }
        }
        if (snap.sessionState == SessionState.DONE && !snap.saveComplete && parts.isEmpty()) {
            parts.add("部分内容不完整，文稿已保留，请核对");
        }
        return parts.isEmpty() ? null : String.join("；", parts);
    }

    private void notifySnapshotLocked() {
        Listener target = listener;
        if (target != null) {
            target.onSnapshotChanged(buildSnapshotLocked());
        }
    }

    private void notifyNotice(String message) {
        Listener target = listener;
        if (target != null) {
            target.onNotice(message);
        }
    }

    private String nextId(String prefix) {
        idCounter++;
        return prefix + "_" + idCounter + "_" + UUID.randomUUID().toString().substring(0, 8);
    }

    private static String generateLectureId() {
        return "lec_" + UUID.randomUUID().toString().replace("-", "").substring(0, 16);
    }

    private static String normalizeUrl(String url) {
        if (url == null) {
            return "";
        }
        String trimmed = url.trim();
        while (trimmed.endsWith("/")) {
            trimmed = trimmed.substring(0, trimmed.length() - 1);
        }
        return trimmed;
    }
}
