import Foundation

/// The user's requested operation is independent of the lifetime of a socket.
/// All entry points and callbacks are serialized on the recording queue.
final class StreamSession {
    enum Event {
        case ready
        case document(TranscriptBuffer)
        case disconnected(String)
        case paused(String, confirmed: Bool)
        case syncCompleted
        case audioGap(AudioGapRecord)
        case done(saved: Bool, complete: Bool, issues: [String], gaps: [AudioGapRecord], failedSegments: [String])
    }
    typealias Factory = (@escaping (SocketEvent) -> Void) -> StreamSocket

    private enum Goal { case capture, pause, syncOnly, save, closed }
    private enum Link { case offline, opening, writable, syncing, draining, paused, saving }

    static let maxUnackedSamples: UInt64 = 16_000 * 8

    let lectureID: String
    private let factory: Factory
    private let emit: (Event) -> Void
    private let now: () -> TimeInterval
    private let backlog: PCMBacklog
    private var socket: StreamSocket?
    private var connectionID = 0
    private var goal = Goal.closed
    private var link = Link.offline

    private(set) var transcript = TranscriptBuffer()
    private(set) var serverAckedSamples: UInt64 = 0
    private(set) var recognizedSamples: UInt64 = 0
    // Live processing can advance past a failed correction. It must never
    // acknowledge an upload or turn an incomplete save into a complete one.
    private var processedSamples: UInt64 = 0
    private var uploadCursorSample: UInt64 = 0
    private var inFlightAudioBytes = 0
    private var inFlightChunkEndSample: UInt64 = 0
    private var hasConnectedOnce = false

    private var pendingEvents: [TimelineEvent] = []
    private var completedEventIDs: Set<String> = []
    private var sentEditIDsInCurrentConn: Set<String> = []
    private var retryEditAt: [String: TimeInterval] = [:]
    private var deferredEditIDs: Set<String> = []
    private var awaitingEventAckID: String?
    private var awaitingSyncSnapshot = false
    private(set) var localGaps: [AudioGapRecord] = []
    private var eventSeq = 0
    private var editSeq = 0

    private var retryAt: TimeInterval?
    private var retryDelay: TimeInterval = 1
    private var expires: TimeInterval?
    private var nextPing: TimeInterval = 0
    private var pongBy: TimeInterval?
    private var pauseReason = "已暂停"
    private var lastPauseReason = "manual"
    private var syncOnlyOnNextConnect = false
    private var forceSaveOnCommit = false
    private var lastSaveWasForced = false

    var queuedBytes: Int { backlog.count }
    var totalCapturedSamples: UInt64 { backlog.totalCapturedSamples }
    var pendingEditCount: Int { transcript.pendingEditCount }
    var hasAudioGap: Bool { !localGaps.isEmpty }
    var hasPendingSync: Bool {
        !transcript.pendingEdits.isEmpty || backlog.count > 0 || !pendingEvents.isEmpty
    }
    var isConnected: Bool {
        link == .writable || link == .syncing || link == .draining || link == .paused || link == .saving
    }
    var syncState: SyncState {
        if hasPendingSync {
            return isConnected ? .syncing : .pendingSync
        }
        return isConnected ? .synced : .offline
    }
    /// End-to-end delay includes audio still waiting for an upload ACK.
    var recognitionLag: Int { lagSeconds(through: totalCapturedSamples) }

    /// The recording screen already shows unacknowledged audio separately.
    var serverRecognitionLag: Int { lagSeconds(through: min(serverAckedSamples, totalCapturedSamples)) }

    private func lagSeconds(through end: UInt64) -> Int {
        let cursor = max(recognizedSamples, processedSamples)
        guard end > cursor, cursor > 0 || (isConnected && serverAckedSamples > 0) else { return 0 }
        return Int((end - cursor) / 16_000)
    }

    // While speech is flowing, v2 sends draft patches instead of progress
    // packets. Inspect just the accepted changes, not the whole transcript.
    private func trackSpeechProgress(_ segments: [DocSegment]) {
        for segment in segments where segment.kind == .speech && segment.sample_end > segment.sample_start {
            processedSamples = max(processedSamples, min(segment.sample_end, totalCapturedSamples))
        }
    }

    init(lectureID: String = LectureID.generate(),
         now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
         backlog: PCMBacklog = PCMBacklog(),
         factory: @escaping Factory,
         emit: @escaping (Event) -> Void) {
        self.lectureID = lectureID
        self.now = now
        self.backlog = backlog
        self.factory = factory
        self.emit = emit
    }

    func start(syncOnly: Bool = false) {
        guard goal == .closed else { return }
        goal = syncOnly ? .syncOnly : .capture
        syncOnlyOnNextConnect = syncOnly
        connect()
    }

    func append(_ pcm: Data) {
        guard goal == .capture, !pcm.isEmpty else { return }
        do {
            try backlog.append(pcm)
        } catch {
            suspend("暂存录音失败，请检查剩余空间后继续")
            recordAudioGap(durationMs: 0, reason: "storage_full")
            return
        }
        pump()
    }

    func pause(reason: String = "已暂停", wireReason: String = "manual") {
        guard goal == .capture else { return }
        goal = .pause
        pauseReason = reason
        lastPauseReason = wireReason
        let pauseEvent = makeEvent(kind: .pause, reason: wireReason, durationMs: nil, replay: !isConnected)
        pendingEvents.append(pauseEvent)
        if isConnected {
            pump()
        } else {
            suspend(reason + "，联网后可继续或保存")
        }
    }

    func resume() {
        guard goal == .pause || goal == .syncOnly else { return }
        goal = .capture
        syncOnlyOnNextConnect = false
        let resumeEvent = makeEvent(kind: .resume, reason: nil, durationMs: nil, replay: !isConnected)
        pendingEvents.append(resumeEvent)
        switch link {
        case .paused, .syncing, .draining, .writable:
            link = .writable
            expires = nil
            nextPing = now() + 10
            emit(.ready)
            pump()
        case .offline:
            connect()
        case .opening, .saving:
            break
        }
    }

    func flushOfflineWhilePaused() {
        guard goal == .pause || goal == .syncOnly, hasPendingSync || transcript.needsResync else { return }
        goal = .syncOnly
        syncOnlyOnNextConnect = true
        if link == .offline {
            connect()
        }
    }

    func save(force: Bool = false) {
        guard goal == .pause || goal == .syncOnly else { return }
        goal = .save
        forceSaveOnCommit = force
        lastSaveWasForced = force
        syncOnlyOnNextConnect = true
        switch link {
        case .paused, .syncing, .draining:
            pump()
        case .offline:
            connect()
        case .opening, .writable, .saving:
            break
        }
    }

    @discardableResult
    func commitEdit(baseVersion: Int, original: String, edited: String) -> PendingEdit? {
        let ops = DiffEngine.diff(original: original, edited: edited)
        guard !ops.isEmpty else { return nil }
        editSeq += 1
        let edit = PendingEdit(
            edit_id: "\(lectureID)_e\(editSeq)_\(UUID().uuidString.prefix(6).lowercased())",
            base_version: baseVersion,
            ops: ops
        )
        transcript.enqueueEdit(edit)
        emit(.document(transcript))
        if isConnected {
            sendEditIfNeeded(edit)
        }
        return edit
    }

    @discardableResult
    func recordAudioGap(durationMs: Int, reason: String) -> AudioGapRecord {
        let event = makeEvent(kind: .audio_gap, reason: reason, durationMs: max(0, durationMs), replay: !isConnected)
        pendingEvents.append(event)
        let record = AudioGapRecord(event_id: event.event_id,
                                    sample_offset: event.sample_offset,
                                    duration_ms: event.duration_ms ?? 0,
                                    reason: reason)
        localGaps.append(record)
        emit(.audioGap(record))
        if isConnected { pump() }
        return record
    }

    func requestSync() {
        guard isConnected, !awaitingSyncSnapshot else { return }
        awaitingSyncSnapshot = true
        socket?.send(.syncRequest(lectureID: lectureID, lastDocVersion: transcript.docVersion))
    }

    func close() {
        goal = .closed
        forceSaveOnCommit = false
        lastSaveWasForced = false
        deferredEditIDs.removeAll()
        disconnect()
        backlog.clear()
    }

    func tick() {
        let time = now()
        if let retryAt, time >= retryAt { connect(); return }
        guard socket != nil else { return }
        if let expires, time >= expires { lost("服务器响应超时"); return }
        if let pongBy, time >= pongBy { lost("连接心跳超时"); return }
        for (id, deadline) in retryEditAt where time >= deadline && link != .saving {
            retryEditAt.removeValue(forKey: id)
            guard let edit = transcript.pendingEdits.first(where: { $0.edit_id == id }) else { continue }
            sentEditIDsInCurrentConn.remove(id)
            sendEditIfNeeded(edit)
        }
        guard link == .writable || link == .paused, pongBy == nil, time >= nextPing else { return }
        pongBy = time + 10
        socket?.ping()
    }

    // MARK: - Connection Lifecycle

    private func connect() {
        disconnect()
        let id = connectionID
        link = .opening
        expires = now() + 20
        socket = factory { [weak self] event in
            guard let self, self.connectionID == id else { return }
            self.handle(event)
        }
        let start = ClientMessage.start(
            lectureID: lectureID,
            lastDocVersion: transcript.docVersion,
            clientAudioSamples: backlog.totalCapturedSamples,
            syncOnly: syncOnlyOnNextConnect || goal == .syncOnly || goal == .save
        )
        socket?.open(start)
    }

    private func disconnect() {
        connectionID += 1
        socket?.close()
        socket = nil
        link = .offline
        retryAt = nil
        expires = nil
        pongBy = nil
        inFlightAudioBytes = 0
        inFlightChunkEndSample = 0
        awaitingEventAckID = nil
        awaitingSyncSnapshot = false
        sentEditIDsInCurrentConn.removeAll()
        retryEditAt.removeAll()
        uploadCursorSample = serverAckedSamples
    }

    private func suspend(_ reason: String) {
        disconnect()
        // Any pending pause event sent after reconnect should be marked as replay.
        for idx in pendingEvents.indices { pendingEvents[idx].replay = true }
        goal = .pause
        emit(.paused(reason, confirmed: false))
    }

    private func lost(_ reason: String) {
        for idx in pendingEvents.indices { pendingEvents[idx].replay = true }
        switch goal {
        case .capture:
            disconnect()
            retryAt = now() + retryDelay
            retryDelay = min(15, retryDelay * 2)
            emit(.disconnected(reason))
        case .pause, .syncOnly, .save:
            if hasPendingSync || transcript.needsResync || goal == .save {
                disconnect()
                retryAt = now() + retryDelay
                retryDelay = min(15, retryDelay * 2)
                emit(.disconnected(reason))
            } else {
                suspend("已暂停，连接已断开，联网后可继续或保存")
            }
        case .closed:
            break
        }
    }

    // MARK: - Priority Upload Pump

    private func pump() {
        guard isConnected else { return }

        if transcript.needsResync && !awaitingSyncSnapshot {
            requestSync()
        }

        // Priority 1: send ALL pending edits first on every connect/reconnect.
        for edit in transcript.pendingEdits {
            sendEditIfNeeded(edit)
        }

        // Explicit force-save must never trap the user waiting on stuck backlog/events/edits.
        if goal == .save && forceSaveOnCommit && link != .saving && inFlightAudioBytes == 0 {
            commitSave()
            return
        }

        // Priority 2: replay queued timeline events and ASR2 audio chunks in strict sample-offset order.
        if awaitingEventAckID != nil {
            return
        }

        let nextEvent = pendingEvents.first
        if let event = nextEvent, event.sample_offset <= uploadCursorSample {
            // Wait for any in-flight audio write and server durable ack up to event.sample_offset.
            guard inFlightAudioBytes == 0 else { return }
            if event.sample_offset > serverAckedSamples && backlog.count > 0 {
                return
            }
            sendTimelineEvent(event)
            return
        }

        // Upload next ASR2 chunk if no boundary event sits at or before uploadCursorSample.
        if inFlightAudioBytes == 0 && backlog.count > 0 {
            let unackedInFlight = uploadCursorSample >= serverAckedSamples
                ? uploadCursorSample - serverAckedSamples
                : 0
            if unackedInFlight < Self.maxUnackedSamples {
                var maxBytes = PCMBacklog.bytesPerSecond
                if let event = nextEvent, event.sample_offset > uploadCursorSample {
                    let deltaSamples = event.sample_offset - uploadCursorSample
                    if deltaSamples < UInt64(PCMBacklog.bytesPerSecond / 2) {
                        maxBytes = Int(deltaSamples * 2)
                    }
                }
                if maxBytes >= 2 {
                    do {
                        if let chunk = try backlog.peekChunk(maxBytes: maxBytes, fromSample: uploadCursorSample) {
                            let frame = ASR2Frame.encode(startSample: chunk.startSample, pcm: chunk.data)
                            inFlightAudioBytes = chunk.data.count
                            inFlightChunkEndSample = chunk.startSample + UInt64(chunk.data.count / MemoryLayout<Int16>.size)
                            expires = now() + 15
                            socket?.sendAudio(frame)
                            return
                        }
                    } catch {
                        // Recording a gap pumps the queue while connected. Disconnect
                        // first so a failed read cannot recursively retry itself.
                        suspend("无法读取暂存录音，请重试")
                        recordAudioGap(durationMs: 0, reason: "storage_full")
                        return
                    }
                }
            }
            return
        }

        // Priority 3: once audio & events & edits are drained, complete pause / syncOnly / save.
        guard inFlightAudioBytes == 0, pendingEvents.isEmpty, backlog.count == 0 else { return }

        switch goal {
        case .save:
            let allRemainingEditsDeferred = transcript.pendingEdits.allSatisfy { deferredEditIDs.contains($0.edit_id) }
            if link != .saving && allRemainingEditsDeferred {
                commitSave()
            }
        case .syncOnly:
            if transcript.pendingEdits.isEmpty && !transcript.needsResync && !awaitingSyncSnapshot {
                goal = .pause
                disconnect()
                emit(.syncCompleted)
            }
        case .pause:
            if link == .draining { return }
            if link == .writable {
                link = .paused
                expires = nil
                emit(.paused(pauseReason, confirmed: true))
            }
        case .capture, .closed:
            break
        }
    }

    private func sendEditIfNeeded(_ edit: PendingEdit) {
        guard !sentEditIDsInCurrentConn.contains(edit.edit_id) else { return }
        sentEditIDsInCurrentConn.insert(edit.edit_id)
        socket?.send(.edit(lectureID: lectureID, pending: edit))
    }

    private func sendTimelineEvent(_ event: TimelineEvent) {
        awaitingEventAckID = event.event_id
        switch event.kind {
        case .pause:
            if goal == .pause && pendingEvents.count == 1 {
                link = .draining
                pongBy = nil
                expires = now() + 120
            }
            socket?.send(.pause(lectureID: lectureID,
                               eventID: event.event_id,
                               sampleOffset: event.sample_offset,
                               reason: event.reason ?? lastPauseReason,
                               replay: event.replay))
        case .resume:
            socket?.send(.resume(lectureID: lectureID,
                                eventID: event.event_id,
                                sampleOffset: event.sample_offset,
                                replay: event.replay))
        case .audio_gap:
            socket?.send(.audioGap(lectureID: lectureID,
                                  eventID: event.event_id,
                                  sampleOffset: event.sample_offset,
                                  durationMs: event.duration_ms ?? 0,
                                  reason: event.reason ?? "interrupted"))
        }
    }

    private func commitSave() {
        let force = forceSaveOnCommit
        forceSaveOnCommit = false
        lastSaveWasForced = force
        link = .saving
        pongBy = nil
        expires = now() + 30
        socket?.send(.save(lectureID: lectureID, finalAudioSamples: backlog.totalCapturedSamples, force: force))
    }

    // MARK: - Socket Event Handling

    private func handle(_ event: SocketEvent) {
        switch event {
        case .failed(let reason):
            lost(reason)
        case .rejected(let reason):
            suspend(reason)
        case .sent:
            guard inFlightAudioBytes > 0 else { return }
            // Advance ONLY the upload cursor without double-advancing if audio_ack arrived first.
            uploadCursorSample = max(uploadCursorSample, inFlightChunkEndSample)
            inFlightAudioBytes = 0
            inFlightChunkEndSample = 0
            if link == .writable || link == .syncing {
                expires = nil
            }
            pump()
        case .pong:
            pongBy = nil
            nextPing = now() + 10
        case .received(let packet):
            receive(packet)
        }
    }

    private func receive(_ packet: ServerMessage) {
        // recognized_samples is the continuous prefix. An early failed
        // segment can keep it at zero even after later audio is processed.
        applyAudioProgress(acked: packet.acked_audio_samples,
                           recognized: packet.recognized_samples)
        if let processed = packet.processed_samples {
            processedSamples = max(processedSamples, min(processed, totalCapturedSamples))
        }

        switch packet.type {
        case "ready":
            handleReady(packet)
        case "audio_ack":
            pump()
        case "progress":
            break
        case "doc_snapshot":
            handleDocSnapshot(packet)
        case "doc_patch":
            handleDocPatch(packet)
        case "edit_ack":
            handleEditAck(packet)
        case "event_ack":
            handleEventAck(packet)
        case "paused":
            handlePaused(packet)
        case "done":
            handleDone(packet)
        case "text":
            // Legacy v1 compatibility path.
            transcript.receive(packet)
            emit(.document(transcript))
        case "error":
            suspend(packet.message ?? "转录服务拒绝了请求")
        default:
            break
        }
    }

    private func applyAudioProgress(acked: UInt64?, recognized: UInt64?) {
        if let acked {
            if acked > serverAckedSamples {
                serverAckedSamples = acked
            }
            backlog.ackUpTo(samples: serverAckedSamples)
            if uploadCursorSample < serverAckedSamples {
                uploadCursorSample = serverAckedSamples
            }
        }
        if let recognized, recognized > recognizedSamples {
            recognizedSamples = recognized
        }
    }

    private func handleReady(_ packet: ServerMessage) {
        guard link == .opening else { return }
        hasConnectedOnce = true
        retryDelay = 1
        expires = nil
        nextPing = now() + 10
        awaitingEventAckID = nil
        awaitingSyncSnapshot = false
        sentEditIDsInCurrentConn.removeAll()
        uploadCursorSample = max(serverAckedSamples, backlog.baseSampleOffset)

        if let completed = packet.completed_event_ids, !completed.isEmpty {
            let doneSet = Set(completed)
            completedEventIDs.formUnion(doneSet)
            pendingEvents.removeAll { doneSet.contains($0.event_id) }
        }

        let appliedIDs = packet.applied_edit_ids ?? []
        if let snapshot = packet.snapshot {
            applyAudioProgress(acked: snapshot.acked_audio_samples, recognized: snapshot.recognized_samples)
            trackSpeechProgress(snapshot.segments)
            let mergedAcked = Array(Set(appliedIDs + (snapshot.acked_edit_ids ?? [])))
            transcript.applySnapshot(docVersion: snapshot.doc_version,
                                     segments: snapshot.segments,
                                     ackedEditIDs: mergedAcked)
            deferredEditIDs.subtract(mergedAcked)
            emit(.document(transcript))
        } else if !appliedIDs.isEmpty {
            transcript.markAppliedEdits(appliedIDs)
            deferredEditIDs.subtract(appliedIDs)
            emit(.document(transcript))
        }

        // If server reports a newer doc_version without sending snapshot, request resync.
        if packet.snapshot == nil, let dv = packet.doc_version, dv > transcript.docVersion {
            transcript.applyPatch(baseVersion: dv, docVersion: dv, replaceFrom: 0, deleteCount: 0, segments: [])
        }

        if goal == .save && packet.state == "saved" {
            link = .syncing
            commitSave()
            return
        }

        if goal == .syncOnly || goal == .save {
            link = .syncing
            expires = now() + 60
        } else if goal == .pause {
            link = pendingEvents.isEmpty && backlog.count == 0 ? .paused : .draining
        } else {
            link = .writable
            emit(.ready)
        }
        pump()
    }

    private func handleDocSnapshot(_ packet: ServerMessage) {
        let ackedIDs = packet.acked_edit_ids ?? []
        let segments = packet.segments ?? packet.snapshot?.segments ?? []
        let dv = packet.doc_version ?? packet.snapshot?.doc_version ?? transcript.docVersion
        let mergedAcked = Array(Set(ackedIDs + (packet.snapshot?.acked_edit_ids ?? [])))
        awaitingSyncSnapshot = false
        transcript.applySnapshot(docVersion: dv, segments: segments, ackedEditIDs: mergedAcked)
        trackSpeechProgress(segments)
        deferredEditIDs.subtract(mergedAcked)
        emit(.document(transcript))
        pump()
    }

    private func handleDocPatch(_ packet: ServerMessage) {
        let baseVersion = packet.base_version ?? transcript.docVersion
        let docVersion = packet.doc_version ?? baseVersion
        let fromIndex = packet.replace_from_index ?? 0
        let deleteCount = packet.replace_delete_count ?? 0
        let segments = packet.segments ?? []
        let ackedIDs = packet.acked_edit_ids ?? []

        let previousVersion = transcript.docVersion
        let applied = transcript.applyPatch(
            baseVersion: baseVersion,
            docVersion: docVersion,
            replaceFrom: fromIndex,
            deleteCount: deleteCount,
            segments: segments,
            ackedEditIDs: ackedIDs
        )
        deferredEditIDs.subtract(ackedIDs)
        if applied {
            if baseVersion == previousVersion { trackSpeechProgress(segments) }
            emit(.document(transcript))
        } else {
            requestSync()
        }
        pump()
    }

    private func handleEditAck(_ packet: ServerMessage) {
        guard let editID = packet.edit_id, let status = packet.status else { return }
        retryEditAt.removeValue(forKey: editID)
        switch status {
        case "deferred":
            deferredEditIDs.insert(editID)
        case "persist_failed":
            deferredEditIDs.remove(editID)
            guard transcript.pendingEdits.contains(where: { $0.edit_id == editID }) else { return }
            // The server rolled back this edit. Reuse its id on the live socket,
            // but let a user waiting for a failed save or sync retry explicitly.
            if (goal == .save || goal == .syncOnly) && !forceSaveOnCommit && link != .saving {
                suspend("服务器未能保存修改，已保留在本机，请稍后重试")
                return
            }
            if link != .saving { retryEditAt[editID] = now() + 5 }
        case "applied", "duplicate", "conflict_kept_user", "conflict":
            deferredEditIDs.remove(editID)
        default:
            break
        }
        transcript.applyEditAck(editID: editID, status: status)
        emit(.document(transcript))
        pump()
    }

    private func handleEventAck(_ packet: ServerMessage) {
        if let eventID = packet.event_id {
            completedEventIDs.insert(eventID)
            pendingEvents.removeAll { $0.event_id == eventID }
            if awaitingEventAckID == eventID {
                awaitingEventAckID = nil
            }
        }
        pump()
    }

    private func handlePaused(_ packet: ServerMessage) {
        if let eventID = packet.event_id {
            completedEventIDs.insert(eventID)
            pendingEvents.removeAll { $0.event_id == eventID }
            if awaitingEventAckID == eventID {
                awaitingEventAckID = nil
            }
        }
        let ackedIDs = packet.acked_edit_ids ?? []
        if let segments = packet.segments, let dv = packet.doc_version {
            transcript.applySnapshot(docVersion: dv, segments: segments, ackedEditIDs: ackedIDs)
            trackSpeechProgress(segments)
            deferredEditIDs.subtract(ackedIDs)
            emit(.document(transcript))
        } else if !ackedIDs.isEmpty {
            transcript.markAppliedEdits(ackedIDs)
            deferredEditIDs.subtract(ackedIDs)
            emit(.document(transcript))
        }

        if goal == .pause && pendingEvents.isEmpty && backlog.count == 0 {
            expires = nil
            link = .paused
            emit(.paused(pauseReason, confirmed: true))
        } else {
            pump()
        }
    }

    private func handleDone(_ packet: ServerMessage) {
        let ackedIDs = packet.acked_edit_ids ?? []
        if let segments = packet.segments, let dv = packet.doc_version {
            transcript.applySnapshot(docVersion: dv, segments: segments, ackedEditIDs: ackedIDs)
            deferredEditIDs.subtract(ackedIDs)
            emit(.document(transcript))
        } else if !ackedIDs.isEmpty {
            transcript.markAppliedEdits(ackedIDs)
            deferredEditIDs.subtract(ackedIDs)
            emit(.document(transcript))
        }

        let serverComplete = packet.complete ?? false
        let rawIssues = packet.issues ?? []
        let serverGaps = packet.gaps ?? []
        let failedSegments = packet.failed_segments ?? []
        var mergedGaps = localGaps
        for gap in serverGaps where !mergedGaps.contains(where: { $0.event_id == gap.event_id && !gap.event_id.isEmpty }) {
            mergedGaps.append(gap)
        }

        let serverSaved = packet.saved ?? !rawIssues.contains(where: { $0.hasPrefix("missing_audio") })
        let hasUnresolvedNonDeferredEdits = transcript.pendingEdits.contains { !deferredEditIDs.contains($0.edit_id) }
        let hasRecoverableLocalData = backlog.count > 0 || hasUnresolvedNonDeferredEdits

        var issues = Self.formatIssues(
            rawIssues: rawIssues,
            gapCount: mergedGaps.count,
            failedSegmentCount: failedSegments.count,
            pendingEditCount: transcript.pendingEdits.count,
            hasBacklog: backlog.count > 0,
            editConflictCount: transcript.editConflictCount
        )

        let fullyComplete = serverSaved &&
            serverComplete &&
            serverGaps.isEmpty &&
            failedSegments.isEmpty &&
            localGaps.isEmpty &&
            transcript.pendingEdits.isEmpty &&
            !transcript.hasEditConflict &&
            backlog.count == 0 &&
            issues.isEmpty

        if fullyComplete {
            close()
            emit(.done(saved: true, complete: true, issues: [], gaps: [], failedSegments: []))
        } else if serverSaved && (!hasRecoverableLocalData || lastSaveWasForced) {
            // Server already persisted WAV+TXT and closed the lecture. Never trap user in .paused!
            if issues.isEmpty {
                issues.append("部分内容可能不完整")
            }
            close()
            emit(.done(saved: true, complete: false, issues: issues, gaps: mergedGaps, failedSegments: failedSegments))
        } else {
            // Recoverable unsynced state or server refused save (e.g. missing_audio).
            goal = .pause
            link = .paused
            expires = nil
            if issues.isEmpty {
                issues.append("保存尚未确认完成，请重试或强制保存")
            }
            emit(.done(saved: false, complete: false, issues: issues, gaps: mergedGaps, failedSegments: failedSegments))
        }
    }

    static func formatIssues(rawIssues: [String],
                             gapCount: Int,
                             failedSegmentCount: Int,
                             pendingEditCount: Int,
                             hasBacklog: Bool,
                             editConflictCount: Int = 0) -> [String] {
        var result: [String] = []
        var sawGap = false
        var sawFailed = false
        var sawMissingAudio = false
        var sawConflict = false
        var sawPendingEdit = false

        func appendUnique(_ text: String) {
            if !text.isEmpty && !result.contains(text) {
                result.append(text)
            }
        }

        for raw in rawIssues {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            if trimmed.hasPrefix("audio_gaps:") {
                sawGap = true
                let suffix = trimmed.dropFirst("audio_gaps:".count)
                let count = max(Int(suffix) ?? 0, gapCount)
                appendUnique(count > 0 ? "录音存在 \(count) 处中断或缺口" : "录音存在中断或缺口")
            } else if trimmed.hasPrefix("failed_segments:") {
                sawFailed = true
                let suffix = trimmed.dropFirst("failed_segments:".count)
                let count = max(Int(suffix) ?? 0, failedSegmentCount)
                appendUnique(count > 0 ? "有 \(count) 段文稿校正失败" : "部分文稿校正失败")
            } else if trimmed.hasPrefix("edit_conflicts:") {
                sawConflict = true
                let suffix = trimmed.dropFirst("edit_conflicts:".count)
                let count = max(Int(suffix) ?? 0, editConflictCount)
                appendUnique(count > 0 ? "有 \(count) 处修改冲突，请核对文稿" : "存在修改冲突，请核对文稿")
            } else if trimmed.hasPrefix("pending_edits:") {
                sawPendingEdit = true
                let suffix = trimmed.dropFirst("pending_edits:".count)
                let count = max(Int(suffix) ?? 0, pendingEditCount)
                appendUnique(count > 0 ? "仍有 \(count) 处修改未同步确认" : "仍有修改未同步确认")
            } else if trimmed.hasPrefix("unprocessed_segments:") {
                let suffix = trimmed.dropFirst("unprocessed_segments:".count)
                let count = Int(suffix) ?? 0
                appendUnique(count > 0 ? "有 \(count) 段录音尚未完成处理" : "有部分录音尚未完成处理")
            } else if trimmed.hasPrefix("uncovered_audio:") {
                sawMissingAudio = true
                let rangePart = String(trimmed.dropFirst("uncovered_audio:".count))
                let pieces = rangePart.split(separator: "<", maxSplits: 1)
                if pieces.count == 2,
                   let start = Double(pieces[0]),
                   let end = Double(pieces[1]),
                   start >= 0, end > start, end <= Double(1 << 40) {
                    let missingSec = Int(((end - start) / 16_000.0).rounded(.up))
                    appendUnique("仍有约 \(max(1, missingSec)) 秒录音未被识别覆盖")
                } else if let samples = Double(rangePart), samples > 0, samples <= Double(1 << 40) {
                    let missingSec = Int((samples / 16_000.0).rounded(.up))
                    appendUnique("仍有约 \(max(1, missingSec)) 秒录音未被识别覆盖")
                } else {
                    appendUnique("有部分录音未被识别覆盖")
                }
            } else if trimmed.hasPrefix("missing_audio:") {
                sawMissingAudio = true
                let rangePart = String(trimmed.dropFirst("missing_audio:".count))
                let pieces = rangePart.split(separator: "<", maxSplits: 1)
                if pieces.count == 2,
                   let acked = Double(pieces[0]),
                   let expected = Double(pieces[1]),
                   acked >= 0, expected > acked, expected <= Double(1 << 40) {
                    let missingSec = Int(((expected - acked) / 16_000.0).rounded(.up))
                    appendUnique("服务器缺少约 \(max(1, missingSec)) 秒录音未收到")
                } else {
                    appendUnique("服务器尚有部分录音未收到")
                }
            } else {
                if trimmed.contains("缺口") || trimmed.contains("中断") || trimmed.contains("gap") {
                    sawGap = true
                }
                if trimmed.contains("校正失败") || trimmed.contains("失败") {
                    sawFailed = true
                }
                if trimmed.contains("missing_audio") || trimmed.contains("未收到") || trimmed.contains("未被识别覆盖") {
                    sawMissingAudio = true
                }
                if trimmed.contains("冲突") || trimmed.contains("conflict") {
                    sawConflict = true
                }
                if trimmed.contains("修改未同步") || trimmed.contains("pending_edits") {
                    sawPendingEdit = true
                }
                appendUnique(trimmed)
            }
        }

        if gapCount > 0 && !sawGap {
            appendUnique("录音存在 \(gapCount) 处中断或缺口")
        }
        if failedSegmentCount > 0 && !sawFailed {
            appendUnique("有 \(failedSegmentCount) 段文稿校正失败")
        }
        if editConflictCount > 0 && !sawConflict {
            appendUnique("有 \(editConflictCount) 处修改冲突，请核对文稿")
        }
        if pendingEditCount > 0 && !sawPendingEdit {
            appendUnique("仍有 \(pendingEditCount) 处修改未同步确认")
        }
        if hasBacklog && !sawMissingAudio {
            appendUnique("仍有未确认的本地录音缓存")
        }
        return result
    }

    private func makeEvent(kind: TimelineEvent.Kind, reason: String?, durationMs: Int?, replay: Bool) -> TimelineEvent {
        eventSeq += 1
        return TimelineEvent(
            kind: kind,
            event_id: "\(lectureID)_\(kind.rawValue)_\(eventSeq)",
            sample_offset: backlog.totalCapturedSamples,
            reason: reason,
            duration_ms: durationMs,
            replay: replay || hasConnectedOnce && !isConnected
        )
    }
}
