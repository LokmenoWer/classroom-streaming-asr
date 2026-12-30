import XCTest
@testable import ClassroomASR

final class FakeSocket: StreamSocket {
    let emit: (SocketEvent) -> Void
    var messages = [ClientMessage]()
    var frames = [Data]()
    var actions = [String]()
    var closed = false

    var decodedFrames: [(startSample: UInt64, pcm: Data)] {
        frames.compactMap { ASR2Frame.decode($0) }
    }

    init(_ emit: @escaping (SocketEvent) -> Void) { self.emit = emit }

    func open(_ start: ClientMessage) {
        messages.append(start)
        actions.append("start")
    }

    func send(_ message: ClientMessage) {
        messages.append(message)
        actions.append(message.type)
    }

    func sendAudio(_ frame: Data) {
        frames.append(frame)
        actions.append("audio")
    }

    func ping() { actions.append("ping") }
    func close() { closed = true; actions.append("close") }

    func receiveReady(acked: UInt64 = 0,
                      recognized: UInt64 = 0,
                      docVersion: Int = 0,
                      appliedEditIDs: [String] = [],
                      completedEventIDs: [String] = [],
                      segments: [DocSegment]? = nil,
                      state: String? = nil) {
        let snap = segments.map {
            DocSnapshotPayload(doc_version: docVersion, segments: $0,
                               acked_audio_samples: acked, recognized_samples: recognized)
        }
        emit(.received(ServerMessage(
            type: "ready",
            protocol_version: 2,
            acked_audio_samples: acked,
            recognized_samples: recognized,
            doc_version: docVersion,
            snapshot: snap,
            applied_edit_ids: appliedEditIDs,
            completed_event_ids: completedEventIDs,
            state: state
        )))
    }

    func receiveEditAck(editID: String, status: String) {
        emit(.received(ServerMessage(
            type: "edit_ack",
            protocol_version: 2,
            edit_id: editID,
            status: status
        )))
    }

    func receiveAudioAck(acked: UInt64, recognized: UInt64 = 0) {
        emit(.received(ServerMessage(
            type: "audio_ack",
            protocol_version: 2,
            acked_audio_samples: acked,
            recognized_samples: recognized
        )))
    }

    func receiveEventAck(eventID: String, eventType: String = "event") {
        emit(.received(ServerMessage(
            type: "event_ack",
            protocol_version: 2,
            status: "ok",
            event_id: eventID,
            event_type: eventType
        )))
    }

    func receivePaused(eventID: String? = nil,
                       docVersion: Int? = nil,
                       acked: UInt64? = nil,
                       ackedEditIDs: [String]? = nil,
                       segments: [DocSegment]? = nil) {
        emit(.received(ServerMessage(
            type: "paused",
            protocol_version: 2,
            acked_audio_samples: acked,
            doc_version: docVersion,
            segments: segments,
            acked_edit_ids: ackedEditIDs,
            event_id: eventID
        )))
    }

    func receiveDone(saved: Bool? = nil,
                     complete: Bool = true,
                     issues: [String] = [],
                     gaps: [AudioGapRecord] = [],
                     failedSegments: [String] = [],
                     acked: UInt64? = nil,
                     ackedEditIDs: [String]? = nil,
                     segments: [DocSegment]? = nil,
                     docVersion: Int? = nil) {
        emit(.received(ServerMessage(
            type: "done",
            protocol_version: 2,
            acked_audio_samples: acked,
            doc_version: docVersion,
            segments: segments,
            acked_edit_ids: ackedEditIDs,
            saved: saved,
            complete: complete,
            issues: issues,
            gaps: gaps,
            failed_segments: failedSegments
        )))
    }
}

private final class Fixture {
    var time: TimeInterval = 0
    var sockets = [FakeSocket]()
    var current: FakeSocket { sockets.last! }
    var events = [StreamSession.Event]()
    lazy var stream = StreamSession(lectureID: "lec_test01",
                                    now: { [unowned self] in self.time },
                                    factory: { [unowned self] callback in
        let socket = FakeSocket(callback)
        self.sockets.append(socket)
        return socket
    }, emit: { [unowned self] in self.events.append($0) })

    init() {
        stream.start()
        current.receiveReady()
    }

    func advance(_ seconds: TimeInterval) {
        time += seconds
        stream.tick()
    }
}

final class StreamSessionTests: XCTestCase {
    func testASR2FrameEncodeDecodeRoundTrip() {
        let pcm = Data([1, 2, 3, 4, 5, 6])
        let encoded = ASR2Frame.encode(startSample: 0x0102_0304_0506_0708, pcm: pcm)
        XCTAssertEqual(encoded.count, 12 + pcm.count)
        XCTAssertEqual(Data(encoded.prefix(4)), Data("ASR2".utf8))
        let decoded = ASR2Frame.decode(encoded)
        XCTAssertEqual(decoded?.startSample, 0x0102_0304_0506_0708)
        XCTAssertEqual(decoded?.pcm, pcm)
    }

    func testBacklogConsumedOnlyOnAudioAckNotOnSent() {
        let f = Fixture()
        let pcm = Data(repeating: 7, count: 32_000) // 16,000 samples
        f.stream.append(pcm)
        XCTAssertEqual(f.current.decodedFrames.count, 1)
        XCTAssertEqual(f.current.decodedFrames[0].startSample, 0)

        // TCP .sent must NOT consume PCMBacklog!
        f.current.emit(.sent)
        XCTAssertEqual(f.stream.queuedBytes, 32_000)

        // Drop before server sends audio_ack -> reconnect must resend from sample 0.
        f.current.emit(.failed("offline"))
        f.advance(1)
        XCTAssertEqual(f.current.messages.first?.lecture_id, "lec_test01")
        f.current.receiveReady(acked: 0)
        XCTAssertEqual(f.current.decodedFrames.count, 1)
        XCTAssertEqual(f.current.decodedFrames[0].startSample, 0)
        XCTAssertEqual(f.current.decodedFrames[0].pcm, pcm)

        // Only server audio_ack consumes the backlog.
        f.current.receiveAudioAck(acked: 16_000)
        XCTAssertEqual(f.stream.queuedBytes, 0)
    }

    func testReconnectPrioritySendsPendingEditsBeforeEventsAndAudio() {
        let f = Fixture()
        // Initial snapshot.
        f.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "原文倒数", state: .provisional)]
        )))
        f.stream.append(Data(repeating: 1, count: 16_000)) // [0..8000)
        f.current.emit(.failed("drop"))

        // While offline: pause at 8000, commit edit, resume at 8000, capture [8000..16000).
        f.stream.pause()
        f.stream.commitEdit(baseVersion: 1, original: "原文倒数", edited: "原文导数")
        f.stream.resume()
        f.stream.append(Data(repeating: 2, count: 16_000)) // [8000..16000)

        // Reconnect: must reattach to the exact same lecture_id.
        XCTAssertEqual(f.sockets.count, 2)
        XCTAssertEqual(f.current.messages.first?.lecture_id, "lec_test01")
        f.current.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "原文倒数", state: .provisional)
        ])

        // Priority 1: edit MUST precede audio and pause/resume events!
        XCTAssertEqual(f.current.actions, ["start", "edit", "audio"])
        XCTAssertEqual(f.current.decodedFrames[0].startSample, 0)
        XCTAssertEqual(f.current.decodedFrames[0].pcm.count, 16_000)

        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 8_000)
        // Next must be the replayed pause event at 8000.
        XCTAssertEqual(f.current.actions.last, "pause")
        let pauseMsg = f.current.messages.last!
        XCTAssertEqual(pauseMsg.sample_offset, 8_000)
        XCTAssertEqual(pauseMsg.replay, true)
        f.current.receiveEventAck(eventID: pauseMsg.event_id!, eventType: "pause")

        // Next must be the replayed resume event at 8000.
        XCTAssertEqual(f.current.actions.last, "resume")
        let resumeMsg = f.current.messages.last!
        XCTAssertEqual(resumeMsg.sample_offset, 8_000)
        XCTAssertEqual(resumeMsg.replay, true)
        f.current.receiveEventAck(eventID: resumeMsg.event_id!, eventType: "resume")

        // Finally the second audio chunk [8000..16000).
        XCTAssertEqual(f.current.decodedFrames.count, 2)
        XCTAssertEqual(f.current.decodedFrames[1].startSample, 8_000)
        XCTAssertEqual(f.current.decodedFrames[1].pcm, Data(repeating: 2, count: 16_000))
    }

    func testPatchVersionMismatchEmitsSyncRequest() {
        let f = Fixture()
        f.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "一", state: .finalized)]
        )))
        f.current.emit(.received(ServerMessage(
            type: "doc_patch",
            protocol_version: 2,
            doc_version: 4,
            base_version: 3,
            replace_from_index: 0,
            replace_delete_count: 1,
            segments: [DocSegment(id: "s1", text: "四", state: .finalized)]
        )))
        XCTAssertEqual(f.current.actions.last, "sync_request")
        XCTAssertEqual(f.current.messages.last?.last_doc_version, 1)
    }

    func testSyncOnlyFlushWhilePausedDoesNotReopenMic() {
        let f = Fixture()
        f.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "甲", state: .provisional)]
        )))
        f.stream.pause()
        let pauseEvent = f.current.messages.last!
        f.current.receivePaused(eventID: pauseEvent.event_id, docVersion: 1, acked: 0)
        f.current.emit(.failed("offline"))

        // Offline edit while paused.
        f.stream.commitEdit(baseVersion: 1, original: "甲", edited: "乙")
        XCTAssertEqual(f.stream.pendingEditCount, 1)
        f.stream.flushOfflineWhilePaused()
        XCTAssertEqual(f.sockets.count, 2)
        XCTAssertEqual(f.current.messages.first?.sync_only, true)

        f.current.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "甲", state: .provisional)
        ])
        XCTAssertEqual(f.current.actions, ["start", "edit"])
        let editID = f.current.messages.last!.edit_id!
        f.current.emit(.received(ServerMessage(
            type: "doc_patch",
            protocol_version: 2,
            doc_version: 2,
            base_version: 1,
            replace_from_index: 0,
            replace_delete_count: 1,
            segments: [DocSegment(id: "s1", text: "乙", state: .provisional)],
            acked_edit_ids: [editID]
        )))
        guard case .syncCompleted = f.events.last else {
            return XCTFail("expected syncCompleted, got \(String(describing: f.events.last))")
        }
        XCTAssertEqual(f.stream.pendingEditCount, 0)
        XCTAssertEqual(f.stream.transcript.text, "乙")
    }

    func testIncompleteSavedDoneClosesStreamWithoutTrappingUser() {
        let f = Fixture()
        f.stream.append(Data(repeating: 5, count: 16_000))
        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 8_000)
        f.stream.pause()
        let pauseEvent = f.current.messages.last!
        f.current.receivePaused(eventID: pauseEvent.event_id, docVersion: 1, acked: 8_000)
        f.stream.save()
        XCTAssertEqual(f.current.actions.last, "save")
        XCTAssertNil(f.current.messages.last?.force)

        // Server saved WAV+TXT and closed lecture, with non-recoverable failed_segments warning.
        f.current.receiveDone(
            saved: true,
            complete: false,
            issues: ["failed_segments:1"],
            failedSegments: ["seg_0002"],
            acked: 8_000,
            segments: [DocSegment(id: "seg_0002", text: "草稿", state: .suspect)],
            docVersion: 2
        )
        guard case .done(saved: true, complete: false, let issues, _, let failed) = f.events.last else {
            return XCTFail("expected saved+incomplete done, got \(String(describing: f.events.last))")
        }
        XCTAssertEqual(issues, ["有 1 段文稿校正失败"])
        XCTAssertEqual(failed, ["seg_0002"])
        XCTAssertEqual(f.stream.transcript.text, "草稿")
        XCTAssertTrue(f.current.closed, "Stream must close once server saved with no recoverable local data")
    }

    func testUnsavedDoneStaysPausedAndAllowsRetryOrForceSave() {
        let f = Fixture()
        f.stream.append(Data(repeating: 5, count: 32_000)) // 16,000 samples (1s)
        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 16_000)
        f.stream.pause()
        let pauseEvent = f.current.messages.last!
        f.current.receivePaused(eventID: pauseEvent.event_id, docVersion: 1, acked: 16_000)
        f.stream.save()
        XCTAssertEqual(f.current.actions.last, "save")

        // Server refuses save because audio is missing.
        f.current.receiveDone(
            saved: false,
            complete: false,
            issues: ["missing_audio:8000<40000"],
            acked: 8_000,
            segments: [DocSegment(id: "seg_0001", text: "部分", state: .provisional)],
            docVersion: 1
        )
        guard case .done(saved: false, complete: false, let issues, _, _) = f.events.last else {
            return XCTFail("expected unsaved done, got \(String(describing: f.events.last))")
        }
        XCTAssertEqual(issues, ["服务器缺少约 2 秒录音未收到"])
        XCTAssertFalse(f.current.closed, "Unsaved done must keep stream paused for retry or force-save")

        // Retrying normal save with complete: true closes cleanly.
        f.stream.save()
        XCTAssertNil(f.current.messages.last?.force)
        f.current.receiveDone(saved: true, complete: true, acked: 16_000, docVersion: 1)
        guard case .done(saved: true, complete: true, [], [], []) = f.events.last else {
            return XCTFail("expected complete done")
        }
        XCTAssertTrue(f.current.closed)

        // Force-save sends force: true and closes even if local backlog remains.
        let f2 = Fixture()
        f2.stream.append(Data(repeating: 6, count: 16_000))
        f2.current.emit(.sent)
        f2.stream.pause()
        f2.current.emit(.failed("offline"))
        f2.stream.save(force: true)
        f2.current.receiveReady(acked: 0)
        XCTAssertEqual(f2.current.actions.last, "save")
        XCTAssertEqual(f2.current.messages.last?.force, true)
        f2.current.receiveDone(
            saved: true,
            complete: false,
            issues: ["missing_audio:0<8000"],
            acked: 0,
            docVersion: 1
        )
        guard case .done(saved: true, complete: false, let forcedIssues, _, _) = f2.events.last else {
            return XCTFail("expected forced saved+incomplete done, got \(String(describing: f2.events.last))")
        }
        XCTAssertEqual(forcedIssues, ["服务器缺少约 1 秒录音未收到"])
        XCTAssertTrue(f2.current.closed)
    }

    func testFormatIssuesProducesReadableChineseWithoutDuplicates() {
        XCTAssertEqual(
            StreamSession.formatIssues(
                rawIssues: ["failed_segments:1", "audio_gaps:2", "missing_audio:8000<40000"],
                gapCount: 2,
                failedSegmentCount: 1,
                pendingEditCount: 0,
                hasBacklog: true
            ),
            ["有 1 段文稿校正失败", "录音存在 2 处中断或缺口", "服务器缺少约 2 秒录音未收到"]
        )
        // Human-readable existing strings should not be duplicated.
        XCTAssertEqual(
            StreamSession.formatIssues(
                rawIssues: ["有一段校正失败"],
                gapCount: 0,
                failedSegmentCount: 1,
                pendingEditCount: 0,
                hasBacklog: false
            ),
            ["有一段校正失败"]
        )
    }

    func testRecognitionLagTracksContinuousSingleWAVAcrossReconnect() {
        let f = Fixture()
        f.stream.append(Data(count: 3 * 32_000))
        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 16_000, recognized: 16_000)
        XCTAssertEqual(f.stream.recognitionLag, 2)
        XCTAssertEqual(f.stream.queuedBytes, 2 * 32_000)

        f.current.emit(.failed("offline"))
        f.stream.append(Data(count: 32_000)) // 4s total captured
        f.advance(1)
        f.current.receiveReady(acked: 16_000, recognized: 16_000)
        XCTAssertEqual(f.stream.recognitionLag, 3)

        f.current.receiveAudioAck(acked: 64_000, recognized: 64_000)
        XCTAssertEqual(f.stream.queuedBytes, 0)
        XCTAssertEqual(f.stream.recognitionLag, 0)
    }

    func testProgressSurvivesReconnectWithoutHidingSaveFailures() {
        let f = Fixture()
        f.stream.append(Data(count: 32_000 * 30))
        f.current.emit(.failed("offline"))
        f.advance(1)
        let later = DocSegment(id: "s3", text: "后续内容", state: .finalized,
                               sample_start: 375_520, sample_end: 28 * 16_000)
        f.current.receiveReady(acked: 30 * 16_000, recognized: 0, docVersion: 3, segments: [later])
        XCTAssertEqual(f.stream.serverRecognitionLag, 2)
        f.current.emit(.received(ServerMessage(type: "progress", processed_samples: 16_000, recognized_samples: 0)))
        XCTAssertEqual(f.stream.serverRecognitionLag, 2)
        XCTAssertEqual(f.stream.recognizedSamples, 0)
        f.current.receiveDone(saved: true, complete: false,
                              issues: ["failed_segments:2", "uncovered_audio:375520"],
                              failedSegments: ["s1", "s2"], acked: 30 * 16_000)
        guard case let .done(saved, complete, issues, _, _)? = f.events.last else {
            return XCTFail("Expected an incomplete save")
        }
        XCTAssertTrue(saved)
        XCTAssertFalse(complete)
        XCTAssertEqual(issues, ["有 2 段文稿校正失败", "仍有约 24 秒录音未被识别覆盖"])
    }

    func testInvalidPatchesAndBreaksCannotAdvanceLiveProgress() {
        let f = Fixture()
        f.stream.append(Data(count: 10 * 32_000))
        f.current.receiveAudioAck(acked: 8 * 16_000, recognized: 16_000)
        let marker = DocSegment(id: "pause", text: "\n", state: .finalized,
                                kind: .break, sample_start: 0, sample_end: 8 * 16_000)
        f.current.emit(.received(ServerMessage(type: "doc_snapshot", doc_version: 2, segments: [marker])))
        let untrusted = DocSegment(id: "s", text: "过期", state: .draft, sample_end: 8 * 16_000)
        for base in [0, 4] {
            f.current.emit(.received(ServerMessage(type: "doc_patch", doc_version: base + 1,
                                                   base_version: base, segments: [untrusted])))
            XCTAssertEqual(f.stream.serverRecognitionLag, 7)
        }
        XCTAssertEqual(f.stream.queuedBytes, 2 * 32_000)
    }

    func testHalfOpenSocketAndHandshakeTimeoutBackOff() {
        let f = Fixture()
        f.advance(10)
        XCTAssertEqual(f.current.actions.last, "ping")
        f.advance(10)
        XCTAssertEqual(f.current.actions.last, "close")
        f.advance(1)
        f.advance(20)
        f.advance(1)
        XCTAssertEqual(f.sockets.count, 2)
        f.advance(1)
        XCTAssertEqual(f.sockets.count, 3)
        f.stream.close()
        f.advance(100)
        XCTAssertEqual(f.sockets.count, 3)
    }

    func testLongOutageSpillsToDiskAndDrainsInOrderWithoutPausing() {
        let f = Fixture()
        f.current.emit(.failed("offline"))
        for index in 0..<150 {
            f.stream.append(Data(repeating: UInt8(index), count: 32_000))
        }
        XCTAssertEqual(f.stream.queuedBytes, 150 * 32_000)
        f.advance(1)
        f.current.receiveReady(acked: 0)
        for index in 0..<150 {
            let expected = Data(repeating: UInt8(index), count: 32_000)
            XCTAssertEqual(f.current.decodedFrames.last?.pcm, expected)
            XCTAssertEqual(f.current.decodedFrames.last?.startSample, UInt64(index * 16_000))
            f.current.emit(.sent)
            f.current.receiveAudioAck(acked: UInt64((index + 1) * 16_000))
        }
        XCTAssertEqual(f.stream.queuedBytes, 0)
        XCTAssertEqual(f.current.actions.first, "start")
    }

    func testDrainingAndSavingSurvivePastHeartbeatTimeoutAndHonorDeadlines() {
        let drain = Fixture()
        drain.advance(10)
        XCTAssertEqual(drain.current.actions.last, "ping")
        drain.stream.pause()
        XCTAssertEqual(drain.current.actions.last, "pause")
        let drainActions = drain.current.actions
        drain.advance(15)
        XCTAssertEqual(drain.current.actions, drainActions)
        drain.advance(104)
        XCTAssertEqual(drain.current.actions, drainActions)
        drain.advance(1)
        XCTAssertEqual(drain.current.actions.last, "close")
        guard case .disconnected = drain.events.last else {
            return XCTFail("draining timeout with pending pause event should auto-retry, got \(String(describing: drain.events.last))")
        }
        drain.advance(1)
        XCTAssertEqual(drain.sockets.count, 2, "draining timeout should schedule reconnect")

        let save = Fixture()
        save.stream.pause()
        let pauseEvent = save.current.messages.last!
        save.current.receivePaused(eventID: pauseEvent.event_id)
        save.advance(10)
        XCTAssertEqual(save.current.actions.last, "ping")
        save.stream.save()
        XCTAssertEqual(save.current.actions.last, "save")
        let saveActions = save.current.actions
        save.advance(15)
        XCTAssertEqual(save.current.actions, saveActions)
        save.advance(14)
        XCTAssertEqual(save.current.actions, saveActions)
        save.advance(1)
        XCTAssertEqual(save.current.actions.last, "close")
        guard case .disconnected = save.events.last else {
            return XCTFail("saving timeout should auto-retry, got \(String(describing: save.events.last))")
        }
        save.advance(1)
        XCTAssertEqual(save.sockets.count, 2, "saving timeout should schedule reconnect")
    }

    func testOfflinePauseSyncOnlyThenImmediateResumePreservesAudioAndIgnoresOldPauseAck() {
        // Case A: resume while link == .opening (syncOnly started right before resume)
        let f = Fixture()
        f.current.emit(.failed("offline"))
        f.stream.pause()
        // Pending offline pause event triggers syncOnly reconnect.
        f.stream.flushOfflineWhilePaused()
        XCTAssertEqual(f.sockets.count, 2)
        // Immediately resume while socket 2 is still .opening!
        f.stream.resume()
        let pcm1 = Data(repeating: 1, count: 32_000) // 1s
        let pcm2 = Data(repeating: 2, count: 32_000) // 1s
        f.stream.append(pcm1)
        f.stream.append(pcm2)
        XCTAssertEqual(f.stream.queuedBytes, 64_000, "append() must never drop audio when goal == .capture")
        f.current.receiveReady(acked: 0)
        guard case .ready = f.events.last else {
            return XCTFail("expected .ready on resume, got \(String(describing: f.events.last))")
        }
        // First event is the replayed pause event; ack it with `paused` message.
        let pauseMsg = f.current.messages.first { $0.type == "pause" }!
        let eventsBeforePaused = f.events.count
        f.current.receivePaused(eventID: pauseMsg.event_id, docVersion: 0, acked: 0)
        // Must NEVER emit .paused when goal == .capture!
        let emittedPaused = f.events[eventsBeforePaused...].contains {
            if case .paused = $0 { return true }
            return false
        }
        XCTAssertFalse(emittedPaused, "Old pause ack must not revert active capture to .paused")
        let resumeMsg = f.current.messages.first { $0.type == "resume" }!
        f.current.receiveEventAck(eventID: resumeMsg.event_id!, eventType: "resume")

        // Verify all 2s captured are uploaded cleanly.
        XCTAssertEqual(f.current.decodedFrames.last?.startSample, 0)
        XCTAssertEqual(f.current.decodedFrames.last?.pcm, pcm1)
        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 16_000)
        XCTAssertEqual(f.current.decodedFrames.last?.startSample, 16_000)
        XCTAssertEqual(f.current.decodedFrames.last?.pcm, pcm2)
        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 32_000)
        XCTAssertEqual(f.stream.queuedBytes, 0)
        XCTAssertEqual(f.stream.totalCapturedSamples, 32_000)

        // Case B: resume while link == .syncing
        let f2 = Fixture()
        f2.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "甲", state: .provisional)]
        )))
        f2.stream.pause()
        let p2 = f2.current.messages.last!
        f2.current.receivePaused(eventID: p2.event_id, docVersion: 1, acked: 0)
        f2.current.emit(.failed("offline"))
        f2.stream.commitEdit(baseVersion: 1, original: "甲", edited: "乙")
        f2.stream.flushOfflineWhilePaused()
        f2.current.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "甲", state: .provisional)
        ])
        // Now link == .syncing, goal == .syncOnly. User resumes immediately!
        f2.stream.resume()
        let audioDuringSync = Data(repeating: 9, count: 32_000)
        f2.stream.append(audioDuringSync)
        let r2 = f2.current.messages.first { $0.type == "resume" }!
        f2.current.receiveEventAck(eventID: r2.event_id!, eventType: "resume")
        XCTAssertEqual(f2.current.decodedFrames.last?.pcm, audioDuringSync)

        // Case C: resume while link == .draining
        let f3 = Fixture()
        f3.stream.pause()
        let p3 = f3.current.messages.last!
        f3.stream.resume()
        let audioAfterDrainResume = Data(repeating: 4, count: 16_000)
        f3.stream.append(audioAfterDrainResume)
        let eventsBefore = f3.events.count
        f3.current.receivePaused(eventID: p3.event_id, docVersion: 0, acked: 0)
        XCTAssertFalse(f3.events[eventsBefore...].contains {
            if case .paused = $0 { return true }
            return false
        })
        let r3 = f3.current.messages.first { $0.type == "resume" }!
        f3.current.receiveEventAck(eventID: r3.event_id!, eventType: "resume")
        XCTAssertEqual(f3.current.decodedFrames.last?.pcm, audioAfterDrainResume)
    }

    func testAudioAckBeforeSentDoesNotDoubleAdvanceOrSkipChunks() {
        let f = Fixture()
        let c1 = Data(repeating: 1, count: 32_000) // [0, 16000)
        let c2 = Data(repeating: 2, count: 32_000) // [16000, 32000)
        let c3 = Data(repeating: 3, count: 32_000) // [32000, 48000)
        f.stream.append(c1)
        f.stream.append(c2)
        f.stream.append(c3)

        XCTAssertEqual(f.current.decodedFrames.count, 1)
        XCTAssertEqual(f.current.decodedFrames[0].startSample, 0)

        // Full audio_ack arrives BEFORE .sent!
        f.current.receiveAudioAck(acked: 16_000)
        f.current.emit(.sent)

        // Must send chunk 2 at startSample == 16000, NEVER skip to 32000!
        XCTAssertEqual(f.current.decodedFrames.count, 2)
        XCTAssertEqual(f.current.decodedFrames[1].startSample, 16_000)
        XCTAssertEqual(f.current.decodedFrames[1].pcm, c2)

        // Partial audio_ack arrives BEFORE .sent!
        f.current.receiveAudioAck(acked: 24_000)
        f.current.emit(.sent)
        XCTAssertEqual(f.current.decodedFrames.count, 3)
        XCTAssertEqual(f.current.decodedFrames[2].startSample, 32_000)
        XCTAssertEqual(f.current.decodedFrames[2].pcm, c3)

        f.current.emit(.sent)
        f.current.receiveAudioAck(acked: 48_000)
        XCTAssertEqual(f.stream.queuedBytes, 0)
    }

    func testDeferredEditDoesNotDeadlockSaveAndConflictIsReported() {
        // Deferred edit -> save proceeds immediately without hanging forever.
        let f = Fixture()
        f.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "原文", state: .provisional)]
        )))
        let edit = f.stream.commitEdit(baseVersion: 1, original: "原文", edited: "新文")!
        f.current.receiveEditAck(editID: edit.edit_id, status: "deferred")
        XCTAssertEqual(f.stream.pendingEditCount, 1)

        f.stream.pause()
        let p1 = f.current.messages.last!
        f.current.receivePaused(eventID: p1.event_id, docVersion: 1, acked: 0)
        f.stream.save()
        XCTAssertEqual(f.current.actions.last, "save", "Save must NOT deadlock when all remaining edits are deferred")

        f.current.receiveDone(
            saved: true,
            complete: false,
            issues: ["pending_edits:1"],
            acked: 0,
            segments: [DocSegment(id: "s1", text: "原文", state: .provisional)],
            docVersion: 1
        )
        guard case .done(saved: true, complete: false, let deferredIssues, _, _) = f.events.last else {
            return XCTFail("expected saved+incomplete done for deferred edit, got \(String(describing: f.events.last))")
        }
        XCTAssertEqual(deferredIssues, ["仍有 1 处修改未同步确认"])
        XCTAssertTrue(f.current.closed, "Deferred edit on already-saved lecture must not trap user")

        // conflict_kept_user and conflict are terminal and surface conflict warning in done.
        let f2 = Fixture()
        f2.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "甲乙", state: .provisional)]
        )))
        let e1 = f2.stream.commitEdit(baseVersion: 1, original: "甲乙", edited: "丙乙")!
        f2.current.receiveEditAck(editID: e1.edit_id, status: "conflict_kept_user")
        XCTAssertEqual(f2.stream.pendingEditCount, 0)
        XCTAssertTrue(f2.stream.transcript.hasEditConflict)
        XCTAssertEqual(f2.stream.transcript.editConflictCount, 1)

        let e2 = f2.stream.commitEdit(baseVersion: 1, original: "丙乙", edited: "丙丁")!
        f2.current.receiveEditAck(editID: e2.edit_id, status: "conflict")
        XCTAssertEqual(f2.stream.pendingEditCount, 0)
        XCTAssertEqual(f2.stream.transcript.editConflictCount, 2)

        f2.stream.pause()
        let p2 = f2.current.messages.last!
        f2.current.receivePaused(eventID: p2.event_id, docVersion: 1, acked: 0)
        f2.stream.save()
        f2.current.receiveDone(saved: true, complete: true, issues: [], acked: 0, docVersion: 1)
        guard case .done(saved: true, complete: false, let conflictIssues, _, _) = f2.events.last else {
            return XCTFail("expected conflict warning in done, got \(String(describing: f2.events.last))")
        }
        XCTAssertEqual(conflictIssues, ["有 2 处修改冲突，请核对文稿"])
        XCTAssertTrue(f2.current.closed)

        // persist_failed keeps edit pending so it retries on reconnect (and blocks premature normal save).
        let f3 = Fixture()
        f3.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "原", state: .provisional)]
        )))
        let e3 = f3.stream.commitEdit(baseVersion: 1, original: "原", edited: "改")!
        f3.current.receiveEditAck(editID: e3.edit_id, status: "persist_failed")
        XCTAssertEqual(f3.stream.pendingEditCount, 1)
        f3.stream.pause()
        let p3 = f3.current.messages.last!
        f3.current.receivePaused(eventID: p3.event_id, docVersion: 1, acked: 0)
        f3.stream.save()
        XCTAssertNotEqual(f3.current.actions.last, "save", "persist_failed edit must retry before normal save")
        f3.current.emit(.failed("drop"))
        f3.advance(1)
        XCTAssertEqual(f3.sockets.count, 2)
        f3.current.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "原", state: .provisional)
        ])
        XCTAssertEqual(f3.current.actions, ["start", "edit"])
        f3.current.receiveEditAck(editID: e3.edit_id, status: "applied")
        XCTAssertEqual(f3.current.actions.last, "save")
    }

    func testFailedEditRetriesOnLiveSocketAndReleasesFailedSave() throws {
        let f = Fixture()
        let edit = try XCTUnwrap(f.stream.commitEdit(baseVersion: 0, original: "", edited: "手改"))
        f.current.receiveEditAck(editID: edit.edit_id, status: "persist_failed")
        f.advance(4)
        XCTAssertEqual(f.current.actions, ["start", "edit"])
        f.advance(1)
        XCTAssertEqual(f.current.actions, ["start", "edit", "edit"])
        XCTAssertEqual(f.current.messages.last?.edit_id, edit.edit_id)
        f.stream.pause()
        f.current.receivePaused(eventID: f.current.messages.last?.event_id)
        f.stream.save()
        f.current.receiveEditAck(editID: edit.edit_id, status: "persist_failed")
        guard case .paused(_, confirmed: false) = f.events.last else {
            return XCTFail("An unsaved edit must leave save retryable")
        }
        XCTAssertEqual(f.stream.pendingEditCount, 1)
        XCTAssertEqual(f.stream.transcript.text, "手改")
        XCTAssertFalse(f.current.actions.contains("save"))
        f.stream.save()
        f.current.receiveReady()
        XCTAssertEqual(f.current.messages.last?.edit_id, edit.edit_id)
        f.current.receiveEditAck(editID: edit.edit_id, status: "applied")
        XCTAssertEqual(f.current.actions, ["start", "edit", "save"])
    }

    func testPatchAcknowledgementCancelsPendingPersistenceRetry() throws {
        let f = Fixture()
        let edit = try XCTUnwrap(f.stream.commitEdit(baseVersion: 0, original: "", edited: "文"))
        f.current.receiveEditAck(editID: edit.edit_id, status: "persist_failed")
        f.current.emit(.received(ServerMessage(type: "doc_patch", doc_version: 1, base_version: 0,
                                                segments: [DocSegment(id: "s", text: "文", state: .provisional)],
                                                acked_edit_ids: [edit.edit_id])))
        f.advance(5)
        XCTAssertEqual(f.current.actions, ["start", "edit"])
        XCTAssertEqual(f.stream.pendingEditCount, 0)
        XCTAssertEqual(f.stream.transcript.text, "文")
    }

    func testLostDoneReconnectWithReadyStateSavedRetrievesIdempotentDone() {
        let f = Fixture()
        f.stream.pause()
        let p = f.current.messages.last!
        f.current.receivePaused(eventID: p.event_id, docVersion: 0, acked: 0)
        f.stream.save()
        XCTAssertEqual(f.current.actions.last, "save")

        // Server actually saved, but socket died before client got `done`.
        f.current.emit(.failed("connection reset"))
        f.advance(1)
        XCTAssertEqual(f.sockets.count, 2)

        f.current.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "已保存", state: .finalized)
        ], state: "saved")
        XCTAssertEqual(f.current.actions.last, "save", "ready.state == saved must immediately re-send idempotent save")

        f.current.receiveDone(saved: true, complete: true, acked: 0, docVersion: 1)
        guard case .done(saved: true, complete: true, [], [], []) = f.events.last else {
            return XCTFail("expected complete done, got \(String(describing: f.events.last))")
        }
        XCTAssertTrue(f.current.closed)
    }

    func testPausedDisconnectAutoRetriesWhenUnsyncedDataExists() {
        let f = Fixture()
        f.current.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            doc_version: 1,
            segments: [DocSegment(id: "s1", text: "一", state: .provisional)]
        )))
        f.stream.pause()
        let p = f.current.messages.last!
        f.current.receivePaused(eventID: p.event_id, docVersion: 1, acked: 0)

        // With unsynced edit while paused, disconnect must auto-retry.
        let edit = f.stream.commitEdit(baseVersion: 1, original: "一", edited: "二")!
        f.current.emit(.failed("wifi drop"))
        guard case .disconnected = f.events.last else {
            return XCTFail("expected .disconnected for paused retry, got \(String(describing: f.events.last))")
        }
        f.advance(1)
        XCTAssertEqual(f.sockets.count, 2)
        f.current.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "一", state: .provisional)
        ])
        XCTAssertEqual(f.current.actions, ["start", "edit"])
        f.current.receiveEditAck(editID: edit.edit_id, status: "applied")

        // Once nothing remains to sync, disconnect suspends without auto-retry.
        let countBefore = f.sockets.count
        f.current.emit(.failed("wifi drop again"))
        guard case .paused(_, confirmed: false) = f.events.last else {
            return XCTFail("expected suspend when nothing remains to sync, got \(String(describing: f.events.last))")
        }
        f.advance(30)
        XCTAssertEqual(f.sockets.count, countBefore)
    }

    func testFormatIssuesHandlesRound3Tags() {
        XCTAssertEqual(
            StreamSession.formatIssues(
                rawIssues: [
                    "edit_conflicts:2",
                    "pending_edits:1",
                    "unprocessed_segments:3",
                    "uncovered_audio:32000"
                ],
                gapCount: 0,
                failedSegmentCount: 0,
                pendingEditCount: 1,
                hasBacklog: false,
                editConflictCount: 2
            ),
            [
                "有 2 处修改冲突，请核对文稿",
                "仍有 1 处修改未同步确认",
                "有 3 段录音尚未完成处理",
                "仍有约 2 秒录音未被识别覆盖"
            ]
        )
        XCTAssertEqual(
            StreamSession.formatIssues(
                rawIssues: ["uncovered_audio:8000<40000"],
                gapCount: 0,
                failedSegmentCount: 0,
                pendingEditCount: 0,
                hasBacklog: false
            ),
            ["仍有约 2 秒录音未被识别覆盖"]
        )
    }
}
