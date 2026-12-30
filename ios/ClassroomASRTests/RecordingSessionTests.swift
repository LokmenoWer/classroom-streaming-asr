import XCTest
@testable import ClassroomASR

private final class TestMicrophone: Microphone {
    var emit: ((MicrophoneEvent) -> Void)?
    var starts = 0
    var repairs = 0
    var stops = 0
    var unavailable = false
    var tail = Data()

    func start(_ receive: @escaping (MicrophoneEvent) -> Void) throws {
        starts += 1
        if unavailable { throw CocoaError(.fileReadNoPermission) }
        emit = receive
    }

    func rebuild() throws {
        repairs += 1
        if unavailable { throw CocoaError(.fileReadNoPermission) }
    }

    func stop() -> Data { stops += 1; emit = nil; return tail }
    func samples(_ count: Int = 32_000) { emit?(.samples(Data(count: count))) }
}

private final class Rig {
    let microphone = TestMicrophone()
    var time: TimeInterval = 0
    let url = URL(string: "ws://localhost:14514/ws?token=a")!
    let otherURL = URL(string: "ws://other-host:14514/ws?token=b")!
    var connectedURLs: [URL] = []
    var sockets: [FakeSocket] = []
    var socket: FakeSocket { sockets.last! }
    var displayed: [RecordingSnapshot] = []
    lazy var session = RecordingSession(microphone: microphone, now: { [unowned self] in self.time },
        connect: { [unowned self] target, handler in
            self.connectedURLs.append(target)
            let socket = FakeSocket(handler)
            self.sockets.append(socket)
            return socket
        }, publish: { [unowned self] in self.displayed.append($0) })

    func begin() { session.record(at: url); socket.receiveReady() }
    func advance(_ seconds: Double) { time += seconds; session.tick() }
    func setDoc(_ segments: [DocSegment], version: Int, acked: UInt64 = 0, recognized: UInt64 = 0, ackedEditIDs: [String] = []) {
        socket.emit(.received(ServerMessage(
            type: "doc_snapshot",
            protocol_version: 2,
            acked_audio_samples: acked,
            recognized_samples: recognized,
            doc_version: version,
            segments: segments,
            acked_edit_ids: ackedEditIDs
        )))
    }
}

final class RecordingSessionTests: XCTestCase {
    func testEarlyCorrectionFailureDoesNotFreezeLiveProgress() {
        let f = Rig()
        f.begin()
        f.microphone.samples(12 * 32_000)
        // Four seconds uploading, two seconds awaiting processing. The
        // continuous coverage prefix is still zero due to the failed opening.
        f.socket.emit(.received(ServerMessage(type: "progress", processed_samples: 6 * 16_000,
                                              acked_audio_samples: 8 * 16_000, recognized_samples: 0)))
        f.advance(0.5)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 4)
        XCTAssertEqual(f.session.snapshot.recognitionLag, 2)
        f.socket.receiveAudioAck(acked: 12 * 16_000, recognized: 0)
        f.advance(0.5)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 0)
        XCTAssertEqual(f.session.snapshot.recognitionLag, 6)

        // During continuous speech a draft patch may be the only progress report.
        let draft = DocSegment(id: "later", text: "已收到", state: .draft,
                               sample_start: 6 * 16_000, sample_end: 12 * 16_000)
        f.socket.emit(.received(ServerMessage(type: "doc_patch", recognized_samples: 0,
                                              doc_version: 1, base_version: 0, segments: [draft])))
        f.advance(0.5)
        XCTAssertEqual(f.session.snapshot.recognitionLag, 0)
        XCTAssertEqual(f.session.snapshot.status, "正在转录")
    }

    func testRecognitionLagAndUploadBacklogAreDistinct() {
        let f = Rig()
        f.begin()
        for _ in 0..<5 {
            f.microphone.samples()
            f.socket.emit(.sent)
        }
        f.advance(0.5)
        // Before server acks, queuedSeconds reflects unacked audio.
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 5)
        XCTAssertEqual(f.session.snapshot.status, "正在录音并补发")

        // Server acks all 5s uploaded, but has only recognized 1s so far.
        f.socket.receiveAudioAck(acked: 80_000, recognized: 16_000)
        f.advance(0.5)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 0)
        XCTAssertEqual(f.session.snapshot.recognitionLag, 4)
        XCTAssertEqual(f.session.snapshot.status, "识别落后约 4 秒")

        f.socket.receiveAudioAck(acked: 80_000, recognized: 80_000)
        f.advance(0.5)
        XCTAssertEqual(f.session.snapshot.recognitionLag, 0)
        XCTAssertEqual(f.session.snapshot.status, "正在转录")
    }

    func testServerSwitchGuardBlocksSendingOldLectureToNewServer() {
        let f = Rig()
        f.begin()
        let firstLectureID = f.session.snapshot.lectureID
        XCTAssertNotNil(firstLectureID)
        f.setDoc([DocSegment(id: "s1", text: "第一句", state: .provisional)], version: 1)
        f.microphone.samples(16_000)
        f.socket.emit(.sent)
        f.socket.receiveAudioAck(acked: 8_000)
        f.session.pause()
        let pauseEvent = f.socket.messages.last { $0.type == "pause" }
        XCTAssertNotNil(pauseEvent)
        f.socket.receivePaused(eventID: pauseEvent?.event_id, docVersion: 1, acked: 8_000)
        XCTAssertEqual(f.session.snapshot.phase, .paused)
        f.socket.emit(.failed("offline"))

        // Check mismatch warning surfaces immediately when user switches serverURL.
        f.session.checkServerURL(f.otherURL)
        XCTAssertNotNil(f.session.snapshot.serverMismatchWarning)

        let socketCountBefore = f.sockets.count
        f.session.record(at: f.otherURL)
        f.session.save(at: f.otherURL)
        f.session.syncNow(at: f.otherURL)
        XCTAssertEqual(f.sockets.count, socketCountBefore, "Must never open socket to new server for bound lecture")
        XCTAssertFalse(f.connectedURLs.contains(f.otherURL))
        XCTAssertEqual(f.session.snapshot.lectureID, firstLectureID)

        // Reverting to original server clears warning and allows resume on same lecture_id.
        f.session.checkServerURL(f.url)
        XCTAssertNil(f.session.snapshot.serverMismatchWarning)
        f.session.record(at: f.url)
        XCTAssertEqual(f.sockets.count, socketCountBefore + 1)
        XCTAssertEqual(f.socket.messages.first?.lecture_id, firstLectureID)
    }

    func testDraftOnlyTextIsEditableDuringRecordingAndCommitsDiffOps() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "实时草稿😀错字", state: .draft)], version: 1)
        XCTAssertTrue(f.session.snapshot.editable)
        XCTAssertTrue(f.session.snapshot.transcript.hasDraftText)

        f.session.commitEdit(baseVersion: 1, original: "实时草稿😀错字", edited: "实时草稿😀正字")
        XCTAssertEqual(f.session.snapshot.transcript.text, "实时草稿😀正字")
        XCTAssertEqual(f.session.snapshot.pendingEditCount, 1)
        XCTAssertEqual(f.session.snapshot.syncState, .syncing)

        let editMsg = f.socket.messages.last!
        XCTAssertEqual(editMsg.type, "edit")
        XCTAssertEqual(editMsg.base_version, 1)
        XCTAssertEqual(editMsg.ops?.first?.start, 5) // scalar offset past 😀
        XCTAssertEqual(editMsg.ops?.first?.end, 6)
        XCTAssertEqual(editMsg.ops?.first?.old_text, "错")
        XCTAssertEqual(editMsg.ops?.first?.new_text, "正")
    }

    func testSwitchAppsBeforeReadyKeepsRecordingUploadingAndReceiving() {
        let f = Rig()
        f.session.record(at: f.url)
        f.session.setVisible(false)
        let initial = f.displayed.count
        f.microphone.samples(16_000)
        XCTAssertTrue(f.socket.frames.isEmpty)
        f.socket.receiveReady(acked: 0)
        XCTAssertEqual(f.socket.decodedFrames.first?.pcm.count, 16_000)
        f.socket.emit(.sent)
        f.socket.receiveAudioAck(acked: 8_000)
        for i in 1...60 {
            f.microphone.samples()
            f.socket.emit(.sent)
            f.socket.receiveAudioAck(acked: UInt64(8_000 + i * 16_000))
            f.advance(1)
            f.socket.emit(.pong)
        }
        f.setDoc([DocSegment(id: "s1", text: "后台识别", state: .finalized)], version: 1)
        XCTAssertEqual(f.displayed.count, initial)
        f.session.setVisible(true)
        XCTAssertEqual(f.displayed.last?.transcript.text, "后台识别")
        XCTAssertEqual(f.displayed.last?.elapsed, 60)
        XCTAssertEqual(f.socket.frames.count, 61)
        XCTAssertEqual(f.microphone.starts, 1)
        XCTAssertEqual(f.microphone.stops, 0)
        XCTAssertEqual(f.microphone.repairs, 0)
        XCTAssertFalse(f.socket.actions.contains("pause"))
    }

    func testPauseSendsConverterTailAndWaitsForAudioAckBeforePauseCommand() {
        let f = Rig()
        f.begin()
        f.microphone.samples(31_980)
        f.microphone.tail = Data(repeating: 3, count: 20)
        f.session.pause()
        f.socket.emit(.sent)
        XCTAssertEqual(f.socket.decodedFrames.last?.pcm, f.microphone.tail)
        XCTAssertEqual(f.session.snapshot.elapsed, 1)
        XCTAssertFalse(f.socket.actions.contains("pause"))
        f.socket.emit(.sent)
        // Still waiting for server durable audio_ack before sending pause.
        XCTAssertFalse(f.socket.actions.contains("pause"))
        f.socket.receiveAudioAck(acked: 16_000)
        XCTAssertEqual(f.socket.actions.last, "pause")
    }

    func testActualInterruptionRecordsAudioGapOnRecovery() {
        let f = Rig()
        f.begin()
        f.microphone.samples()
        f.socket.emit(.sent)
        f.socket.receiveAudioAck(acked: 16_000)
        f.session.setVisible(false)
        f.microphone.emit?(.interrupted)
        f.advance(40)
        f.microphone.samples()
        XCTAssertEqual(f.microphone.repairs, 0)
        XCTAssertEqual(f.session.snapshot.phase, .interrupted)
        XCTAssertEqual(f.session.snapshot.elapsed, 1)
        f.microphone.emit?(.interruptionEnded(resume: true))
        XCTAssertEqual(f.microphone.repairs, 1)
        XCTAssertEqual(f.session.snapshot.phase, .recovering)
        f.microphone.samples()
        f.session.setVisible(true)
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertTrue(f.session.snapshot.hasAudioGap)
        let gapMsg = f.socket.messages.first { $0.type == "audio_gap" }
        XCTAssertNotNil(gapMsg)
        XCTAssertEqual(gapMsg?.duration_ms, 40_000)
        XCTAssertEqual(gapMsg?.reason, "interrupted")
        XCTAssertEqual(f.session.snapshot.elapsed, 2)
        XCTAssertFalse(f.socket.actions.contains("pause"))
    }

    func testHonestSaveCompletionWithAudioGapReportsIncomplete() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "保留文稿", state: .provisional)], version: 1)
        f.microphone.emit?(.interrupted)
        f.advance(5)
        f.microphone.emit?(.interruptionEnded(resume: false))
        XCTAssertTrue(f.session.snapshot.hasAudioGap)
        let pauseEvent = f.socket.messages.last { $0.type == "pause" }
        if let gap = f.socket.messages.first(where: { $0.type == "audio_gap" }) {
            f.socket.receiveEventAck(eventID: gap.event_id!, eventType: "audio_gap")
        }
        f.socket.receivePaused(eventID: pauseEvent?.event_id, docVersion: 1, acked: 0)
        f.session.save(at: f.url)
        // Even if server mistakenly sent complete: true, client knows local gap occurred,
        // yet transitions cleanly to .idle because server already saved and no local backlog remains.
        f.socket.receiveDone(saved: true, complete: true, acked: 0, docVersion: 1)
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertNil(f.session.snapshot.lectureID)
        XCTAssertNil(f.session.snapshot.boundServerURL)
        XCTAssertFalse(f.session.snapshot.hasUnfinishedLecture)
        XCTAssertEqual(f.session.snapshot.transcript.text, "保留文稿")
        XCTAssertFalse(f.session.snapshot.incompleteIssues.isEmpty)
        XCTAssertEqual(f.session.snapshot.notice, "已保存到电脑（部分不完整，文稿已保留）")
        XCTAssertNotEqual(f.session.snapshot.notice, "已完整保存到电脑")

        // Starting a brand-new lecture resets incompleteIssues and hasAudioGap.
        f.session.record(at: f.url)
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertTrue(f.session.snapshot.incompleteIssues.isEmpty)
        XCTAssertFalse(f.session.snapshot.hasAudioGap)
    }

    func testSavedIncompleteAllowsStartingNewLectureWhileUnsavedStaysPausedForForceSave() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "第一堂课", state: .provisional)], version: 1)
        f.session.pause()
        let pauseEvent = f.socket.messages.last!
        f.socket.receivePaused(eventID: pauseEvent.event_id, docVersion: 1, acked: 0)

        // Unsaved response keeps session paused and allows force-save.
        f.session.save(at: f.url)
        f.socket.receiveDone(saved: false, complete: false, issues: ["missing_audio:0<16000"], acked: 0, docVersion: 1)
        XCTAssertEqual(f.session.snapshot.phase, .paused)
        XCTAssertTrue(f.session.snapshot.hasUnfinishedLecture)
        XCTAssertEqual(f.session.snapshot.incompleteIssues, ["服务器缺少约 1 秒录音未收到"])

        f.session.save(at: f.url, force: true)
        XCTAssertEqual(f.socket.messages.last?.force, true)
        f.socket.receiveDone(saved: true, complete: false, issues: ["failed_segments:1"], failedSegments: ["s1"], acked: 0, docVersion: 1)
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertNil(f.session.snapshot.lectureID)
        XCTAssertFalse(f.session.snapshot.hasUnfinishedLecture)
        XCTAssertEqual(f.session.snapshot.transcript.text, "第一堂课")
        XCTAssertEqual(f.session.snapshot.incompleteIssues, ["有 1 段文稿校正失败"])
        XCTAssertEqual(f.session.snapshot.notice, "已保存到电脑（部分不完整，文稿已保留）")
        XCTAssertTrue(f.socket.closed)
    }

    func testHealthySaveCompletionReportsFullySaved() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "完整文稿。", state: .finalized)], version: 1)
        f.session.pause()
        let pauseEvent = f.socket.messages.last!
        f.socket.receivePaused(eventID: pauseEvent.event_id, docVersion: 1, acked: 0)
        f.session.save(at: f.url)
        f.socket.receiveDone(complete: true, acked: 0, docVersion: 1)
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertEqual(f.session.snapshot.notice, "已完整保存到电脑")
        XCTAssertTrue(f.session.snapshot.incompleteIssues.isEmpty)
        XCTAssertNil(f.session.snapshot.lectureID)
    }

    func testMicrophoneFailureRecordsGapAndPauses() {
        let f = Rig()
        f.begin()
        f.microphone.unavailable = true
        for _ in 0..<5 { f.advance(4); f.socket.emit(.pong) }
        XCTAssertEqual(f.microphone.stops, 1)
        XCTAssertTrue(f.session.snapshot.hasAudioGap)
        let gapMsg = f.socket.messages.first { $0.type == "audio_gap" }
        XCTAssertEqual(gapMsg?.reason, "mic_error")
    }

    func testNetworkLossNeverRestartsMicAndReconnectsToSameLectureID() {
        let f = Rig()
        f.begin()
        let lectureID = f.session.snapshot.lectureID
        f.setDoc([DocSegment(id: "s1", text: "前文", state: .provisional)], version: 1)
        f.session.setVisible(false)
        f.socket.emit(.failed("offline"))
        for _ in 0..<10 { f.microphone.samples(); f.advance(1) }
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 10)
        XCTAssertFalse(f.session.snapshot.splitRecording)
        XCTAssertEqual(f.session.snapshot.lectureID, lectureID)
        f.session.pause()
        f.session.setVisible(true)
        XCTAssertEqual(f.session.snapshot.phase, .paused)
        f.session.commitEdit(baseVersion: 1, original: "前文", edited: "改过的前文")
        XCTAssertEqual(f.session.snapshot.syncState, .pendingSync)
        XCTAssertEqual(f.microphone.starts, 1)
        XCTAssertEqual(f.microphone.stops, 1)
    }

    func testRetryInitialConnectionAndAllowFixingRejectedCredentials() {
        let f = Rig()
        f.session.record(at: f.url)
        f.microphone.samples()
        f.socket.emit(.failed("offline"))
        f.advance(1)
        XCTAssertEqual(f.sockets.count, 2)
        f.socket.emit(.rejected("令牌错误"))
        XCTAssertTrue(f.session.snapshot.canConfigure)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 1)
        XCTAssertEqual(f.session.snapshot.phase, .paused)
        f.session.record(at: f.url)
        f.socket.receiveReady(acked: 0)
        XCTAssertEqual(f.socket.decodedFrames.first?.pcm.count, 32_000)
    }

    func testFailureToOpenDoesNotErasePreviousTranscript() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "上一堂课", state: .finalized)], version: 1)
        f.session.pause()
        f.socket.receivePaused(eventID: f.socket.messages.last?.event_id)
        f.session.discardUnsentAudio()
        f.microphone.unavailable = true
        f.session.record(at: f.url)
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertEqual(f.session.snapshot.transcript.text, "上一堂课")
        XCTAssertEqual(f.sockets.count, 1)
    }

    func testSameHostTokenRefreshUpdatesBoundServerURL() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "课程", state: .provisional)], version: 1)
        f.session.pause()
        f.socket.receivePaused(eventID: f.socket.messages.last?.event_id, docVersion: 1, acked: 0)
        f.socket.emit(.failed("offline"))

        let refreshedURL = URL(string: "ws://localhost:14514/ws?token=refreshed")!
        f.session.checkServerURL(refreshedURL)
        XCTAssertNil(f.session.snapshot.serverMismatchWarning)

        // Resume must connect using the updated token!
        f.session.record(at: refreshedURL)
        XCTAssertEqual(f.connectedURLs.last, refreshedURL)

        // Also verify guardBoundServer updates token on save/syncNow.
        f.session.pause()
        f.socket.receivePaused(eventID: f.socket.messages.last?.event_id, docVersion: 1, acked: 0)
        f.socket.emit(.failed("offline"))
        let saveURL = URL(string: "ws://localhost:14514/ws?token=save_token")!
        f.session.save(at: saveURL)
        XCTAssertEqual(f.connectedURLs.last, saveURL)
    }

    func testInterruptedThenPauseRecordsGapAndClearsInterruptionTimer() {
        let f = Rig()
        f.begin()
        f.microphone.emit?(.interrupted)
        f.advance(12)
        f.session.pause()
        XCTAssertTrue(f.session.snapshot.hasAudioGap)
        let gapIdx = f.socket.actions.firstIndex(of: "audio_gap")
        let pauseIdx = f.socket.actions.firstIndex(of: "pause")
        XCTAssertNotNil(gapIdx)
        XCTAssertEqual(f.socket.messages.first(where: { $0.type == "audio_gap" })?.duration_ms, 12_000)
        XCTAssertEqual(f.socket.messages.first(where: { $0.type == "audio_gap" })?.reason, "interrupted")
        if let gapIdx, let pauseIdx {
            XCTAssertLessThan(gapIdx, pauseIdx, "audio_gap must be queued before pause")
        }

        // Complete pause and resume — must NOT emit a second stale gap!
        if let gap = f.socket.messages.first(where: { $0.type == "audio_gap" }) {
            f.socket.receiveEventAck(eventID: gap.event_id!, eventType: "audio_gap")
        }
        let pauseEvent = f.socket.messages.last { $0.type == "pause" }!
        f.socket.receivePaused(eventID: pauseEvent.event_id, docVersion: 0, acked: 0)
        f.session.record(at: f.url)
        f.microphone.samples()
        let gapCount = f.socket.messages.filter { $0.type == "audio_gap" }.count
        XCTAssertEqual(gapCount, 1)
    }

    func testPostSaveEditableIsFalse() {
        let f = Rig()
        XCTAssertFalse(f.session.snapshot.editable)
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "文稿", state: .provisional)], version: 1)
        XCTAssertTrue(f.session.snapshot.editable)
        f.session.pause()
        f.socket.receivePaused(eventID: f.socket.messages.last?.event_id, docVersion: 1, acked: 0)
        XCTAssertTrue(f.session.snapshot.editable)
        f.session.save(at: f.url)
        f.socket.receiveDone(saved: true, complete: true, acked: 0, docVersion: 1)
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertFalse(f.session.snapshot.transcript.isEmpty)
        XCTAssertFalse(f.session.snapshot.editable, "Post-save idle screen must not offer editing")
    }

    func testSyncNowWhileRetryingAndResumeWhileSyncingWorkCleanly() {
        let f = Rig()
        f.begin()
        f.setDoc([DocSegment(id: "s1", text: "旧", state: .provisional)], version: 1)
        f.session.pause()
        f.socket.receivePaused(eventID: f.socket.messages.last?.event_id, docVersion: 1, acked: 0)
        f.session.commitEdit(baseVersion: 1, original: "旧", edited: "新")
        f.socket.emit(.failed("offline"))
        XCTAssertEqual(f.session.snapshot.connection, .retrying)

        // syncNow must work even while connection == .retrying!
        let countBefore = f.sockets.count
        f.session.syncNow(at: f.url)
        XCTAssertEqual(f.sockets.count, countBefore + 1)
        XCTAssertEqual(f.session.snapshot.connection, .connecting)

        // User taps record() while sync is still opening -> must keep recording and send audio.
        f.session.record(at: f.url)
        let pcm = Data(repeating: 7, count: 32_000)
        f.microphone.samples(32_000)
        f.socket.receiveReady(acked: 0, docVersion: 1, segments: [
            DocSegment(id: "s1", text: "旧", state: .provisional)
        ])
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertEqual(f.session.snapshot.connection, .online)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 1)
        _ = pcm
    }
}
