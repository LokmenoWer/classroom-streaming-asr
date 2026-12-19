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
    let url = URL(string: "ws://localhost/ws")!
    var sockets: [FakeSocket] = []
    var socket: FakeSocket { sockets.last! }
    var displayed: [RecordingSnapshot] = []
    lazy var session = RecordingSession(microphone: microphone, now: { [unowned self] in self.time },
        connect: { [unowned self] _, handler in
            XCTAssertGreaterThan(self.microphone.starts, 0, "Activate the microphone before opening the network")
            let socket = FakeSocket(handler)
            self.sockets.append(socket)
            return socket
        }, publish: { [unowned self] in self.displayed.append($0) })

    func begin() { session.record(at: url); socket.receive("ready") }
    func advance(_ seconds: Double) { time += seconds; session.tick() }
    func correct(_ text: String) { socket.emit(.received(ServerMessage(type: "text", stage: "corrected", text: text))) }
}

final class RecordingSessionTests: XCTestCase {
    func testSwitchAppsBeforeReadyKeepsRecordingUploadingAndReceiving() {
        let f = Rig()
        f.session.record(at: f.url)
        f.session.setVisible(false)
        let initial = f.displayed.count
        f.microphone.samples(16_000)
        XCTAssertTrue(f.socket.frames.isEmpty)
        f.socket.receive("ready")
        XCTAssertEqual(f.socket.frames.first?.count, 16_000)
        f.socket.emit(.sent)
        for _ in 0..<60 {
            f.microphone.samples()
            f.socket.emit(.sent)
            f.advance(1)
            f.socket.emit(.pong)
        }
        f.correct("后台识别")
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

    func testPauseSendsConverterTailBeforeControlMessage() {
        let f = Rig()
        f.begin()
        f.microphone.samples(31_980)
        f.microphone.tail = Data(repeating: 3, count: 20)
        f.session.pause()
        f.socket.emit(.sent)
        XCTAssertEqual(f.socket.frames.last, f.microphone.tail)
        XCTAssertEqual(f.session.snapshot.elapsed, 1)
        XCTAssertFalse(f.socket.actions.contains("pause"))
        f.socket.emit(.sent)
        XCTAssertEqual(f.socket.actions.last, "pause")
    }

    func testActualInterruptionWaitsForSystemAndDoesNotCountSilence() {
        let f = Rig()
        f.begin()
        f.microphone.samples()
        f.socket.emit(.sent)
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
        XCTAssertEqual(f.session.snapshot.elapsed, 2)
        XCTAssertFalse(f.socket.actions.contains("pause"))
    }

    func testManualPauseInvalidatesInterruptionAndOldFramesEvenAfterResume() {
        let f = Rig()
        f.begin()
        let old = f.microphone.emit!
        old(.interrupted)
        f.session.pause()
        f.socket.receive("paused")
        old(.interruptionEnded(resume: true))
        XCTAssertEqual(f.session.snapshot.phase, .paused)
        f.session.record(at: f.url)
        old(.samples(Data(count: 32_000)))
        old(.interrupted)
        f.socket.receive("ready")
        XCTAssertEqual(f.session.snapshot.elapsed, 0)
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertEqual(f.microphone.repairs, 0)
        XCTAssertEqual(f.microphone.starts, 2)
    }

    func testStopIfSystemDeclinesResumeOrResetsMediaServices() {
        for reason in [MicrophoneEvent.interruptionEnded(resume: false), .servicesReset] {
            let f = Rig()
            f.begin()
            f.microphone.emit?(.interrupted)
            f.microphone.emit?(reason)
            XCTAssertEqual(f.socket.actions.last, "pause")
            f.socket.receive("paused")
            f.session.setVisible(true)
            XCTAssertEqual(f.session.snapshot.phase, .paused)
            XCTAssertEqual(f.microphone.stops, 1)
            XCTAssertEqual(f.microphone.repairs, 0)
        }
    }

    func testHealthyRouteChangeNeedsNoRestartButStalledRouteRecovers() {
        let f = Rig()
        f.begin()
        f.microphone.emit?(.inputChanged)
        f.microphone.samples()
        f.advance(0.6)
        XCTAssertEqual(f.microphone.repairs, 0)
        f.microphone.emit?(.inputChanged)
        f.advance(0.6)
        XCTAssertEqual(f.microphone.repairs, 1)
        f.microphone.samples()
        f.advance(3)
        XCTAssertEqual(f.microphone.repairs, 2)
        f.microphone.samples()
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertEqual(f.microphone.stops, 0)
    }

    func testMicrophoneFailureDoesNotLeaveAnInfiniteRecordingIndicator() {
        let f = Rig()
        f.begin()
        f.microphone.unavailable = true
        for _ in 0..<5 { f.advance(4); f.socket.emit(.pong) }
        XCTAssertEqual(f.microphone.stops, 1)
        XCTAssertEqual(f.session.snapshot.elapsed, 0)
        XCTAssertEqual(f.socket.actions.last, "pause")
        f.socket.receive("paused")
        XCTAssertEqual(f.session.snapshot.phase, .paused)
    }

    func testNetworkLossNeverRestartsTheMicrophoneOrOverwritesEdits() {
        let f = Rig()
        f.begin()
        f.correct("前文")
        f.session.setVisible(false)
        f.socket.emit(.failed("offline"))
        for _ in 0..<150 { f.microphone.samples(); f.advance(1) }
        XCTAssertEqual(f.session.snapshot.phase, .recording)
        XCTAssertEqual(f.session.snapshot.queuedSeconds, 150)
        f.session.pause()
        f.session.setVisible(true)
        XCTAssertEqual(f.session.snapshot.phase, .paused)
        f.session.edit(original: "前文", replacement: "改过的前文")
        f.session.save(at: f.url)
        f.socket.receive("ready")
        for _ in 0..<150 { f.socket.emit(.sent) }
        f.correct("补发")
        f.socket.receive("paused")
        XCTAssertEqual(f.socket.saved, "改过的前文补发")
        f.socket.receive("done")
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertEqual(f.session.snapshot.transcript.text, "改过的前文补发")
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
        f.socket.receive("ready")
        XCTAssertEqual(f.socket.frames.first?.count, 32_000)
    }

    func testFailureToOpenDoesNotErasePreviousTranscript() {
        let f = Rig()
        f.begin()
        f.correct("上一堂课")
        f.session.pause()
        f.socket.receive("paused")
        f.session.discardUnsentAudio()
        f.microphone.unavailable = true
        f.session.record(at: f.url)
        XCTAssertEqual(f.session.snapshot.phase, .idle)
        XCTAssertEqual(f.session.snapshot.transcript.text, "上一堂课")
        XCTAssertEqual(f.sockets.count, 1)
    }
}
