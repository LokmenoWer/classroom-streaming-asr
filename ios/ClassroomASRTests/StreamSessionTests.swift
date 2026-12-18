import XCTest
@testable import ClassroomASR

@MainActor
private final class FakeSocket: StreamSocket {
    let emit: (SocketEvent) -> Void
    var actions = [String]()
    var frames = [Data]()
    var saved: String?

    init(_ emit: @escaping (SocketEvent) -> Void) { self.emit = emit }
    func open() { actions.append("start") }
    func command(_ type: String, text: String?) {
        actions.append(type)
        if type == "save" { saved = text }
    }
    func send(_ data: Data) { frames.append(data) }
    func ping() { actions.append("ping") }
    func close() { actions.append("close") }
    func receive(_ type: String) { emit(.received(ServerMessage(type: type))) }
}

@MainActor
private final class Fixture {
    var time: TimeInterval = 0
    var sockets = [FakeSocket]()
    var current: FakeSocket { sockets.last! }
    var events = [StreamSession.Event]()
    lazy var stream = StreamSession(now: { [unowned self] in self.time }, factory: { [unowned self] callback in
        let socket = FakeSocket(callback)
        self.sockets.append(socket)
        return socket
    }, emit: { [unowned self] in self.events.append($0) })

    init() {
        stream.start()
        current.receive("ready")
    }

    func advance(_ seconds: TimeInterval) {
        time += seconds
        stream.tick()
    }
}

final class StreamSessionTests: XCTestCase {
    @MainActor func testReconnectPreservesOrderAndIgnoresStaleCompletions() async {
        let f = Fixture()
        let old = f.current
        f.stream.append(Data([1]))
        old.emit(.failed("offline"))
        f.stream.append(Data([2]))
        f.advance(1)
        XCTAssertEqual(f.current.actions, ["start"])
        XCTAssertTrue(f.current.frames.isEmpty)
        f.current.receive("ready")
        old.emit(.sent)
        old.emit(.failed("obsolete"))
        XCTAssertEqual(f.stream.queuedBytes, 2)
        XCTAssertEqual(f.current.frames, [Data([1, 2])])
        f.stream.append(Data([3]))
        f.current.emit(.sent)
        XCTAssertEqual(f.current.frames.last, Data([3]))
        f.current.emit(.sent)
        XCTAssertEqual(f.stream.queuedBytes, 0)
    }

    @MainActor func testPauseWaitsForLastFrameAndResumeReusesSocket() async {
        let f = Fixture()
        f.stream.append(Data([1]))
        f.stream.pause()
        XCTAssertEqual(f.current.actions, ["start"])
        f.current.emit(.sent)
        f.current.receive("paused")
        f.stream.resume(text: "已编辑")
        f.current.receive("ready")
        XCTAssertEqual(f.current.actions, ["start", "pause", "resume"])
    }

    @MainActor func testOfflineSaveFlushesBeforeSendingCompleteText() async {
        let f = Fixture()
        f.current.emit(.failed("offline"))
        f.stream.append(Data([1, 2]))
        f.stream.pause()
        f.advance(60)
        XCTAssertEqual(f.sockets.count, 1)
        f.stream.save(text: "原文")
        f.current.receive("ready")
        f.current.emit(.sent)
        f.current.emit(.received(ServerMessage(type: "text", stage: "corrected", text: "补发")))
        f.current.receive("paused")
        XCTAssertEqual(f.current.actions, ["start", "pause", "save"])
        XCTAssertEqual(f.current.saved, "原文补发")
        f.current.receive("done")
        guard case .done = f.events.last else { return XCTFail() }
    }

    @MainActor func testHalfOpenSocketAndHandshakeTimeoutBackOff() async {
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

    @MainActor func testFullQueuePausesWithoutDiscardingBacklog() async {
        let f = Fixture()
        f.current.emit(.failed("offline"))
        f.stream.append(Data(count: StreamSession.capacity))
        f.stream.append(Data(count: 2))
        XCTAssertEqual(f.stream.queuedBytes, StreamSession.capacity)
        guard case .paused(_, false) = f.events.last else { return XCTFail() }
        f.advance(30)
        XCTAssertEqual(f.sockets.count, 1)
    }

    @MainActor func testPausedDisconnectNeverRestartsMicrophone() async {
        let f = Fixture()
        f.stream.pause()
        f.current.receive("paused")
        f.current.emit(.failed("offline"))
        f.advance(30)
        XCTAssertEqual(f.sockets.count, 1)
        f.stream.resume(text: "课堂")
        XCTAssertEqual(f.current.actions, ["start"])
        f.current.receive("ready")
        guard case .ready = f.events.last else { return XCTFail() }
    }
}
