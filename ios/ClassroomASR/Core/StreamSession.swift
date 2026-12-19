import Foundation

/// The user's requested operation is independent of the lifetime of a socket.
/// All entry points and callbacks are serialized on the recording queue.
final class StreamSession {
    enum Event {
        case ready
        case text(ServerMessage)
        case disconnected(String)
        case paused(String, confirmed: Bool)
        case done
    }
    typealias Factory = (@escaping (SocketEvent) -> Void) -> StreamSocket

    private enum Goal { case capture, pause, save, closed }
    private enum Link { case offline, opening, writable, draining, paused, saving }

    private let factory: Factory
    private let emit: (Event) -> Void
    private let now: () -> TimeInterval
    private let backlog: PCMBacklog
    private var socket: StreamSocket?
    private var connectionID = 0
    private var goal = Goal.closed
    private var link = Link.offline
    private var outstanding = 0
    private var retryAt: TimeInterval?
    private var retryDelay: TimeInterval = 1
    private var expires: TimeInterval?
    private var nextPing: TimeInterval = 0
    private var pongBy: TimeInterval?
    private var pauseReason = "已暂停"
    private var saveText = ""
    var queuedBytes: Int { backlog.count }

    init(now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
         backlog: PCMBacklog = PCMBacklog(), factory: @escaping Factory, emit: @escaping (Event) -> Void) {
        self.now = now
        self.backlog = backlog
        self.factory = factory
        self.emit = emit
    }

    func start() {
        guard goal == .closed else { return }
        goal = .capture
        connect()
    }

    func append(_ pcm: Data) {
        guard goal == .capture, !pcm.isEmpty else { return }
        do { try backlog.append(pcm) }
        catch { suspend("暂存录音失败，请检查剩余空间后继续"); return }
        pump()
    }

    func pause(reason: String = "已暂停") {
        guard goal == .capture else { return }
        goal = .pause
        pauseReason = reason
        if link == .writable { pump() }
        else { suspend(reason + "，联网后可继续或保存") }
    }

    func resume(text: String) {
        guard goal == .pause, link == .paused || link == .offline else { return }
        goal = .capture
        if link == .paused {
            link = .opening
            expires = now() + 20
            socket?.command("resume", text: text)
        } else { connect() }
    }

    func save(text: String) {
        guard goal == .pause, link == .paused || link == .offline else { return }
        goal = .save
        saveText = text
        if link == .paused { commit() }
        else { connect() }
    }

    func close() {
        goal = .closed
        disconnect()
        backlog.clear()
    }

    func tick() {
        let time = now()
        if let retryAt, time >= retryAt { connect(); return }
        guard socket != nil else { return }
        if let expires, time >= expires { lost("服务器响应超时"); return }
        if let pongBy, time >= pongBy { lost("连接心跳超时"); return }
        guard link != .opening, pongBy == nil, time >= nextPing else { return }
        pongBy = time + 10
        socket?.ping()
    }

    private func connect() {
        disconnect()
        let id = connectionID
        link = .opening
        expires = now() + 20
        socket = factory { [weak self] event in
            guard let self, self.connectionID == id else { return }
            self.handle(event)
        }
        // The server binds resume to one socket. A replacement always starts
        // a new WAV, even when the local transcript spans several connections.
        socket?.open()
    }

    private func disconnect() {
        connectionID += 1
        socket?.close()
        socket = nil
        link = .offline
        retryAt = nil
        expires = nil
        pongBy = nil
        outstanding = 0
    }

    private func suspend(_ reason: String) {
        disconnect()
        goal = .pause
        emit(.paused(reason, confirmed: false))
    }

    private func lost(_ reason: String) {
        switch goal {
        case .capture:
            disconnect()
            retryAt = now() + retryDelay
            retryDelay = min(15, retryDelay * 2)
            emit(.disconnected(reason))
        case .pause:
            suspend("已暂停，连接已断开，联网后可继续或保存")
        case .save:
            suspend("保存未确认，请联网后重试")
        case .closed: break
        }
    }

    private func pump() {
        guard link == .writable, outstanding == 0 else { return }
        if queuedBytes > 0 {
            // One outstanding packet. Keep its bytes until completion so a
            // failed write can be retried in order on the next connection.
            do {
                let packet = try backlog.peek(PCMBacklog.bytesPerSecond)
                outstanding = packet.count
                expires = now() + 15
                socket?.send(packet)
            } catch { suspend("无法读取暂存录音，请重试") }
        } else if goal == .pause || goal == .save {
            link = .draining
            expires = now() + 120
            socket?.command("pause", text: nil)
        }
    }

    private func commit() {
        link = .saving
        expires = now() + 30
        socket?.command("save", text: saveText)
    }

    private func handle(_ event: SocketEvent) {
        switch event {
        case .failed(let reason): lost(reason)
        case .rejected(let reason): suspend(reason)
        case .sent:
            guard outstanding > 0 else { return }
            backlog.consume(outstanding)
            outstanding = 0
            expires = nil
            pump()
        case .pong:
            pongBy = nil
            nextPing = now() + 10
        case .received(let packet): receive(packet)
        }
    }

    private func receive(_ packet: ServerMessage) {
        switch (link, packet.type) {
        case (.opening, "ready"):
            link = .writable
            expires = nil
            retryDelay = 1
            nextPing = now() + 10
            if goal == .capture { emit(.ready) }
            if goal == .save && queuedBytes == 0 { commit() }
            else { pump() }
        case (.writable, "text"), (.draining, "text"):
            if goal == .save, packet.stage == "corrected" { saveText += packet.text ?? "" }
            emit(.text(packet))
        case (.draining, "paused"):
            expires = nil
            link = .paused
            if goal == .save { commit() }
            else { emit(.paused(pauseReason, confirmed: true)) }
        case (.saving, "done"):
            close()
            emit(.done)
        case (_, "error"): suspend(packet.message ?? "转录服务拒绝了请求")
        default: break
        }
    }
}
