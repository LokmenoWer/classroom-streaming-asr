import Foundation

/// A recording outlives any single WebSocket. The server binds resume to a
/// socket, so replacement sockets always handshake with start, never resume.
@MainActor
final class StreamSession {
    enum Event {
        case ready
        case text(ServerMessage)
        case disconnected(String)
        case paused(String, confirmed: Bool)
        case done
        case failed(String)
    }
    typealias Factory = (@escaping (SocketEvent) -> Void) -> StreamSocket
    private enum Intent { case start, record, pause, resume, save }
    private enum Phase { case offline, handshake, streaming, flushing, paused, saving }

    private let factory: Factory
    private let emit: (Event) -> Void
    private let now: () -> TimeInterval
    private var socket: StreamSocket?
    private var epoch = 0
    private var phase = Phase.offline
    private var intent = Intent.start
    private var deadline: TimeInterval?
    private var nextPing: TimeInterval = 0
    private var pongDue: TimeInterval?
    private var backoff: TimeInterval = 1
    private var savedText = ""
    private var pauseReason = "已暂停"

    // Keep the head until the send completes. A transport completion is not
    // an ASR acknowledgement. The protocol cannot deduplicate ambiguous sends.
    private var pending = Data()
    private var inFlight = 0
    static let capacity = 32_000 * 120
    var queuedBytes: Int { pending.count }

    init(now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
         factory: @escaping Factory, emit: @escaping (Event) -> Void) {
        self.now = now
        self.factory = factory
        self.emit = emit
    }

    func start() {
        disconnect()
        phase = .handshake
        deadline = now() + 20
        let attempt = epoch
        socket = factory { [weak self] event in
            guard let self, self.epoch == attempt else { return }
            self.receive(event)
        }
        socket?.open()
    }

    func append(_ data: Data) {
        guard intent == .record, !data.isEmpty else { return }
        guard data.count <= Self.capacity - pending.count else {
            detach("网络积压已达两分钟，已暂停，请联网后继续或保存")
            return
        }
        pending.append(data)
        pump()
    }

    func pause(reason: String = "已暂停") {
        guard intent == .record else { return }
        intent = .pause
        pauseReason = reason
        if phase == .streaming { pump() }
        else { detach(reason + "，联网后可继续或保存") }
    }

    func resume(text: String) {
        intent = .resume
        if phase == .paused {
            phase = .handshake
            deadline = now() + 20
            socket?.command("resume", text: text)
        } else { start() }
    }

    func save(text: String) {
        savedText = text
        intent = .save
        if phase == .paused { sendSave() }
        else { start() }
    }

    func tick() {
        let time = now()
        if let deadline, time >= deadline {
            if phase == .offline { start() }
            else { lost("服务器响应超时") }
            return
        }
        guard phase == .streaming || phase == .paused || phase == .flushing else { return }
        if let pongDue {
            if time >= pongDue { lost("连接心跳超时") }
        } else if time >= nextPing {
            pongDue = time + 10
            socket?.ping()
        }
    }

    func close() {
        disconnect()
        pending.removeAll()
    }

    private func disconnect() {
        epoch += 1
        socket?.close()
        socket = nil
        phase = .offline
        deadline = nil
        pongDue = nil
        inFlight = 0
    }

    private func detach(_ reason: String) {
        disconnect()
        intent = .pause
        emit(.paused(reason, confirmed: false))
    }

    private func lost(_ message: String, retry: Bool = true) {
        disconnect()
        switch intent {
        case .start:
            emit(.failed(message))
        case .record where retry:
            deadline = now() + backoff
            backoff = min(15, backoff * 2)
            emit(.disconnected(message))
        case .save:
            detach("保存未确认，请重试：" + message)
        default:
            detach("已暂停，文稿保留在本机：" + message)
        }
    }

    private func pump() {
        guard phase == .streaming, inFlight == 0 else { return }
        if !pending.isEmpty {
            inFlight = min(32_000, pending.count)
            deadline = now() + 15
            socket?.send(Data(pending.prefix(inFlight)))
        } else if intent == .pause || intent == .save {
            phase = .flushing
            deadline = now() + 120
            socket?.command("pause", text: nil)
        }
    }

    private func sendSave() {
        phase = .saving
        deadline = now() + 30
        socket?.command("save", text: savedText)
    }

    private func receive(_ event: SocketEvent) {
        switch event {
        case .failed(let message): lost(message)
        case .rejected(let message): lost(message, retry: false)
        case .pong:
            pongDue = nil
            nextPing = now() + 10
        case .sent:
            guard inFlight > 0 else { return }
            pending.removeFirst(inFlight)
            inFlight = 0
            deadline = nil
            pump()
        case .received(let message):
            switch message.type {
            case "ready" where phase == .handshake:
                deadline = nil
                nextPing = now() + 10
                backoff = 1
                phase = .streaming
                if intent == .save {
                    if pending.isEmpty { sendSave(); return }
                } else {
                    intent = .record
                    emit(.ready)
                }
                pump()
            case "text" where phase == .streaming || phase == .flushing:
                if intent == .save, message.stage == "corrected" {
                    savedText += message.text ?? ""
                }
                emit(.text(message))
            case "paused" where phase == .flushing:
                deadline = nil
                phase = .paused
                if intent == .save { sendSave() }
                else { emit(.paused(pauseReason, confirmed: true)) }
            case "done" where phase == .saving:
                close()
                emit(.done)
            case "error":
                lost(message.message ?? "识别服务错误", retry: false)
            default: break
            }
        }
    }
}
