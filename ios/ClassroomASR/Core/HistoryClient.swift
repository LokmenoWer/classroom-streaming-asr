import Foundation

/// Dedicated, authenticated socket. A history request must never send a
/// recording "start" (which would take over the live lecture's connection).
actor HistoryClient {
    private struct Request: Encodable {
        var type = "history"
        var protocol_version = 2
        var op: String
        var lecture_id: String?
        var revision: String?
        var query: String?
        var filter: String?
        var cursor: String?
        var limit: Int?
        var changes: HistoryChanges?
        var segment_id: String?
        var text: String?
        var start_sample: Int?
        var samples: Int?

        var readOnly: Bool { op == "list" || op == "read" || op == "audio" }
    }
    private struct Envelope: Decodable {
        let type: String
        let op: String?
        let code: String?
        let message: String?
    }
    private let settings: ServerSettings
    private let timeout: UInt64
    private var socket: URLSessionWebSocketTask?
    private var generation = 0
    private var exchanging = false

    init(settings: ServerSettings, timeout: UInt64 = 14_000_000_000) {
        self.settings = settings
        self.timeout = timeout
    }

    deinit { socket?.cancel(with: .normalClosure, reason: nil) }

    func close() {
        generation &+= 1
        socket?.cancel(with: .normalClosure, reason: nil)
        socket = nil
        exchanging = false
    }

    func list(query: String = "", filter: HistoryFilter = .all, cursor: String = "",
              limit: Int = 40) async throws -> HistoryPage {
        let page: HistoryPage = try await json(Request(op: "list", query: query, filter: filter.rawValue,
                                                       cursor: cursor, limit: limit))
        guard page.items.allSatisfy(\.valid), Set(page.items.map(\.id)).count == page.items.count,
              page.total >= page.items.count, page.items.count <= limit else { throw HistoryFailure.malformed }
        return page
    }

    func read(_ id: String) async throws -> HistoryDetail {
        try await detail(Request(op: "read", lecture_id: id))
    }

    func update(_ item: HistoryItem, changes: HistoryChanges) async throws -> HistoryDetail {
        try await detail(Request(op: "update", lecture_id: item.id, revision: item.revision, changes: changes))
    }

    func edit(_ item: HistoryItem, segment: String, text: String) async throws -> HistoryDetail {
        try await detail(Request(op: "edit", lecture_id: item.id, revision: item.revision,
                                 segment_id: segment, text: text))
    }

    func audio(_ item: HistoryItem, from start: Int, count: Int) async throws -> Data {
        guard (0..<item.audio_samples).contains(start), (1...480_000).contains(count) else {
            throw HistoryFailure.audio
        }
        let request = Request(op: "audio", lecture_id: item.id, revision: item.revision,
                              start_sample: start, samples: count)
        let reply = try await exchange(request)
        guard case .data(let wav) = reply else {
            _ = try checked(reply, for: request.op)
            throw HistoryFailure.audio
        }
        let samples = min(count, item.audio_samples - start)
        guard wav.count == 44 + samples * 2, wav.prefix(44) == (try HistoryWAV.header(samples: samples)) else {
            throw HistoryFailure.audio
        }
        return wav
    }

    private func detail(_ request: Request) async throws -> HistoryDetail {
        let result: HistoryDetail = try await json(request)
        guard result.id == request.lecture_id, result.valid else { throw HistoryFailure.malformed }
        return result
    }

    private func json<T: Decodable>(_ request: Request) async throws -> T {
        let data = try checked(await exchange(request), for: request.op)
        guard let value = try? JSONDecoder().decode(T.self, from: data) else { throw HistoryFailure.malformed }
        return value
    }

    private func checked(_ reply: URLSessionWebSocketTask.Message, for op: String) throws -> Data {
        guard case .string(let raw) = reply else { throw HistoryFailure.malformed }
        let data = Data(raw.utf8)
        guard let envelope = try? JSONDecoder().decode(Envelope.self, from: data) else {
            throw HistoryFailure.malformed
        }
        if envelope.type == "error" {
            throw HistoryFailure.server(envelope.code ?? "unknown", envelope.message ?? "读取历史会话失败")
        }
        guard envelope.type == "history", envelope.op == op else { throw HistoryFailure.unsupported }
        return data
    }

    private func open() async throws -> URLSessionWebSocketTask {
        guard settings.validationError == nil, let url = settings.url else { throw HistoryFailure.settings }
        if DevicePairing.isDirectory(url.absoluteString) {
            let pairing = DevicePairing(serverURL: url.absoluteString, accessToken: settings.accessToken)
            return try await PairedDirectory.shared.connect(to: url, pairing: pairing)
        }
        let task = URLSession.shared.webSocketTask(with: URLRequest(url: url, timeoutInterval: 9))
        task.resume()
        return task
    }

    private func exchange(_ request: Request) async throws -> URLSessionWebSocketTask.Message {
        try Task.checkCancellation()
        // Superseding a search closes only this channel. Never let a late
        // response (especially a binary range) satisfy a different request.
        if exchanging { close() }
        exchanging = true
        generation &+= 1
        let current = generation
        defer { if current == generation { exchanging = false } }
        let packet = String(decoding: try JSONEncoder().encode(request), as: UTF8.self)
        let canRetry = socket != nil && request.readOnly
        for attempt in 0...(canRetry ? 1 : 0) {
            try Task.checkCancellation()
            let channel: URLSessionWebSocketTask
            if let existing = socket {
                channel = existing
            } else {
                do { channel = try await open() }
                catch let error as HistoryFailure { throw error }
                catch {
                    if Task.isCancelled || current != generation { throw CancellationError() }
                    throw HistoryFailure.disconnected
                }
                guard current == generation, !Task.isCancelled else {
                    channel.cancel(with: .goingAway, reason: nil)
                    throw CancellationError()
                }
                channel.maximumMessageSize = 8 * 1024 * 1024
                socket = channel
            }
            let deadline = Task { [timeout] in
                do { try await Task.sleep(nanoseconds: timeout) } catch { return }
                channel.cancel(with: .goingAway, reason: nil)
            }
            defer { deadline.cancel() }
            do {
                let reply = try await withTaskCancellationHandler {
                    try await channel.send(.string(packet))
                    return try await channel.receive()
                } onCancel: {
                    channel.cancel(with: .goingAway, reason: nil)
                }
                try Task.checkCancellation()
                guard current == generation else { throw CancellationError() }
                return reply
            } catch {
                let code = channel.closeCode.rawValue
                channel.cancel(with: .goingAway, reason: nil)
                guard current == generation else { throw CancellationError() }
                socket = nil
                try Task.checkCancellation()
                if code == 4401 { throw HistoryFailure.server("auth", "访问令牌不正确，请检查服务器设置。") }
                if code == 1008 || code == 1001 { throw HistoryFailure.unsupported }
                if !canRetry || attempt > 0 { throw HistoryFailure.disconnected }
            }
        }
        throw HistoryFailure.disconnected
    }
}

enum HistoryWAV {
    static func header(samples: Int) throws -> Data {
        guard (0...Int((UInt32.max - 36) / 2)).contains(samples) else { throw HistoryFailure.audio }
        let size = UInt32(samples * 2)
        var out = Data()
        func write(_ value: UInt32) {
            var v = value.littleEndian
            withUnsafeBytes(of: &v) { out.append(contentsOf: $0) }
        }
        out.append(contentsOf: "RIFF".utf8)
        write(36 + size)
        out.append(contentsOf: "WAVEfmt ".utf8)
        write(16)
        write(0x0001_0001) // PCM, mono
        write(16000)
        write(32000)
        write(0x0010_0002) // block alignment, 16 bits
        out.append(contentsOf: "data".utf8)
        write(size)
        return out
    }
}
