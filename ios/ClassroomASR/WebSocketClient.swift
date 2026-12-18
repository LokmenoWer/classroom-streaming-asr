import Foundation

struct ServerMessage: Decodable {
    let type: String
    var stage: String?
    var text: String?
    var pending_text: String?
    var draft_text: String?
    var message: String?
}

enum SocketEvent {
    case received(ServerMessage)
    case failed(String)
    case rejected(String)
    case sent
    case pong
}

@MainActor
protocol StreamSocket: AnyObject {
    func open()
    func command(_ type: String, text: String?)
    func send(_ data: Data)
    func ping()
    func close()
}

// Each instance owns exactly one task. All callbacks enter the same isolation
// domain as the session, including send completions from an obsolete task.
@MainActor
final class WebSocketClient: StreamSocket {
    private let task: URLSessionWebSocketTask
    private let emit: (SocketEvent) -> Void
    private var reader: Task<Void, Never>?

    init(url: URL, emit: @escaping (SocketEvent) -> Void) {
        task = URLSession.shared.webSocketTask(with: url)
        self.emit = emit
    }

    func open() {
        task.resume()
        reader = Task { [weak self, task] in
            do {
                while !Task.isCancelled {
                    let data: Data
                    switch try await task.receive() {
                    case .data(let bytes): data = bytes
                    case .string(let text): data = Data(text.utf8)
                    @unknown default: throw URLError(.cannotParseResponse)
                    }
                    let message = try JSONDecoder().decode(ServerMessage.self, from: data)
                    self?.emit(.received(message))
                }
            } catch is DecodingError {
                self?.emit(.rejected("服务器返回了无效消息"))
            } catch {
                self?.failed(error)
            }
        }
        command("start", text: nil)
    }

    func command(_ type: String, text: String?) {
        var payload: [String: Any] = ["type": type]
        if type == "start" {
            payload["sample_rate"] = 16000
            payload["channels"] = 1
            payload["encoding"] = "pcm16"
            payload["compact_text"] = true
        }
        payload["text"] = text
        do {
            let data = try JSONSerialization.data(withJSONObject: payload)
            write(.string(String(decoding: data, as: UTF8.self)))
        } catch { emit(.rejected(error.localizedDescription)) }
    }

    func send(_ data: Data) { write(.data(data)) }

    private func write(_ message: URLSessionWebSocketTask.Message) {
        task.send(message) { [weak self] error in
            Task { @MainActor in
                if let error { self?.failed(error) }
                else if case .data = message { self?.emit(.sent) }
            }
        }
    }

    func ping() {
        task.sendPing { [weak self] error in
            Task { @MainActor in
                if let error { self?.failed(error) }
                else { self?.emit(.pong) }
            }
        }
    }

    private func failed(_ error: Error) {
        if task.closeCode.rawValue == 4401 {
            emit(.rejected("访问令牌错误"))
        } else {
            emit(.failed(error.localizedDescription))
        }
    }

    func close() {
        reader?.cancel()
        task.cancel(with: .normalClosure, reason: nil)
    }
}
