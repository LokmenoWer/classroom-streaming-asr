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
    case sent
    case pong
    case failed(String)
    case rejected(String)
}

protocol StreamSocket: AnyObject {
    func open()
    func command(_ type: String, text: String?)
    func send(_ data: Data)
    func ping()
    func close()
}

private struct Request: Encodable {
    let type: String
    let text: String?
    let sample_rate: Int?
    let channels: Int?
    let encoding: String?
    let compact_text: Bool?

    init(type: String, text: String?) {
        self.type = type
        self.text = text
        sample_rate = type == "start" ? 16_000 : nil
        channels = type == "start" ? 1 : nil
        encoding = type == "start" ? "pcm16" : nil
        compact_text = type == "start" ? true : nil
    }
}

/// Deliver every completion, including errors, on the recording queue.
final class WebSocketClient: StreamSocket {
    private let task: URLSessionWebSocketTask
    private let queue: DispatchQueue
    private let emit: (SocketEvent) -> Void
    private var closed = false

    init(url: URL, queue: DispatchQueue, emit: @escaping (SocketEvent) -> Void) {
        self.queue = queue
        self.emit = emit
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        task = URLSession.shared.webSocketTask(with: request)
    }

    func open() {
        task.resume()
        read()
        command("start", text: nil)
    }

    func command(_ type: String, text: String?) {
        do {
            let data = try JSONEncoder().encode(Request(type: type, text: text))
            write(.string(String(decoding: data, as: UTF8.self)))
        } catch { emit(.rejected("无法编码转录指令")) }
    }

    func send(_ data: Data) { write(.data(data)) }

    private func write(_ message: URLSessionWebSocketTask.Message) {
        task.send(message) { [weak self, queue] error in
            queue.async { [weak self] in
                guard let self, !self.closed else { return }
                if let error { self.fail(error) }
                else if case .data = message { self.emit(.sent) }
            }
        }
    }

    private func read() {
        task.receive { [weak self, queue] result in
            queue.async { [weak self] in
                guard let self, !self.closed else { return }
                do {
                    let body: Data
                    switch try result.get() {
                    case .string(let value): body = Data(value.utf8)
                    case .data(let data): body = data
                    @unknown default: throw URLError(.cannotDecodeContentData)
                    }
                    let packet = try JSONDecoder().decode(ServerMessage.self, from: body)
                    self.emit(.received(packet))
                    if !self.closed { self.read() }
                } catch is DecodingError {
                    self.emit(.rejected("服务器响应格式无法识别"))
                } catch { self.fail(error) }
            }
        }
    }

    func ping() {
        task.sendPing { [weak self, queue] error in
            queue.async { [weak self] in
                guard let self, !self.closed else { return }
                if let error { self.fail(error) }
                else { self.emit(.pong) }
            }
        }
    }

    private func fail(_ error: Error) {
        if task.closeCode.rawValue == 4401 { emit(.rejected("访问令牌错误，请检查服务器设置")) }
        else { emit(.failed(error.localizedDescription)) }
    }

    func close() {
        closed = true
        task.cancel(with: .normalClosure, reason: nil)
    }
}
