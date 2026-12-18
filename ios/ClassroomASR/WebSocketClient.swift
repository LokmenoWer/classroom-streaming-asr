import Foundation

final class WebSocketClient: NSObject, URLSessionWebSocketDelegate {
    enum Event {
        case message([String: Any])
        case failure(String)
        case closed(String)
    }

    private let onEvent: (Event) -> Void
    private var session: URLSession!
    private var task: URLSessionWebSocketTask?

    init(onEvent: @escaping (Event) -> Void) {
        self.onEvent = onEvent
        super.init()
        session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
    }

    func connect(serverURL: String, token: String) throws {
        guard var components = URLComponents(string: serverURL) else {
            throw NSError(domain: "ClassroomASR.Network", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "服务器地址错误"])
        }
        var query = components.queryItems ?? []
        query.append(URLQueryItem(name: "token", value: token))
        components.queryItems = query
        guard let url = components.url else {
            throw NSError(domain: "ClassroomASR.Network", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "服务器地址错误"])
        }
        let task = session.webSocketTask(with: url)
        self.task = task
        task.resume()
        receiveNext()
        try sendJSON(["type": "start", "sample_rate": 16_000, "channels": 1, "encoding": "pcm16", "compact_text": true])
    }

    func sendJSON(_ object: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: object)
        guard let text = String(data: data, encoding: .utf8) else { return }
        task?.send(.string(text)) { [weak self] error in
            if let error { self?.onEvent(.failure(error.localizedDescription)) }
        }
    }

    func sendPCM(_ data: Data) {
        task?.send(.data(data)) { [weak self] error in
            if let error { self?.onEvent(.failure(error.localizedDescription)) }
        }
    }

    func close() {
        task?.cancel(with: .normalClosure, reason: Data("完成".utf8))
        session?.finishTasksAndInvalidate()
    }

    func cancel() {
        task?.cancel()
        session?.invalidateAndCancel()
    }

    private func receiveNext() {
        task?.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(let message):
                switch message {
                case .string(let text):
                    if let data = text.data(using: .utf8),
                       let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                        self.onEvent(.message(object))
                    } else {
                        self.onEvent(.failure("服务端返回了无法解析的数据"))
                    }
                case .data(let data):
                    if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                        self.onEvent(.message(object))
                    }
                @unknown default:
                    break
                }
                self.receiveNext()
            case .failure(let error):
                self.onEvent(.failure(error.localizedDescription))
            }
        }
    }

    func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask,
                    didCloseWith closeCode: URLSessionWebSocketTask.CloseCode, reason: Data?) {
        let text = reason.flatMap { String(data: $0, encoding: .utf8) } ?? "连接已断开"
        onEvent(.closed(text))
    }
}
