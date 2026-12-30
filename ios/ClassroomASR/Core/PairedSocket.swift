import CryptoKit
import Foundation

/// The lookup service is a directory, not the audio destination. Neither
/// its response metadata nor a hostname alone can authorize uploading audio.
struct PairedEndpoint: Decodable {
    let version: Int
    let url: String
    let token: String
    let proof: Data
    let issued: Int

    enum PairError: Error { case directory, profile, host, proof }

    private struct Record: Decodable {
        struct File: Decodable {
            let content: String
            let truncated: Bool?
        }
        let files: [String: File]
    }

    static func envelope(_ data: Data) throws -> Data {
        guard data.count < 256 * 1024,
              let file = try JSONDecoder().decode(Record.self, from: data).files["endpoint.txt"],
              file.truncated != true, file.content.utf8.count < 4096,
              let sealed = Data(base64Encoded: file.content.trimmingCharacters(in: .whitespacesAndNewlines))
        else { throw PairError.directory }
        return sealed
    }

    static func open(_ envelope: Data, for pairing: DevicePairing) throws -> PairedEndpoint {
        guard pairing.directory != nil, let key = Data(base64Encoded: pairing.accessToken),
              envelope.count < 4096 else { throw PairError.profile }
        let plain = try AES.GCM.open(
            AES.GCM.SealedBox(combined: envelope), using: SymmetricKey(data: key),
            authenticating: Data("ClassroomASR pairing v1".utf8)
        )
        let endpoint = try JSONDecoder().decode(Self.self, from: plain)
        guard endpoint.version == 1, endpoint.issued > 0,
              endpoint.proof.count == 32,
              endpoint.url.range(of: #"\Awss://[a-z0-9-]{1,100}\.trycloudflare\.com/ws\z"#,
                                 options: .regularExpression) != nil,
              endpoint.token.range(of: #"\A[A-Za-z0-9_-]{32}\z"#, options: .regularExpression) != nil
        else { throw PairError.host }
        return endpoint
    }

    func verifies(_ response: String, for challenge: String) -> Bool {
        guard let data = Data(base64Encoded: response), data.count == 32 else { return false }
        return HMAC<SHA256>.isValidAuthenticationCode(
            data, authenticating: Data(challenge.utf8), using: SymmetricKey(data: proof)
        )
    }

    func connect() async throws -> URLSessionWebSocketTask {
        guard let address = URL(string: url) else { throw PairError.host }
        var request = URLRequest(url: address, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 7)
        request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
        let task = URLSession.shared.webSocketTask(with: request)
        // A stale tunnel can accept the upgrade without answering the proof.
        // Leave time for the directory and a second handshake before opening times out.
        let deadline = Task {
            do { try await Task.sleep(nanoseconds: 5_500_000_000) }
            catch { return }
            task.cancel(with: .goingAway, reason: nil)
        }
        defer { deadline.cancel() }
        return try await withTaskCancellationHandler {
            do {
                try Task.checkCancellation()
                task.resume()
                // Even a cached address must prove it still belongs to this
                // Mac before it sees a lecture ID, transcript, or any audio.
                let nonce = SymmetricKey(size: .bits256).withUnsafeBytes {
                    $0.map { String(format: "%02x", $0) }.joined()
                }
                try await task.send(.string(nonce))
                guard case .string(let answer) = try await task.receive(),
                      verifies(answer, for: nonce) else { throw PairError.proof }
                try Task.checkCancellation()
                return task
            } catch {
                task.cancel(with: .goingAway, reason: nil)
                throw error
            }
        } onCancel: {
            task.cancel(with: .goingAway, reason: nil)
        }
    }
}

actor PairedDirectory {
    static let shared = PairedDirectory()
    struct Retry {
        private var last: Date?
        private var delay: TimeInterval = 0

        mutating func begin(at now: Date) -> Bool {
            if let last {
                let elapsed = now.timeIntervalSince(last)
                if elapsed >= 0, elapsed < delay { return false }
                if elapsed > 180 || elapsed < 0 { delay = 0 }
            }
            last = now
            delay = min(90, max(12, delay * 2))
            return true
        }
    }
    private var retries: [URL: Retry] = [:]
    private let session = URLSession(configuration: .ephemeral)

    private func lookup(_ directory: URL) async throws -> Data {
        let url = directory.appending(queryItems: [URLQueryItem(name: "r", value: UUID().uuidString)])
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 6)
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue("no-cache", forHTTPHeaderField: "Cache-Control")
        request.setValue("ClassroomASR/1.4", forHTTPHeaderField: "User-Agent")
        let (data, response) = try await session.data(for: request)
        guard response.url?.host == directory.host, (response as? HTTPURLResponse)?.statusCode == 200
        else { throw PairedEndpoint.PairError.directory }
        return try PairedEndpoint.envelope(data)
    }

    func connect(to directory: URL, pairing: DevicePairing) async throws -> URLSessionWebSocketTask {
        guard pairing.directory == directory else { throw PairedEndpoint.PairError.profile }
        let cacheKey = "paired_link_" + directory.lastPathComponent
        let cached = UserDefaults.standard.data(forKey: cacheKey)
        var attemptedCache = false
        if let cached, let endpoint = try? PairedEndpoint.open(cached, for: pairing) {
            attemptedCache = true
            if let verified = try? await endpoint.connect() {
                retries[directory] = nil
                return verified
            }
        }
        try Task.checkCancellation()
        // Failed connections use the normal stream backoff. Avoid a directory
        // request on every attempt while the Mac is powered off.
        guard retries[directory, default: Retry()].begin(at: Date()) else {
            throw PairedEndpoint.PairError.directory
        }
        let sealed = try await lookup(directory)
        try Task.checkCancellation()
        if attemptedCache && sealed == cached { throw PairedEndpoint.PairError.directory }
        let verified = try await PairedEndpoint.open(sealed, for: pairing).connect()
        UserDefaults.standard.set(sealed, forKey: cacheKey)
        retries[directory] = nil
        return verified
    }
}

/// StreamSession starts capturing immediately. It queues the PCM until the
/// server confirms "ready", including during asynchronous endpoint lookup.
// All mutable state belongs to the recording queue. The async lookup captures
// immutable inputs and dispatches both success and failure back to that queue.
final class PairedSocket: StreamSocket, @unchecked Sendable {
    private let directory: URL
    private let queue: DispatchQueue
    private let emit: (SocketEvent) -> Void
    private var pending: Task<Void, Never>?
    private var socket: WebSocketClient?
    private var closed = false

    init(directory: URL, queue: DispatchQueue, emit: @escaping (SocketEvent) -> Void) {
        self.directory = directory
        self.queue = queue
        self.emit = emit
    }

    func open(_ start: ClientMessage) {
        pending = Task { [weak self, queue, directory] in
            do {
                guard let pairing = DevicePairing.load(), pairing.directory == directory
                else { throw PairedEndpoint.PairError.profile }
                let verified = try await PairedDirectory.shared.connect(to: directory, pairing: pairing)
                queue.async { [weak self] in
                    guard let self, !self.closed else {
                        verified.cancel(with: .goingAway, reason: nil)
                        return
                    }
                    let stream = WebSocketClient(verifiedTask: verified, queue: queue, emit: self.emit)
                    self.socket = stream
                    stream.open(start)
                }
            } catch {
                guard !Task.isCancelled else { return }
                queue.async { [weak self] in
                    guard let self, !self.closed else { return }
                    self.emit(.failed("暂时连不上配对的 Mac，请确认电脑已启动跨网转录"))
                }
            }
        }
    }

    func send(_ message: ClientMessage) { socket?.send(message) }
    func sendAudio(_ frame: Data) { socket?.sendAudio(frame) }
    func ping() { socket?.ping() }
    func close() {
        closed = true
        pending?.cancel()
        socket?.close()
    }
}
