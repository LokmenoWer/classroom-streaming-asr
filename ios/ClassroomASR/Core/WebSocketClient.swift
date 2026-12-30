import Foundation

enum ASR2Frame {
    static let magic = Data("ASR2".utf8)
    static let headerSize = 12

    static func encode(startSample: UInt64, pcm: Data) -> Data {
        precondition(pcm.count % 2 == 0, "PCM16 payload must have even byte length")
        var frame = Data(capacity: headerSize + pcm.count)
        frame.append(magic)
        var le = startSample.littleEndian
        withUnsafeBytes(of: &le) { frame.append(contentsOf: $0) }
        frame.append(pcm)
        return frame
    }

    static func decode(_ data: Data) -> (startSample: UInt64, pcm: Data)? {
        guard data.count >= headerSize,
              data.prefix(4) == magic,
              (data.count - headerSize) % 2 == 0 else { return nil }
        let sample = data.withUnsafeBytes { raw -> UInt64 in
            raw.loadUnaligned(fromByteOffset: 4, as: UInt64.self)
        }
        return (UInt64(littleEndian: sample), Data(data.dropFirst(headerSize)))
    }
}

struct ServerMessage: Decodable {
    let type: String
    var protocol_version: Int?
    var lecture_id: String?
    var stage: String?
    var text: String?
    var pending_text: String?
    var draft_text: String?
    var message: String?
    var code: String?
    var processed_samples: UInt64?
    var acked_audio_samples: UInt64?
    var recognized_samples: UInt64?
    var doc_version: Int?
    var base_version: Int?
    var replace_from_index: Int?
    var replace_delete_count: Int?
    var segments: [DocSegment]?
    var transcript: String?
    var snapshot: DocSnapshotPayload?
    var acked_edit_ids: [String]?
    var applied_edit_ids: [String]?
    var completed_event_ids: [String]?
    var edit_id: String?
    var status: String?
    var event_id: String?
    var event_type: String?
    var recording: String?
    var state: String?
    var saved: Bool?
    var complete: Bool?
    var issues: [String]?
    var gaps: [AudioGapRecord]?
    var failed_segments: [String]?
}

struct ClientMessage: Encodable, Equatable {
    let type: String
    var protocol_version: Int? = 2
    var lecture_id: String?
    var sample_rate: Int?
    var channels: Int?
    var encoding: String?
    var compact_text: Bool?
    var report_progress: Bool?
    var last_doc_version: Int?
    var client_audio_samples: UInt64?
    var sync_only: Bool?
    var edit_id: String?
    var base_version: Int?
    var ops: [EditOp]?
    var event_id: String?
    var sample_offset: UInt64?
    var reason: String?
    var replay: Bool?
    var duration_ms: Int?
    var final_audio_samples: UInt64?
    var force: Bool?

    static func start(lectureID: String,
                      lastDocVersion: Int,
                      clientAudioSamples: UInt64,
                      syncOnly: Bool = false) -> ClientMessage {
        ClientMessage(
            type: "start",
            protocol_version: 2,
            lecture_id: lectureID,
            sample_rate: 16_000,
            channels: 1,
            encoding: "pcm16",
            compact_text: true,
            report_progress: true,
            last_doc_version: lastDocVersion,
            client_audio_samples: clientAudioSamples,
            sync_only: syncOnly
        )
    }

    static func edit(lectureID: String, pending: PendingEdit) -> ClientMessage {
        ClientMessage(
            type: "edit",
            protocol_version: 2,
            lecture_id: lectureID,
            edit_id: pending.edit_id,
            base_version: pending.base_version,
            ops: pending.ops
        )
    }

    static func pause(lectureID: String,
                      eventID: String,
                      sampleOffset: UInt64,
                      reason: String,
                      replay: Bool) -> ClientMessage {
        ClientMessage(
            type: "pause",
            protocol_version: 2,
            lecture_id: lectureID,
            event_id: eventID,
            sample_offset: sampleOffset,
            reason: reason,
            replay: replay
        )
    }

    static func resume(lectureID: String,
                       eventID: String,
                       sampleOffset: UInt64,
                       replay: Bool) -> ClientMessage {
        ClientMessage(
            type: "resume",
            protocol_version: 2,
            lecture_id: lectureID,
            event_id: eventID,
            sample_offset: sampleOffset,
            replay: replay
        )
    }

    static func audioGap(lectureID: String,
                         eventID: String,
                         sampleOffset: UInt64,
                         durationMs: Int,
                         reason: String) -> ClientMessage {
        ClientMessage(
            type: "audio_gap",
            protocol_version: 2,
            lecture_id: lectureID,
            event_id: eventID,
            sample_offset: sampleOffset,
            reason: reason,
            duration_ms: durationMs
        )
    }

    static func syncRequest(lectureID: String, lastDocVersion: Int) -> ClientMessage {
        ClientMessage(
            type: "sync_request",
            protocol_version: 2,
            lecture_id: lectureID,
            last_doc_version: lastDocVersion
        )
    }

    static func save(lectureID: String, finalAudioSamples: UInt64, force: Bool = false) -> ClientMessage {
        ClientMessage(
            type: "save",
            protocol_version: 2,
            lecture_id: lectureID,
            final_audio_samples: finalAudioSamples,
            force: force ? true : nil
        )
    }
}

enum SocketEvent {
    case received(ServerMessage)
    case sent
    case pong
    case failed(String)
    case rejected(String)
}

protocol StreamSocket: AnyObject {
    func open(_ start: ClientMessage)
    func send(_ message: ClientMessage)
    func sendAudio(_ frame: Data)
    func ping()
    func close()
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

    init(verifiedTask: URLSessionWebSocketTask, queue: DispatchQueue, emit: @escaping (SocketEvent) -> Void) {
        self.queue = queue
        self.emit = emit
        self.task = verifiedTask
    }

    func open(_ start: ClientMessage) {
        if task.state == .suspended { task.resume() }
        read()
        send(start)
    }

    func send(_ message: ClientMessage) {
        do {
            let data = try JSONEncoder().encode(message)
            write(.string(String(decoding: data, as: UTF8.self)))
        } catch { emit(.rejected("无法编码转录指令")) }
    }

    func sendAudio(_ frame: Data) {
        write(.data(frame))
    }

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
