import Foundation

struct RecordingSnapshot: Equatable {
    enum Phase { case idle, recording, interrupted, recovering, pausing, paused, saving }
    enum Connection { case offline, connecting, online, retrying }
    var phase = Phase.idle
    var connection = Connection.offline
    var transcript = TranscriptBuffer()
    var elapsed = 0
    var queuedSeconds = 0
    var notice = ""
    var splitRecording = false

    var capturing: Bool { phase == .recording || phase == .interrupted || phase == .recovering }
    var canConfigure: Bool { phase == .idle || (phase == .paused && connection == .offline) }
    var editable: Bool { phase == .paused || (capturing && !transcript.stableText.isEmpty) }

    var status: String {
        switch phase {
        case .idle: return notice.isEmpty ? "准备就绪" : notice
        case .recording:
            switch connection {
            case .connecting: return "正在录音，连接服务器中"
            case .retrying, .offline: return "正在录音，等待网络恢复"
            case .online: return queuedSeconds > 1 ? "正在录音并补发" : "正在转录"
            }
        case .interrupted: return "麦克风被占用，等待系统恢复"
        case .recovering: return "正在恢复麦克风"
        case .pausing: return "正在校正最后一段"
        case .paused: return notice.isEmpty ? "已暂停" : notice
        case .saving: return queuedSeconds > 0 ? "正在补发录音并保存" : "正在保存文稿"
        }
    }
}

/// Access from one serial queue. Microphone capture starts on the user's
/// action, before any asynchronous network handshake. The UI is a subscriber.
final class RecordingSession {
    typealias Connect = (URL, @escaping (SocketEvent) -> Void) -> StreamSocket

    private let capture: Capture
    private let connect: Connect
    private let now: () -> TimeInterval
    private let publish: (RecordingSnapshot) -> Void
    private var stream: StreamSession?
    private var endpoint: URL?
    private var capturedBytes = 0
    private var hasConnected = false
    private var visible = true
    private(set) var snapshot = RecordingSnapshot()

    init(microphone: Microphone, now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
         connect: @escaping Connect, publish: @escaping (RecordingSnapshot) -> Void) {
        self.capture = Capture(microphone, now: now)
        self.now = now
        self.connect = connect
        self.publish = publish
        capture.onSamples = { [weak self] data in self?.accept(data) }
        capture.onChange = { [weak self] state in
            guard let self, self.snapshot.capturing else { return }
            switch state {
            case .listening: self.snapshot.phase = .recording
            case .recovering: self.snapshot.phase = .recovering
            case .interrupted: self.snapshot.phase = .interrupted
            case .stopped: return
            }
            self.update()
        }
        capture.onFailure = { [weak self] reason in self?.pause(reason: reason) }
    }

    func record(at url: URL) {
        guard snapshot.phase == .idle || snapshot.phase == .paused else { return }
        let newRecording = snapshot.phase == .idle
        do { try capture.start() }
        catch {
            snapshot.notice = "无法启动麦克风，" + error.localizedDescription
            update()
            return
        }
        endpoint = url
        if newRecording {
            snapshot = RecordingSnapshot()
            capturedBytes = 0
            hasConnected = false
            stream = StreamSession(now: now, factory: { [weak self, connect] callback in
                connect(self?.endpoint ?? url, callback)
            }, emit: { [weak self] event in self?.receive(event) })
        }
        snapshot.phase = .recording
        snapshot.notice = ""
        snapshot.connection = .connecting
        update()
        if newRecording { stream?.start() }
        else { stream?.resume(text: snapshot.transcript.text) }
    }

    func retryMicrophone() { capture.retryInterrupted() }

    func pause(reason: String = "已暂停") {
        guard snapshot.capturing else { return }
        snapshot.phase = .pausing
        update()
        let tail = capture.stop()
        if !tail.isEmpty { accept(tail) }
        stream?.pause(reason: reason)
    }

    func save(at url: URL) {
        guard snapshot.phase == .paused else { return }
        endpoint = url
        snapshot.phase = .saving
        update()
        stream?.save(text: snapshot.transcript.text)
    }

    func discardUnsentAudio() {
        guard snapshot.phase == .paused else { return }
        finish("已在本机结束，文稿仍可分享")
    }

    func edit(original: String, replacement: String) {
        guard snapshot.editable || snapshot.phase == .pausing else { return }
        snapshot.transcript.replacePrefix(original, with: replacement)
        update()
    }

    func setVisible(_ visible: Bool) {
        self.visible = visible
        if visible { tick(); update() }
    }

    func tick() {
        capture.check()
        stream?.tick()
        let before = snapshot.queuedSeconds
        refreshQueueLength()
        if snapshot.queuedSeconds != before { update() }
    }

    private func accept(_ data: Data) {
        let previousSecond = snapshot.elapsed
        capturedBytes += data.count
        snapshot.elapsed = capturedBytes / PCMBacklog.bytesPerSecond
        stream?.append(data)
        if snapshot.elapsed != previousSecond { update() }
    }

    private func receive(_ event: StreamSession.Event) {
        switch event {
        case .ready:
            hasConnected = true
            snapshot.connection = .online
        case .text(let packet):
            snapshot.transcript.receive(packet)
        case .disconnected:
            if hasConnected { snapshot.splitRecording = true }
            snapshot.transcript.finishLive(keepDraft: true)
            snapshot.connection = .retrying
        case .paused(let reason, let confirmed):
            capture.stop()
            if !confirmed && hasConnected { snapshot.splitRecording = true }
            snapshot.transcript.finishLive(keepDraft: !confirmed)
            snapshot.phase = .paused
            snapshot.connection = confirmed ? .online : .offline
            snapshot.notice = reason
        case .done:
            snapshot.transcript.finishLive()
            finish("已保存到电脑")
            return
        }
        update()
    }

    private func finish(_ message: String) {
        capture.stop()
        stream?.close()
        stream = nil
        endpoint = nil
        snapshot.phase = .idle
        snapshot.connection = .offline
        snapshot.notice = message
        update()
    }

    private func refreshQueueLength() {
        let bytes = stream?.queuedBytes ?? 0
        // Exclude a normal in-flight buffer from the online backlog indicator.
        let rate = PCMBacklog.bytesPerSecond
        snapshot.queuedSeconds = snapshot.connection == .online ? bytes / rate : (bytes + rate - 1) / rate
    }

    private func update() {
        refreshQueueLength()
        // Still publish transitions that start or release a finite UIKit task
        // after the user stops recording while the app is leaving the screen.
        if visible || !snapshot.capturing { publish(snapshot) }
    }
}
