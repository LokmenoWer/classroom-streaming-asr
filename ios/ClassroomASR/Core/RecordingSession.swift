import Foundation

struct RecordingSnapshot: Equatable {
    enum Phase { case idle, recording, interrupted, recovering, pausing, paused, saving }
    enum Connection { case offline, connecting, online, retrying }
    var phase = Phase.idle
    var connection = Connection.offline
    var transcript = TranscriptBuffer()
    var elapsed = 0
    var queuedSeconds = 0
    var recognitionLag = 0
    var pendingEditCount = 0
    var syncState = SyncState.offline
    var incompleteIssues: [String] = []
    var hasAudioGap = false
    var lectureID: String?
    var startedAt: Date?
    var lastSavedID: String?
    var savedFailedIDs: [String] = []
    var boundServerURL: String?
    var serverMismatchWarning: String?
    var notice = ""
    var splitRecording = false

    var capturing: Bool { phase == .recording || phase == .interrupted || phase == .recovering }
    var canConfigure: Bool { phase == .idle || (phase == .paused && connection == .offline) }
    var editable: Bool { phase != .idle && (!transcript.isEmpty || phase == .paused) }
    var hasUnfinishedLecture: Bool {
        phase != .idle || pendingEditCount > 0 || queuedSeconds > 0
    }

    var status: String {
        if let serverMismatchWarning, !serverMismatchWarning.isEmpty {
            return "服务器地址已变更，已暂停自动同步"
        }
        switch phase {
        case .idle:
            if !incompleteIssues.isEmpty { return "已保存到电脑（部分不完整）" }
            return notice.isEmpty ? "准备就绪" : notice
        case .recording:
            switch connection {
            case .connecting: return "正在录音，连接服务器中"
            case .retrying, .offline: return "正在录音，等待网络恢复"
            case .online:
                if queuedSeconds > 1 { return "正在录音并补发" }
                if recognitionLag >= 2 { return "识别落后约 \(recognitionLag) 秒" }
                return "正在转录"
            }
        case .interrupted: return "麦克风被占用，等待系统恢复"
        case .recovering: return "正在恢复麦克风"
        case .pausing: return "正在校正最后一段"
        case .paused:
            if !incompleteIssues.isEmpty { return "保存未完整，文稿已保留" }
            return notice.isEmpty ? "已暂停" : notice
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
    private var boundServerURL: URL?
    private var capturedBytes = 0
    private var interruptionStartedAt: TimeInterval?
    private var visible = true
    private(set) var snapshot = RecordingSnapshot()

    init(microphone: Microphone,
         now: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
         connect: @escaping Connect,
         publish: @escaping (RecordingSnapshot) -> Void) {
        self.capture = Capture(microphone, now: now)
        self.now = now
        self.connect = connect
        self.publish = publish
        capture.onSamples = { [weak self] data in self?.accept(data) }
        capture.onChange = { [weak self] state in
            guard let self, self.snapshot.capturing else { return }
            let previous = self.snapshot.phase
            switch state {
            case .listening:
                if previous == .interrupted || previous == .recovering, let start = self.interruptionStartedAt {
                    let durationMs = Int(max(0, (self.now() - start) * 1000))
                    self.interruptionStartedAt = nil
                    self.stream?.recordAudioGap(durationMs: durationMs, reason: "interrupted")
                    self.snapshot.hasAudioGap = true
                    self.snapshot.notice = "录音曾中断，文稿可能存在缺口"
                }
                self.snapshot.phase = .recording
            case .recovering:
                self.snapshot.phase = .recovering
            case .interrupted:
                if self.interruptionStartedAt == nil { self.interruptionStartedAt = self.now() }
                self.snapshot.phase = .interrupted
            case .stopped:
                return
            }
            self.update()
        }
        capture.onFailure = { [weak self] reason in
            guard let self else { return }
            let durationMs: Int
            if let start = self.interruptionStartedAt {
                durationMs = Int(max(0, (self.now() - start) * 1000))
                self.interruptionStartedAt = nil
            } else {
                durationMs = 0
            }
            self.stream?.recordAudioGap(durationMs: durationMs, reason: "mic_error")
            self.snapshot.hasAudioGap = true
            self.pause(reason: reason, wireReason: "mic_error")
        }
    }

    static func normalizedServerKey(_ url: URL) -> String {
        guard var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            return url.absoluteString
        }
        parts.query = nil
        parts.fragment = nil
        return parts.string ?? url.absoluteString
    }

    func checkServerURL(_ url: URL?) {
        guard let bound = boundServerURL, stream != nil else {
            if snapshot.serverMismatchWarning != nil {
                snapshot.serverMismatchWarning = nil
                update()
            }
            return
        }
        if let url, Self.normalizedServerKey(url) == Self.normalizedServerKey(bound) {
            boundServerURL = url
            if snapshot.serverMismatchWarning != nil {
                snapshot.serverMismatchWarning = nil
                update()
            }
        } else {
            snapshot.serverMismatchWarning = "当前未保存文稿已绑定到原服务器，已阻止发送到新地址。请改回原地址或选择「仅本机结束」。"
            snapshot.notice = snapshot.serverMismatchWarning!
            update()
        }
    }

    func record(at url: URL) {
        guard snapshot.phase == .idle || snapshot.phase == .paused else { return }
        let newRecording = snapshot.phase == .idle

        if !newRecording, !guardBoundServer(url) { return }

        do { try capture.start() }
        catch {
            snapshot.notice = "无法启动麦克风，" + error.localizedDescription
            update()
            return
        }

        if newRecording {
            boundServerURL = url
            snapshot = RecordingSnapshot()
            capturedBytes = 0
            interruptionStartedAt = nil
            let lectureID = LectureID.generate()
            let boundKey = Self.normalizedServerKey(url)
            let created = StreamSession(
                lectureID: lectureID,
                now: now,
                factory: { [weak self, connect] callback in
                    connect(self?.boundServerURL ?? url, callback)
                },
                emit: { [weak self] event in self?.receive(event) }
            )
            stream = created
            snapshot.lectureID = lectureID
            snapshot.startedAt = Date()
            snapshot.boundServerURL = boundKey
        }
        snapshot.serverMismatchWarning = nil
        snapshot.phase = .recording
        snapshot.notice = ""
        snapshot.connection = .connecting
        update()
        if newRecording { stream?.start() }
        else { stream?.resume() }
    }

    func retryMicrophone() { capture.retryInterrupted() }

    func pause(reason: String = "已暂停", wireReason: String = "manual") {
        guard snapshot.capturing else { return }
        if let start = interruptionStartedAt {
            let durationMs = Int(max(0, (now() - start) * 1000))
            interruptionStartedAt = nil
            stream?.recordAudioGap(durationMs: durationMs, reason: "interrupted")
            snapshot.hasAudioGap = true
        }
        snapshot.phase = .pausing
        update()
        let tail = capture.stop()
        if !tail.isEmpty { accept(tail) }
        stream?.pause(reason: reason, wireReason: wireReason)
    }

    func syncNow(at url: URL) {
        guard snapshot.phase == .paused, snapshot.connection == .offline || snapshot.connection == .retrying else { return }
        guard guardBoundServer(url) else { return }
        snapshot.serverMismatchWarning = nil
        snapshot.connection = .connecting
        snapshot.notice = "正在同步离线修改…"
        update()
        stream?.flushOfflineWhilePaused()
    }

    func save(at url: URL, force: Bool = false) {
        guard snapshot.phase == .paused else { return }
        guard guardBoundServer(url) else { return }
        snapshot.serverMismatchWarning = nil
        snapshot.phase = .saving
        update()
        stream?.save(force: force)
    }

    func discardUnsentAudio() {
        guard snapshot.phase == .paused else { return }
        finish("已在本机结束，文稿仍可分享")
    }

    func commitEdit(baseVersion: Int, original: String, edited: String) {
        guard snapshot.editable || snapshot.phase == .pausing || snapshot.phase == .saving else { return }
        guard let stream else { return }
        if stream.commitEdit(baseVersion: baseVersion, original: original, edited: edited) != nil {
            snapshot.transcript = stream.transcript
            update()
        }
    }

    func setVisible(_ visible: Bool) {
        self.visible = visible
        if visible { tick(); update() }
    }

    func tick() {
        capture.check()
        stream?.tick()
        let before = (snapshot.queuedSeconds, snapshot.recognitionLag, snapshot.pendingEditCount, snapshot.syncState)
        refreshMetrics()
        let after = (snapshot.queuedSeconds, snapshot.recognitionLag, snapshot.pendingEditCount, snapshot.syncState)
        if before != after { update() }
    }

    private func guardBoundServer(_ url: URL) -> Bool {
        guard let bound = boundServerURL else { return true }
        if Self.normalizedServerKey(url) != Self.normalizedServerKey(bound) {
            let msg = "当前未保存文稿已绑定到原服务器，已阻止发送到新地址。请改回原地址或选择「仅本机结束」。"
            snapshot.serverMismatchWarning = msg
            snapshot.notice = msg
            update()
            return false
        }
        boundServerURL = url
        return true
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
            snapshot.connection = .online
        case .document(let doc):
            snapshot.transcript = doc
        case .disconnected:
            snapshot.connection = .retrying
        case .paused(let reason, let confirmed):
            capture.stop()
            snapshot.phase = .paused
            snapshot.connection = confirmed ? .online : .offline
            snapshot.notice = reason
        case .syncCompleted:
            snapshot.phase = .paused
            snapshot.connection = .offline
            snapshot.notice = "离线修改已同步"
        case .audioGap:
            snapshot.hasAudioGap = true
            if snapshot.notice.isEmpty {
                snapshot.notice = "录音存在中断或缺口"
            }
        case .done(let saved, let complete, let issues, _, let failedIDs):
            if saved {
                snapshot.lastSavedID = snapshot.lectureID
                snapshot.savedFailedIDs = failedIDs
            }
            if saved && complete {
                snapshot.incompleteIssues = []
                finish("已完整保存到电脑")
                return
            } else if saved {
                snapshot.incompleteIssues = issues
                finish("已保存到电脑（部分不完整，文稿已保留）")
                return
            } else {
                capture.stop()
                snapshot.phase = .paused
                snapshot.connection = .online
                snapshot.incompleteIssues = issues
                snapshot.notice = issues.isEmpty ? "保存未完整，已保留本地文稿" : "保存未完整：" + issues.joined(separator: "；")
            }
        }
        update()
    }

    private func finish(_ message: String) {
        capture.stop()
        stream?.close()
        stream = nil
        boundServerURL = nil
        interruptionStartedAt = nil
        snapshot.lectureID = nil
        snapshot.boundServerURL = nil
        snapshot.serverMismatchWarning = nil
        snapshot.phase = .idle
        snapshot.connection = .offline
        snapshot.notice = message
        update()
    }

    func reflectHistory(_ detail: HistoryDetail) {
        guard snapshot.phase == .idle, detail.id == snapshot.lastSavedID,
              detail.item.doc_version >= snapshot.transcript.docVersion else { return }
        let segments = detail.segments.map { s in
            DocSegment(id: s.id, text: s.text, state: .finalized, kind: s.kind == "break" ? .break : .speech,
                       sample_start: UInt64(s.sample_start), sample_end: UInt64(s.sample_end), uncertain: s.failed)
        }
        snapshot.transcript = TranscriptBuffer()
        snapshot.transcript.applySnapshot(docVersion: detail.item.doc_version, segments: segments)
        snapshot.incompleteIssues = detail.warnings
        snapshot.savedFailedIDs = detail.segments.filter(\.failed).map(\.id)
        snapshot.notice = detail.item.complete == true ? "已完整保存到电脑" : "已保存到电脑"
        update()
    }

    private func refreshMetrics() {
        let bytes = stream?.queuedBytes ?? 0
        snapshot.recognitionLag = stream?.serverRecognitionLag ?? 0
        snapshot.pendingEditCount = stream?.pendingEditCount ?? 0
        snapshot.hasAudioGap = snapshot.hasAudioGap || (stream?.hasAudioGap ?? false)
        snapshot.syncState = stream?.syncState ?? .offline
        let rate = PCMBacklog.bytesPerSecond
        snapshot.queuedSeconds = snapshot.connection == .online ? bytes / rate : (bytes + rate - 1) / rate
    }

    private func update() {
        refreshMetrics()
        // Still publish transitions that start or release a finite UIKit task
        // after the user stops recording while the app is leaving the screen.
        if visible || !snapshot.capturing { publish(snapshot) }
    }
}
