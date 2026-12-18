import AVFoundation
import Combine
import Foundation

@MainActor
final class TranscriptionController: ObservableObject {
    enum State {
        case idle, connecting, recording, stopping, paused, saving, error
    }

    @Published private(set) var state: State = .idle
    @Published private(set) var status = "准备就绪"
    @Published private(set) var transcript = ""
    @Published var serverURL = ServerSettings.serverURL
    @Published var accessToken = ServerSettings.accessToken
    @Published var settingsPresented = false
    @Published var settingsError: String?
    @Published private(set) var elapsed = 0
    @Published private(set) var permissionDenied = false

    private var buffer = TranscriptBuffer()
    private let audio = AudioCapture()
    private var socket: WebSocketClient?
    private var generation = 0
    private var startedAt: TimeInterval?
    private var accumulated: TimeInterval = 0
    private var startingNewSession = false
    private var connectionTimeout: Task<Void, Never>?

    var stableText: String { buffer.stableText }
    var liveText: String { buffer.liveText }
    var needsConfiguration: Bool {
        ServerSettings.needsConfiguration(serverURL: serverURL, accessToken: accessToken)
    }
    var canEdit: Bool { state == .paused || (state == .recording && !stableText.isEmpty) }
    var canStart: Bool { state == .idle || state == .error }

    func showSettingsIfNeeded() {
        if needsConfiguration { settingsPresented = true }
    }

    func saveSettings(serverURL: String, accessToken: String) -> Bool {
        if let error = ServerSettings.validationError(serverURL: serverURL, accessToken: accessToken) {
            settingsError = error
            return false
        }
        self.serverURL = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        self.accessToken = accessToken.trimmingCharacters(in: .whitespacesAndNewlines)
        ServerSettings.save(serverURL: self.serverURL, accessToken: self.accessToken)
        settingsError = nil
        settingsPresented = false
        return true
    }

    func primaryAction() {
        switch state {
        case .idle, .error:
            requestPermissionAndStart()
        case .recording:
            pause()
        case .paused:
            resume()
        case .connecting, .stopping, .saving:
            break
        }
    }

    func tick() {
        guard let startedAt else { return }
        elapsed = Int(accumulated + ProcessInfo.processInfo.systemUptime - startedAt)
    }

    private func stopClock() {
        if let startedAt {
            accumulated += ProcessInfo.processInfo.systemUptime - startedAt
            elapsed = Int(accumulated)
            self.startedAt = nil
        }
    }

    func commitEdit(original: String, edited: String) {
        // Corrections received while the editor was open follow the snapshot.
        guard buffer.replacePrefix(original, with: edited) else { return }
        transcript = buffer.text
    }

    func cancelConnection() {
        guard state == .connecting, startingNewSession else { return }
        cleanup()
        state = .idle
        status = "已取消连接"
    }

    var canCancel: Bool { state == .connecting && startingNewSession }

    private func requestPermissionAndStart() {
        guard !needsConfiguration else {
            settingsPresented = true
            return
        }
        startingNewSession = true
        permissionDenied = false
        state = .connecting
        status = "正在检查麦克风权限"
        let attempt = generation
        AVAudioSession.sharedInstance().requestRecordPermission { [weak self] granted in
            Task { @MainActor in
                guard let self, self.generation == attempt else { return }
                if granted {
                    self.beginConnection()
                } else {
                    self.permissionDenied = true
                    self.state = .error
                    self.status = "请在系统设置中允许课堂流式转录使用麦克风"
                }
            }
        }
    }

    private func beginConnection() {
        generation += 1
        socket?.cancel()
        audio.stop()
        status = "正在连接服务器…"
        let attempt = generation
        connectionTimeout = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 20_000_000_000) } catch { return }
            guard let self, self.generation == attempt, self.canCancel else { return }
            self.fail("连接超时，请检查服务器地址和网络")
        }
        let currentGeneration = generation
        let client = WebSocketClient { [weak self] event in
            Task { @MainActor in
                self?.handle(event, generation: currentGeneration)
            }
        }
        socket = client
        do {
            try client.connect(serverURL: serverURL.trimmingCharacters(in: .whitespacesAndNewlines),
                               token: accessToken.trimmingCharacters(in: .whitespacesAndNewlines))
        } catch {
            fail("连接失败：\(error.localizedDescription)")
        }
    }

    private func handle(_ event: WebSocketClient.Event, generation: Int) {
        guard generation == self.generation else { return }
        switch event {
        case .message(let data):
            handleMessage(data, generation: generation)
        case .failure(let message):
            if state != .idle && state != .error { fail("连接失败：\(message)") }
        case .closed(let reason):
            if state != .idle && state != .error { fail("连接已断开：\(reason)") }
        }
    }

    private func handleMessage(_ data: [String: Any], generation: Int) {
        guard let type = data["type"] as? String else { return }
        switch type {
        case "ready":
            guard state == .connecting, let client = socket else { return }
            do {
                audio.onPCM = { [weak client] data in client?.sendPCM(data) }
                audio.onError = { [weak self] message in
                    Task { @MainActor in
                        guard let self, generation == self.generation else { return }
                        self.fail(message)
                    }
                }
                try audio.start()
                connectionTimeout?.cancel()
                if startingNewSession {
                    buffer.reset()
                    transcript = ""
                    accumulated = 0
                    elapsed = 0
                    startingNewSession = false
                }
                startedAt = ProcessInfo.processInfo.systemUptime
                state = .recording
                status = "正在转录"
            } catch {
                fail("麦克风启动失败：\(error.localizedDescription)")
            }
        case "text":
            if data["stage"] as? String == "corrected" {
                buffer.appendCorrection(data["text"] as? String ?? "")
            }
            buffer.updateLive(pending: data["pending_text"] as? String ?? "",
                              draft: data["draft_text"] as? String ?? "")
            transcript = buffer.text

        case "paused":
            buffer.finishLive()
            transcript = buffer.text
            audio.stop()
            state = .paused
            status = "已暂停"
        case "done":
            buffer.finishLive()
            transcript = buffer.text
            state = .idle
            status = "已保存到服务器"
            cleanup()
        case "error":
            fail(data["message"] as? String ?? "识别服务错误")
        default:
            break
        }
    }

    private func pause() {
        guard state == .recording, let client = socket else { return }
        stopClock()
        state = .stopping
        status = "正在暂停并识别最后一段…"
        audio.stop()
        do {
            try client.sendJSON(["type": "pause"])
        } catch {
            fail("暂停失败：\(error.localizedDescription)")
        }
    }

    private func resume() {
        guard state == .paused, let client = socket else { return }
        buffer.replaceWithEditedText(transcript)
        transcript = buffer.text
        state = .connecting
        status = "正在继续转录…"
        do {
            try client.sendJSON(["type": "resume", "text": buffer.stableText])
        } catch {
            fail("继续转录失败：\(error.localizedDescription)")
        }
    }

    func save() {
        guard state == .paused, let client = socket else { return }
        buffer.replaceWithEditedText(transcript)
        transcript = buffer.text
        state = .saving
        status = "正在保存修改后的文字…"
        do {
            try client.sendJSON(["type": "save", "text": buffer.stableText])
        } catch {
            fail("保存失败：\(error.localizedDescription)")
        }
    }

    private func fail(_ message: String) {
        state = .error
        status = message
        cleanup()
    }

    private func cleanup() {
        generation += 1
        audio.stop()
        audio.onPCM = nil
        audio.onError = nil
        socket?.close()
        socket = nil
        connectionTimeout?.cancel()
        stopClock()
    }
}
