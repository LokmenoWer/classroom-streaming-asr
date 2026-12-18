import AVFoundation
import Combine
import Foundation
import UIKit
import OSLog

@MainActor
final class TranscriptionController: ObservableObject {
    enum State {
        case idle, connecting, recording, stopping, paused, resuming, saving, error
    }

    @Published private(set) var state: State = .idle
    @Published private(set) var status = "准备就绪"
    @Published private(set) var transcript = TranscriptBuffer()
    @Published private(set) var reconnecting = false
    @Published private(set) var elapsed = 0
    @Published private(set) var permissionDenied = false

    private let audio = AudioCapture()
    private var stream: StreamSession?
    private var monitor: Task<Void, Never>?
    private var backgroundTask: UIBackgroundTaskIdentifier = .invalid
    private let log = Logger(subsystem: "ClassroomASR", category: "Session")
    private var generation = 0
    private var startedAt: TimeInterval?
    private var accumulated: TimeInterval = 0

    var canEdit: Bool { state == .paused || (state == .recording && !transcript.stableText.isEmpty) }
    var canStart: Bool { state == .idle || state == .error }

    func primaryAction() {
        switch state {
        case .idle, .error:
            requestPermissionAndStart()
        case .recording:
            pause()
        case .paused:
            state = .resuming
            status = "正在继续转录…"
            stream?.resume(text: transcript.text)
        case .connecting, .resuming, .stopping, .saving:
            break
        }
    }

    private func stopClock() {
        if let startedAt {
            accumulated += ProcessInfo.processInfo.systemUptime - startedAt
            elapsed = Int(accumulated)
            self.startedAt = nil
        }
    }

    func commitEdit(original: String, edited: String) {
        transcript.replacePrefix(original, with: edited)
    }

    func cancelConnection() {
        guard state == .connecting else { return }
        cleanup()
        state = .idle
        status = "已取消连接"
    }

    private func requestPermissionAndStart() {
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
        guard let url = ServerSettings().url else { fail("服务器地址错误"); return }
        status = "正在连接服务器…"
        audio.onPCM = { [weak self] data in self?.stream?.append(data) }
        audio.onError = { [weak self] reason in
            self?.log.warning("Audio interrupted: \(reason, privacy: .public)")
            self?.pause(reason: reason)
        }
        stream = StreamSession(factory: { WebSocketClient(url: url, emit: $0) }) { [weak self] event in
            self?.handle(event)
        }
        // This monitor belongs to the recording, not to a visible SwiftUI view.
        monitor = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 1_000_000_000) } catch { return }
                self?.checkSession()
            }
        }
        stream?.start()
    }

    func checkSession() {
        stream?.tick()
        audio.checkInput()
        if let startedAt {
            elapsed = Int(accumulated + ProcessInfo.processInfo.systemUptime - startedAt)
        }
    }

    private func handle(_ event: StreamSession.Event) {
        switch event {
        case .ready:
            if state == .recording {
                reconnecting = false
                status = "已重连，录音分段保存"
                return
            }
            do { try audio.start() }
            catch {
                let reason = "麦克风启动失败：" + error.localizedDescription
                if state == .connecting { fail(reason) }
                else {
                    state = .recording
                    pause(reason: reason)
                }
                return
            }
            if state == .connecting {
                transcript = TranscriptBuffer()
                accumulated = 0
                elapsed = 0
            }
            startedAt = ProcessInfo.processInfo.systemUptime
            state = .recording
            status = "正在转录"
        case .text(let message):
            transcript.receive(message)
        case .disconnected(let reason):
            log.warning("Stream lost: \(reason, privacy: .private)")
            transcript.finishLive(keepDraft: true)
            reconnecting = true
            status = "仍在录音，正在重连（最多暂存 2 分钟）"
        case .paused(let reason, let confirmed):
            audio.stop()
            stopClock()
            transcript.finishLive(keepDraft: !confirmed)
            reconnecting = false
            state = .paused
            status = reason
            endFinishingTask()
        case .done:
            transcript.finishLive()
            state = .idle
            status = "已保存到服务器"
            cleanup()
        case .failed(let message):
            fail(message)
        }
    }

    private func pause(reason: String = "已暂停") {
        guard state == .recording else { return }
        stopClock()
        state = .stopping
        status = "正在暂停并识别最后一段…"
        beginFinishingTask()
        audio.stop()
        stream?.pause(reason: reason)
    }

    func finishLocally() {
        guard state == .paused else { return }
        cleanup()
        state = .idle
        status = "已结束，当前文稿可分享，未确认服务器保存"
    }

    func save() {
        guard state == .paused else { return }
        state = .saving
        status = "正在保存修改后的文字…"
        beginFinishingTask()
        stream?.save(text: transcript.text)
    }

    // Once the microphone stops, iOS may suspend us. Ask only for the finite
    // time needed to flush pending audio and receive paused/done.
    private func beginFinishingTask() {
        endFinishingTask()
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "Finish transcription") { [weak self] in
            self?.endFinishingTask()
        }
    }

    private func endFinishingTask() {
        guard backgroundTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(backgroundTask)
        backgroundTask = .invalid
    }

    private func fail(_ message: String) {
        state = .error
        status = message
        cleanup()
    }

    private func cleanup() {
        generation += 1
        monitor?.cancel()
        monitor = nil
        audio.stop()
        stream?.close()
        stream = nil
        reconnecting = false
        endFinishingTask()
        stopClock()
    }
}
