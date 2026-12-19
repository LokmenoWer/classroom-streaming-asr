import AVFoundation
import SwiftUI

/// Lives at App scope. Neither SwiftUI view lifetime nor scene phase controls
/// the lifetime of a recording, the network reader, or the watchdog.
@MainActor
final class RecordingModel: ObservableObject {
    @Published private(set) var view = RecordingSnapshot()
    @Published private(set) var requesting = false
    @Published var issue: String?
    @Published private(set) var denied = false

    private var finishingTask: UIBackgroundTaskIdentifier = .invalid
    private lazy var worker = RecordingWorker { [weak self] value in
        DispatchQueue.main.async { [weak self] in self?.accept(value) }
    }

    func setVisible(_ visible: Bool) {
        worker.perform { $0.setVisible(visible) }
    }

    func record() {
        guard !requesting, view.phase == .idle || view.phase == .paused else { return }
        let settings = ServerSettings()
        guard settings.validationError == nil, let url = settings.url else {
            issue = settings.validationError
            return
        }
        denied = false
        requesting = true
        let completion: @Sendable (Bool) -> Void = { [weak self] granted in
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.requesting = false
                guard granted else {
                    self.denied = true
                    self.issue = "请在系统设置中允许使用麦克风，再开始转录。"
                    return
                }
                guard UIApplication.shared.applicationState != .background else {
                    self.issue = "请在前台开始录音，录音开始后可以锁屏或切换应用。"
                    return
                }
                self.worker.perform { $0.record(at: url) }
            }
        }
        if #available(iOS 17, *) { AVAudioApplication.requestRecordPermission(completionHandler: completion) }
        else { AVAudioSession.sharedInstance().requestRecordPermission(completion) }
    }

    func retryMicrophone() { worker.perform { $0.retryMicrophone() } }

    func pause() {
        beginFinishing()
        worker.perform { $0.pause() }
    }

    func save() {
        guard let url = ServerSettings().url else { issue = "请先检查服务器地址"; return }
        beginFinishing()
        worker.perform { $0.save(at: url) }
    }

    func finishLocally() { worker.perform { $0.discardUnsentAudio() } }

    func edit(_ original: String, _ replacement: String) {
        worker.perform { $0.edit(original: original, replacement: replacement) }
    }

    private func accept(_ snapshot: RecordingSnapshot) {
        if view != snapshot { view = snapshot }
        switch snapshot.phase {
        case .pausing, .saving: beginFinishing()
        case .paused, .idle:
            endFinishing()
        default: break
        }
    }

    // Once the microphone is off, request only enough time to drain and
    // receive paused/done. This task never keeps a recording alive.
    private func beginFinishing() {
        guard finishingTask == .invalid else { return }
        finishingTask = UIApplication.shared.beginBackgroundTask(withName: "提交课堂文稿") { [weak self] in
            self?.endFinishing()
        }
    }

    private func endFinishing() {
        guard finishingTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(finishingTask)
        finishingTask = .invalid
    }
}

/// Only perform() crosses threads. The session, callbacks and timer stay
/// confined to queue, including cancellation after asynchronous disconnects.
private final class RecordingWorker: @unchecked Sendable {
    private let queue: DispatchQueue
    private let session: RecordingSession
    private var timer: DispatchSourceTimer?

    init(publish: @escaping (RecordingSnapshot) -> Void) {
        let queue = DispatchQueue(label: "ClassroomASR.recording", qos: .userInitiated)
        self.queue = queue
        session = RecordingSession(
            microphone: AudioCapture(queue: queue),
            connect: { url, callback in WebSocketClient(url: url, queue: queue, emit: callback) },
            publish: publish
        )
    }

    func perform(_ action: @escaping @Sendable (RecordingSession) -> Void) {
        queue.async {
            action(self.session)
            self.scheduleChecks()
        }
    }

    private func scheduleChecks() {
        let state = session.snapshot
        if state.phase == .idle || (state.phase == .paused && state.connection == .offline) {
            timer?.cancel()
            timer = nil
            return
        }
        guard timer == nil else { return }
        let source = DispatchSource.makeTimerSource(queue: queue)
        source.schedule(deadline: .now() + 0.5, repeating: .milliseconds(500), leeway: .milliseconds(100))
        source.setEventHandler { [weak self] in
            self?.session.tick()
            self?.scheduleChecks()
        }
        timer = source
        source.resume()
    }
}
