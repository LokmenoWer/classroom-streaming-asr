import Foundation

enum MicrophoneEvent {
    case samples(Data)
    case interrupted
    case interruptionEnded(resume: Bool)
    case inputChanged
    case servicesReset
}

protocol Microphone: AnyObject {
    func start(_ receive: @escaping (MicrophoneEvent) -> Void) throws
    func rebuild() throws
    @discardableResult func stop() -> Data
}

/// A recording is user-initiated. Scene transitions and socket events never
/// grant permission to start it, or end it on behalf of the user.
final class Capture {
    enum State: Equatable {
        case stopped, listening, interrupted, recovering
    }

    private let microphone: Microphone
    private let now: () -> TimeInterval
    private var generation = 0
    private var nextCheck: TimeInterval = 0
    private var attempts = 0
    private(set) var state: State = .stopped
    var onSamples: ((Data) -> Void)?
    var onChange: ((State) -> Void)?
    var onFailure: ((String) -> Void)?

    init(_ microphone: Microphone, now: @escaping () -> TimeInterval) {
        self.microphone = microphone
        self.now = now
    }

    func start() throws {
        guard state == .stopped else { return }
        generation += 1
        let id = generation
        do {
            try microphone.start { [weak self] event in
                guard let self, self.generation == id else { return }
                self.receive(event)
            }
        } catch {
            generation += 1
            microphone.stop()
            throw error
        }
        attempts = 0
        state = .listening
        nextCheck = now() + 3
    }

    @discardableResult func stop() -> Data {
        guard state != .stopped else { return Data() }
        generation += 1
        state = .stopped
        return microphone.stop()
    }

    func check() {
        guard state == .listening || state == .recovering, now() >= nextCheck else { return }
        repair()
    }

    func retryInterrupted() {
        guard state == .interrupted else { return }
        attempts = 0
        repair()
    }

    private func receive(_ event: MicrophoneEvent) {
        switch event {
        case .samples(let pcm):
            guard !pcm.isEmpty, state == .listening || state == .recovering else { return }
            nextCheck = now() + 3
            attempts = 0
            transition(to: .listening)
            onSamples?(pcm)
        case .interrupted:
            transition(to: .interrupted)
        case .interruptionEnded(let resume):
            guard state == .interrupted else { return }
            if resume { retryInterrupted() }
            else { fail("系统未允许自动恢复，请手动继续录音") }
        case .inputChanged:
            guard state == .listening else { return }
            // Let a cluster of route changes settle. A healthy tap cancels
            // the repair by delivering another buffer before this deadline.
            nextCheck = min(nextCheck, now() + 0.4)
        case .servicesReset:
            fail("系统音频服务已重置，请手动继续录音")
        }
    }

    private func repair() {
        guard attempts < 4 else { fail("麦克风未返回音频，请检查输入设备后继续"); return }
        transition(to: .recovering)
        attempts += 1
        do {
            try microphone.rebuild()
            // Wait for actual PCM, not just a successful engine.start().
            nextCheck = now() + 3
        } catch {
            nextCheck = now() + Double(attempts)
        }
    }

    private func transition(to newState: State) {
        guard state != newState else { return }
        state = newState
        onChange?(newState)
    }

    private func fail(_ reason: String) {
        stop()
        onFailure?(reason)
    }
}
