import AVFoundation
import Foundation
import OSLog

/// The recording queue owns the engine and observers. Only the tap's converter
/// runs on the audio callback thread. No view, socket or timer owns a tap.
final class AudioCapture: Microphone {
    private let log = Logger(subsystem: "ClassroomASR", category: "Microphone")
    private let queue: DispatchQueue
    private let audio = AVAudioSession.sharedInstance()
    private var engine: AVAudioEngine?
    private var encoder: PCM16Converter?
    private var configurationObserver: NSObjectProtocol?
    private var observers: [NSObjectProtocol] = []
    private var handler: ((MicrophoneEvent) -> Void)?
    private var sessionID = 0
    private var tapID = 0

    init(queue: DispatchQueue) { self.queue = queue }

    func start(_ receive: @escaping (MicrophoneEvent) -> Void) throws {
        dispatchPrecondition(condition: .onQueue(queue))
        HistoryPlaybackSession.beforeCapture()
        handler = receive
        sessionID += 1
        observeSession()
        #if compiler(>=6.2)
        let headset = AVAudioSession.CategoryOptions.allowBluetoothHFP
        #else
        let headset = AVAudioSession.CategoryOptions.allowBluetooth
        #endif
        try audio.setCategory(.playAndRecord, mode: .default, options: [.mixWithOthers, headset, .defaultToSpeaker])
        try rebuild()
    }

    func rebuild() throws {
        dispatchPrecondition(condition: .onQueue(queue))
        // Never relinquish the active background audio session just to
        // replace the graph. iOS may deny a new activation in the background.
        removeGraph()
        try audio.setActive(true)
        let graph = AVAudioEngine()
        let input = graph.inputNode
        let format = input.outputFormat(forBus: 0)
        guard audio.isInputAvailable, format.channelCount > 0, format.sampleRate > 0,
              let encoder = PCM16Converter(input: format) else { throw AudioError.noInput }

        let id = tapID
        let callback: AVAudioNodeTapBlock = { [weak self, queue] buffer, _ in
            let event = encoder.convert(buffer)
            queue.async { [weak self] in
                guard let self, self.tapID == id else { return }
                self.handler?(event)
            }
        }
        // A nil tap format follows the native input rate, including HFP.
        input.installTap(onBus: 0, bufferSize: 2048, format: nil, block: callback)
        engine = graph
        self.encoder = encoder
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: graph, queue: nil
        ) { [weak self, queue] _ in
            queue.async { [weak self] in
                guard let self, self.tapID == id else { return }
                self.handler?(.inputChanged)
            }
        }
        graph.prepare()
        do {
            try graph.start()
            log.info("Input running at \(format.sampleRate, privacy: .public) Hz")
        }
        catch {
            removeGraph()
            throw error
        }
    }

    private func removeGraph() {
        tapID += 1
        if let configurationObserver { NotificationCenter.default.removeObserver(configurationObserver) }
        configurationObserver = nil
        guard let engine else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        self.engine = nil
        encoder = nil
    }

    func stop() -> Data {
        dispatchPrecondition(condition: .onQueue(queue))
        sessionID += 1
        handler = nil
        observers.forEach(NotificationCenter.default.removeObserver)
        observers.removeAll()
        let lastEncoder = encoder
        removeGraph()
        try? audio.setActive(false, options: .notifyOthersOnDeactivation)
        return lastEncoder?.finish() ?? Data()
    }

    private func observe(_ name: Notification.Name, parse: @escaping (Notification) -> MicrophoneEvent?) {
        let id = sessionID
        let observer = NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) {
            [weak self, queue] notification in
            guard let event = parse(notification) else { return }
            queue.async { [weak self] in
                guard let self, self.sessionID == id else { return }
                self.log.info("Audio session notification: \(name.rawValue, privacy: .public)")
                self.handler?(event)
            }
        }
        observers.append(observer)
    }

    private func observeSession() {
        observe(AVAudioSession.routeChangeNotification) { note in
            guard let raw = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
                  let reason = AVAudioSession.RouteChangeReason(rawValue: raw),
                  reason != .categoryChange else { return nil }
            return .inputChanged
        }
        observe(AVAudioSession.mediaServicesWereResetNotification) { _ in .servicesReset }
        #if compiler(>=6.4)
        if #available(iOS 27.0, *) {
            observe(AVAudioSession.didBecomeInactiveNotification) { note in
                let context = note.userInfo?[AVAudioSession.deactivationContextKey] as? AVAudioSession.DeactivationContext
                guard context?.source == .system else { return nil }
                if context?.interruptionContext?.reason == .routeDisconnected { return .inputChanged }
                return .interrupted
            }
            observe(AVAudioSession.resumptionRecommendationNotification) { note in
                let context = note.userInfo?[AVAudioSession.resumptionContextKey] as? AVAudioSession.ResumptionContext
                return .interruptionEnded(resume: context?.recommendation == .shouldResume)
            }
            return
        }
        #endif
        observe(AVAudioSession.interruptionNotification) { note in
            guard let value = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: value) else { return nil }
            if type == .began {
                if #available(iOS 17.0, *),
                   let raw = note.userInfo?[AVAudioSessionInterruptionReasonKey] as? UInt,
                   AVAudioSession.InterruptionReason(rawValue: raw) == .routeDisconnected { return .inputChanged }
                return .interrupted
            }
            let flags = note.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
            return .interruptionEnded(resume: AVAudioSession.InterruptionOptions(rawValue: flags).contains(.shouldResume))
        }
    }

    private enum AudioError: LocalizedError {
        case noInput
        var errorDescription: String? { "没有可用的麦克风，请检查音频输入设备" }
    }
}
