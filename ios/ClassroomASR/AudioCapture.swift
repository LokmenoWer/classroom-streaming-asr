import AVFoundation
import Foundation

@MainActor
final class AudioCapture {
    var onPCM: ((Data) -> Void)?
    var onError: ((String) -> Void)?

    private var engine: AVAudioEngine?
    private var observers: [NSObjectProtocol] = []
    private var epoch = 0
    private var lastFrame: TimeInterval = 0
    private var awaitingRecovery = false

    func start() throws {
        guard engine == nil else { return }
        let engine = AVAudioEngine()
        let session = AVAudioSession.sharedInstance()
        #if compiler(>=6.2)
        let bluetoothOption: AVAudioSession.CategoryOptions = .allowBluetoothHFP
        #else
        let bluetoothOption: AVAudioSession.CategoryOptions = .allowBluetooth
        #endif
        // Let ordinary playback in another foreground app coexist with capture.
        try session.setCategory(.playAndRecord, mode: .measurement,
                                options: [bluetoothOption, .mixWithOthers, .defaultToSpeaker])
        try session.setPreferredSampleRate(16_000)
        try session.setPreferredIOBufferDuration(0.06)
        try session.setActive(true)

        let input = engine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0 && inputFormat.channelCount > 0,
              let outputFormat = AVAudioFormat(commonFormat: .pcmFormatInt16,
                                               sampleRate: 16_000,
                                               channels: 1,
                                               interleaved: true),
              let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
            try? session.setActive(false)
            throw NSError(domain: "ClassroomASR.Audio", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "麦克风音频格式不受支持"])
        }
        epoch += 1
        let attempt = epoch
        let encoder = PCMEncoder(converter: converter)
        input.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
            let result = encoder.encode(buffer)
            DispatchQueue.main.async {
                guard let self, self.epoch == attempt else { return }
                switch result {
                case .success(let data):
                    guard !data.isEmpty else { return }
                    self.awaitingRecovery = false
                    self.lastFrame = ProcessInfo.processInfo.systemUptime
                    self.onPCM?(data)
                case .failure(let error):
                    self.onError?("音频转换失败：" + error.localizedDescription)
                }
            }
        }
        self.engine = engine
        engine.prepare()
        do {
            try engine.start()
        } catch {
            stop()
            throw error
        }
        lastFrame = ProcessInfo.processInfo.systemUptime
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: AVAudioSession.interruptionNotification,
                               object: session, queue: .main) { [weak self] note in
                guard let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                      AVAudioSession.InterruptionType(rawValue: raw) == .began else { return }
                Task { @MainActor in
                    guard let self, self.epoch == attempt else { return }
                    self.onError?("系统中断了录音，结束通话或其他音频后可继续")
                }
            },
            center.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification,
                               object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    guard let self, self.epoch == attempt else { return }
                    self.onError?("系统音频服务已重置，请点击继续")
                }
            }
        ]
    }

    // Route changes can invalidate the tap even if isRunning remains true.
    func checkInput() {
        guard engine != nil, ProcessInfo.processInfo.systemUptime - lastFrame > 4 else { return }
        guard !awaitingRecovery else {
            onError?("麦克风没有返回音频，请检查输入设备后继续")
            return
        }
        stop()
        awaitingRecovery = true
        do { try start() }
        catch { onError?("麦克风恢复失败：" + error.localizedDescription) }
    }

    func stop() {
        awaitingRecovery = false
        guard let engine else { return }
        epoch += 1
        observers.forEach(NotificationCenter.default.removeObserver)
        observers.removeAll()
        self.engine = nil
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
    }
}

// Owned exclusively by one input tap. The audio thread never reads UI state.
private final class PCMEncoder {
    enum EncodingError: LocalizedError {
        case allocationFailed
        var errorDescription: String? { "无法分配音频缓冲区" }
    }
    let converter: AVAudioConverter
    init(converter: AVAudioConverter) { self.converter = converter }

    func encode(_ input: AVAudioPCMBuffer) -> Result<Data, Error> {
        let outputFormat = converter.outputFormat
        let inputFormat = converter.inputFormat
        let ratio = outputFormat.sampleRate / inputFormat.sampleRate
        let capacity = AVAudioFrameCount(ceil(Double(input.frameLength) * ratio)) + 256
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else {
            return .failure(EncodingError.allocationFailed)
        }
        var supplied = false
        var conversionError: NSError?
        converter.convert(to: output, error: &conversionError) { _, status in
            if supplied {
                status.pointee = .noDataNow
                return nil
            }
            supplied = true
            status.pointee = .haveData
            return input
        }
        if let conversionError { return .failure(conversionError) }
        guard output.frameLength > 0, let channel = output.int16ChannelData?[0] else { return .success(Data()) }
        return .success(Data(bytes: channel, count: Int(output.frameLength) * MemoryLayout<Int16>.size))
    }
}
