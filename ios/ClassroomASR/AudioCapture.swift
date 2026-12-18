import AVFoundation
import Foundation

final class AudioCapture {
    var onPCM: ((Data) -> Void)?
    var onError: ((String) -> Void)?

    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private var running = false

    func start() throws {
        if running { return }
        let session = AVAudioSession.sharedInstance()
        #if compiler(>=6.2)
        let bluetoothOption: AVAudioSession.CategoryOptions = .allowBluetoothHFP
        #else
        let bluetoothOption: AVAudioSession.CategoryOptions = .allowBluetooth
        #endif
        try session.setCategory(.record, mode: .measurement, options: [bluetoothOption])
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
        self.converter = converter
        input.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
            self?.convert(buffer, inputFormat: inputFormat, outputFormat: outputFormat)
        }
        engine.prepare()
        do {
            try engine.start()
            running = true
        } catch {
            input.removeTap(onBus: 0)
            self.converter = nil
            try? session.setActive(false)
            throw error
        }
    }

    func stop() {
        guard running || converter != nil else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        converter = nil
        running = false
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
    }

    private func convert(_ input: AVAudioPCMBuffer, inputFormat: AVAudioFormat, outputFormat: AVAudioFormat) {
        guard running || engine.isRunning, let converter else { return }
        let ratio = outputFormat.sampleRate / inputFormat.sampleRate
        let capacity = AVAudioFrameCount(ceil(Double(input.frameLength) * ratio)) + 256
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else { return }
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
        if let conversionError {
            onError?("音频转换失败：\(conversionError.localizedDescription)")
            return
        }
        guard output.frameLength > 0, let channel = output.int16ChannelData?[0] else { return }
        let byteCount = Int(output.frameLength) * MemoryLayout<Int16>.size
        onPCM?(Data(bytes: channel, count: byteCount))
    }
}
