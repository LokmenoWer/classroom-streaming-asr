import AVFoundation

/// One converter per input graph. Preserve resampling state between callbacks.
final class PCM16Converter {
    private let converter: AVAudioConverter
    // Only teardown can contend with the tap, after the graph has stopped.
    private let lock = NSLock()
    private var finished = false
    private var output: AVAudioPCMBuffer?

    init?(input: AVAudioFormat) {
        guard let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000,
                                         channels: 1, interleaved: true),
              let converter = AVAudioConverter(from: input, to: target) else { return nil }
        self.converter = converter
    }

    func convert(_ input: AVAudioPCMBuffer) -> MicrophoneEvent {
        lock.lock()
        defer { lock.unlock() }
        guard !finished, input.format == converter.inputFormat else { return .inputChanged }
        let ratio = converter.outputFormat.sampleRate / input.format.sampleRate
        let size = AVAudioFrameCount(ceil(Double(input.frameLength) * ratio)) + 64
        if (output?.frameCapacity ?? 0) < size {
            output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: size)
        }
        guard let output else { return .inputChanged }
        var available = true
        var data = Data()
        while true {
            output.frameLength = 0
            var error: NSError?
            let result = converter.convert(to: output, error: &error) { _, status in
                guard available else { status.pointee = .noDataNow; return nil }
                available = false
                status.pointee = .haveData
                return input
            }
            guard result != .error, error == nil, let samples = output.int16ChannelData else { return .inputChanged }
            if output.frameLength > 0 {
                data.append(Data(bytes: samples[0], count: Int(output.frameLength) * 2))
            }
            if result != .haveData || output.frameLength == 0 { break }
        }
        return .samples(data)
    }

    // .noDataNow can leave a partial resampling window in the converter.
    func finish() -> Data {
        lock.lock()
        defer { lock.unlock() }
        guard !finished, let output else { return Data() }
        finished = true
        var data = Data()
        while true {
            output.frameLength = 0
            var error: NSError?
            let result = converter.convert(to: output, error: &error) { _, status in
                status.pointee = .endOfStream
                return nil
            }
            guard result != .error, output.frameLength > 0, let samples = output.int16ChannelData else { break }
            data.append(Data(bytes: samples[0], count: Int(output.frameLength) * 2))
            if result == .endOfStream { break }
        }
        return data
    }
}
