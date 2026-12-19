import AVFoundation
import XCTest
@testable import ClassroomASR

final class AudioPipelineTests: XCTestCase {
    func testResamplingAcrossCallbacksAtCommonInputRates() throws {
        for rate in [8_000, 16_000, 44_100, 48_000] {
            let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1))
            let encoder = try XCTUnwrap(PCM16Converter(input: format))
            let size = AVAudioFrameCount(rate / 10)
            let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: size))
            input.frameLength = size
            for i in 0..<Int(size) { input.floatChannelData![0][i] = 0.25 }
            var output = Data()
            for _ in 0..<10 {
                guard case .samples(let pcm) = encoder.convert(input) else { return XCTFail("转换失败") }
                output.append(pcm)
            }
            output.append(encoder.finish())
            XCTAssertTrue(encoder.finish().isEmpty)
            XCTAssertEqual(output.count, 32_000, "输入采样率 \(rate)")
            let center = output.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16_000, as: Int16.self) }
            XCTAssertEqual(Double(center), 8192, accuracy: 5)
        }
    }

    func testSpillPreservesPartiallyConsumedDataAndDeletesTemporaryFile() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let fifo = PCMBacklog(memoryLimit: 4, directory: folder)
        try fifo.append(Data([0, 1, 2, 3]))
        fifo.consume(2)
        try fifo.append(Data([4, 5, 6]))
        XCTAssertEqual(try fifo.peek(3), Data([2, 3, 4]))
        fifo.consume(3)
        try fifo.append(Data([7, 8]))
        XCTAssertEqual(try fifo.peek(9), Data([5, 6, 7, 8]))
        fifo.consume(4)
        XCTAssertEqual(fifo.count, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), [])
    }

    func testFailedSpillKeepsExistingUnsentBytes() throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let fifo = PCMBacklog(memoryLimit: 2, directory: missing)
        try fifo.append(Data([1, 2]))
        XCTAssertThrowsError(try fifo.append(Data([3, 4])))
        XCTAssertEqual(try fifo.peek(10), Data([1, 2]))
    }

    #if os(iOS)
    func testAppDeclaresBackgroundAudioAndMicrophoneUsage() {
        let info = Bundle.main.infoDictionary
        XCTAssertTrue((info?["UIBackgroundModes"] as? [String])?.contains("audio") == true)
        XCTAssertFalse((info?["NSMicrophoneUsageDescription"] as? String ?? "").isEmpty)
    }
    #endif
}
