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

    func testPeekChunkAndAckUpToPreserveSamplesAcrossSpill() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let fifo = PCMBacklog(memoryLimit: 8, directory: folder)
        try fifo.append(Data([10, 11, 12, 13, 14, 15])) // 3 samples [0..3)
        try fifo.append(Data([16, 17, 18, 19, 20, 21])) // 3 samples [3..6), triggers spill
        XCTAssertTrue(fifo.isSpilled)
        XCTAssertEqual(fifo.baseSampleOffset, 0)
        XCTAssertEqual(fifo.totalCapturedSamples, 6)

        // Peeking does not consume or shift offsets.
        let c1 = try XCTUnwrap(fifo.peekChunk(maxBytes: 4, fromSample: 0))
        XCTAssertEqual(c1.startSample, 0)
        XCTAssertEqual(c1.data, Data([10, 11, 12, 13]))
        let c2 = try XCTUnwrap(fifo.peekChunk(maxBytes: 6, fromSample: 2))
        XCTAssertEqual(c2.startSample, 2)
        XCTAssertEqual(c2.data, Data([14, 15, 16, 17, 18, 19]))
        XCTAssertEqual(fifo.count, 12)

        // Acking up to sample 2 consumes 4 bytes; stale ack (1) is a no-op.
        fifo.ackUpTo(samples: 2)
        fifo.ackUpTo(samples: 1)
        XCTAssertEqual(fifo.baseSampleOffset, 2)
        XCTAssertEqual(fifo.count, 8)
        XCTAssertFalse(fifo.isSpilled)

        // Asking from an already-acked sample clamps to baseSampleOffset.
        let c3 = try XCTUnwrap(fifo.peekChunk(maxBytes: 16, fromSample: 0))
        XCTAssertEqual(c3.startSample, 2)
        XCTAssertEqual(c3.data, Data([14, 15, 16, 17, 18, 19, 20, 21]))

        // Acking everything leaves baseSampleOffset == totalCapturedSamples.
        fifo.ackUpTo(samples: 6)
        XCTAssertEqual(fifo.count, 0)
        XCTAssertEqual(fifo.baseSampleOffset, 6)
        XCTAssertEqual(fifo.totalCapturedSamples, 6)
        XCTAssertNil(try fifo.peekChunk(maxBytes: 4, fromSample: 6))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), [])
    }

    func testFailedSpillKeepsExistingUnsentBytes() throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let fifo = PCMBacklog(memoryLimit: 2, directory: missing)
        try fifo.append(Data([1, 2]))
        XCTAssertThrowsError(try fifo.append(Data([3, 4])))
        XCTAssertEqual(try fifo.peek(10), Data([1, 2]))
        XCTAssertEqual(fifo.totalCapturedSamples, 1)
    }

    func testLongOutageCompactsOnlyAfterDrainingAtLeastHalfOfFile() throws {
        let fifo = PCMBacklog()
        let block = Int(PCMBacklog.compactThreshold)
        for tag in 0..<4 {
            try fifo.append(Data(repeating: UInt8(tag), count: block))
        }
        XCTAssertNil(try fifo.peekChunk(maxBytes: 100, fromSample: .max))
        fifo.ackUpTo(samples: UInt64(block / 2))
        XCTAssertEqual(fifo.offset, UInt64(block), "A 4 MiB ACK should not rewrite a 12 MiB tail")
        XCTAssertEqual(try fifo.peek(2), Data([1, 1]))
        fifo.ackUpTo(samples: UInt64(block))
        XCTAssertEqual(fifo.offset, 0)
        XCTAssertEqual(try fifo.peek(2), Data([2, 2]))
        try fifo.append(Data([4, 4]))
        let boundary = try XCTUnwrap(fifo.peekChunk(maxBytes: 4, fromSample: UInt64(2 * block - 1)))
        XCTAssertEqual(boundary.data, Data([3, 3, 4, 4]))
        fifo.ackUpTo(samples: fifo.totalCapturedSamples)
        XCTAssertFalse(fifo.isSpilled)
        XCTAssertEqual(fifo.count, 0)
    }

    func testReusedBufferSineWaveResamplingHasNoDiscontinuities() throws {
        for (rate, frames) in [(48_000, 4_800), (44_100, 4_410)] {
            let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1))
            let encoder = try XCTUnwrap(PCM16Converter(input: format))
            let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
            input.frameLength = AVAudioFrameCount(frames)
            let freq = 440.0
            let amp = 0.5
            let blocks = 20
            var output = Data()
            for block in 0..<blocks {
                let channel = input.floatChannelData![0]
                for i in 0..<frames {
                    let sampleIndex = block * frames + i
                    channel[i] = Float(amp * sin(2.0 * .pi * freq * Double(sampleIndex) / Double(rate)))
                }
                guard case .samples(let pcm) = encoder.convert(input) else {
                    return XCTFail("转换失败: \(rate) Hz")
                }
                output.append(pcm)
            }
            output.append(encoder.finish())
            let sampleCount = output.count / 2
            XCTAssertEqual(sampleCount, 32_000, "输入采样率 \(rate)")

            let samples: [Double] = output.withUnsafeBytes { raw in
                (0..<sampleCount).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 2, as: Int16.self)) }
            }
            // Fit A*sin(wt) + B*cos(wt) on steady-state interior to account for filter group delay.
            let start = 200
            let end = sampleCount - 200
            let w = 2.0 * .pi * freq / 16_000.0
            var ss = 0.0, cc = 0.0, sc = 0.0, sy = 0.0, cy = 0.0
            for i in start..<end {
                let s = sin(w * Double(i))
                let c = cos(w * Double(i))
                let y = samples[i]
                ss += s * s
                cc += c * c
                sc += s * c
                sy += s * y
                cy += c * y
            }
            let det = ss * cc - sc * sc
            let a = (sy * cc - cy * sc) / det
            let b = (cy * ss - sy * sc) / det
            let fittedAmp = hypot(a, b)
            XCTAssertEqual(fittedAmp, amp * 32_767.0, accuracy: 300.0, "振幅偏差: \(rate) Hz")

            var maxErr = 0.0
            var maxStep = 0.0
            for i in start..<end {
                let expected = a * sin(w * Double(i)) + b * cos(w * Double(i))
                maxErr = max(maxErr, abs(samples[i] - expected))
                if i > start { maxStep = max(maxStep, abs(samples[i] - samples[i - 1])) }
            }
            XCTAssertLessThan(maxErr, 50.0, "正弦重采样最大误差过高: \(rate) Hz (\(maxErr) LSB)")
            XCTAssertLessThan(maxStep, 4_000.0, "检测到采样跳变: \(rate) Hz (\(maxStep) LSB)")
        }
    }

    func testSpillCompactsAndReclaimsToMemoryWithoutCorruption() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let fifo = PCMBacklog(memoryLimit: 1024, directory: folder)
        var expected = Data()
        for cycle in 0..<20 {
            let chunk = Data(repeating: UInt8(cycle & 0xFF), count: 800)
            try fifo.append(chunk)
            expected.append(chunk)
            if cycle > 0 {
                XCTAssertTrue(fifo.isSpilled)
                let head = try fifo.peek(600)
                XCTAssertEqual(head, Data(expected.prefix(600)))
                fifo.consume(600)
                expected.removeFirst(600)
                if fifo.count <= 1024 {
                    XCTAssertFalse(fifo.isSpilled)
                    XCTAssertEqual(fifo.offset, 0)
                }
            }
        }
        XCTAssertEqual(try fifo.peek(fifo.count), expected)
        fifo.clear()
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), [])

        let mb = 1024 * 1024
        let makeChunk: (Int) -> Data = { tag in
            var data = Data(count: mb)
            data.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: UInt8.self)
                for i in stride(from: 0, to: mb, by: 4096) {
                    ptr[i] = UInt8((tag + i / 4096) & 0xFF)
                }
            }
            return data
        }

        var nextTag = 0
        var queueTags = [Int]()
        for _ in 0..<2 {
            try fifo.append(makeChunk(nextTag))
            queueTags.append(nextTag)
            nextTag += 1
        }
        XCTAssertTrue(fifo.isSpilled)
        var sawCompaction = false
        for _ in 0..<6 {
            let headTag = queueTags.removeFirst()
            XCTAssertEqual(try fifo.peek(mb), makeChunk(headTag))
            let beforeOffset = fifo.offset
            fifo.consume(mb)
            if beforeOffset + UInt64(mb) >= PCMBacklog.compactThreshold {
                XCTAssertTrue(fifo.isSpilled)
                XCTAssertEqual(fifo.offset, 0, "超过 4MB 偏移后应触发压缩")
                sawCompaction = true
            }
            try fifo.append(makeChunk(nextTag))
            queueTags.append(nextTag)
            nextTag += 1
        }
        XCTAssertTrue(sawCompaction)
        for tag in queueTags {
            XCTAssertEqual(try fifo.peek(mb), makeChunk(tag))
            fifo.consume(mb)
        }
        XCTAssertEqual(fifo.count, 0)
        XCTAssertFalse(fifo.isSpilled)
        XCTAssertEqual(fifo.offset, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), [])
    }

    #if os(iOS)
    func testAppDeclaresBackgroundAudioAndMicrophoneUsage() {
        let info = Bundle.main.infoDictionary
        XCTAssertTrue((info?["UIBackgroundModes"] as? [String])?.contains("audio") == true)
        XCTAssertFalse((info?["NSMicrophoneUsageDescription"] as? String ?? "").isEmpty)
    }
    #endif
}
