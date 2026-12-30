import Foundation

/// One FIFO for the lifetime of a recording. Sending only peeks at offsets.
/// Bytes are discarded only when confirmed by the server via ackUpTo(samples:).
/// File-backed while offline so a class-length outage doesn't exhaust RAM.
final class PCMBacklog {
    static let bytesPerSecond = 16_000 * MemoryLayout<Int16>.size
    static let compactThreshold: UInt64 = 4 * 1024 * 1024
    private let memoryLimit: Int
    private let directory: URL
    private var memory = Data()
    private var file: FileHandle?
    private(set) var offset: UInt64 = 0
    private(set) var count = 0
    private(set) var baseSampleOffset: UInt64 = 0
    private(set) var totalCapturedSamples: UInt64 = 0
    var isSpilled: Bool { file != nil }
    var unackedSamples: UInt64 {
        totalCapturedSamples > baseSampleOffset ? totalCapturedSamples - baseSampleOffset : 0
    }

    init(memoryLimit: Int = 8 * PCMBacklog.bytesPerSecond,
         directory: URL = FileManager.default.temporaryDirectory) {
        self.memoryLimit = memoryLimit
        self.directory = directory
    }

    func append(_ pcm: Data) throws {
        guard !pcm.isEmpty else { return }
        if file == nil, count + pcm.count > memoryLimit {
            let fresh = try createTempFile()
            try fresh.write(contentsOf: memory)
            file = fresh
            memory = Data()
        }
        if let file {
            try file.seek(toOffset: offset + UInt64(count))
            try file.write(contentsOf: pcm)
        } else {
            memory.append(pcm)
        }
        count += pcm.count
        totalCapturedSamples += UInt64(pcm.count / MemoryLayout<Int16>.size)
    }

    func peek(_ limit: Int) throws -> Data {
        let size = min(count, limit)
        guard let file else { return Data(memory.prefix(size)) }
        try file.seek(toOffset: offset)
        guard let chunk = try file.read(upToCount: size), chunk.count == size else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return chunk
    }

    /// Peek up to `maxBytes` (even-aligned for PCM16) starting at `fromSample` without consuming bytes.
    func peekChunk(maxBytes: Int, fromSample: UInt64) throws -> (startSample: UInt64, data: Data)? {
        guard maxBytes >= 2 else { return nil }
        let alignedMax = maxBytes & ~1
        let startSample = max(fromSample, baseSampleOffset)
        let deltaSamples = startSample - baseSampleOffset
        let (byteOffset, overflow) = deltaSamples.multipliedReportingOverflow(by: 2)
        guard !overflow, byteOffset < UInt64(count) else { return nil }
        let available = count - Int(byteOffset)
        let size = min(available, alignedMax) & ~1
        guard size > 0 else { return nil }
        let chunk: Data
        if let file {
            try file.seek(toOffset: offset + byteOffset)
            guard let read = try file.read(upToCount: size), read.count == size else {
                throw CocoaError(.fileReadCorruptFile)
            }
            chunk = read
        } else {
            let start = memory.startIndex + Int(byteOffset)
            chunk = Data(memory[start..<(start + size)])
        }
        return (startSample: startSample, data: chunk)
    }

    /// Consume only bytes durably confirmed by the server's `acked_audio_samples`.
    func ackUpTo(samples: UInt64) {
        guard samples > baseSampleOffset else { return }
        let bufferedSamples = UInt64(count / MemoryLayout<Int16>.size)
        let advanceSamples = min(samples - baseSampleOffset, bufferedSamples)
        guard advanceSamples > 0 else { return }
        let advanceBytes = Int(advanceSamples * UInt64(MemoryLayout<Int16>.size))
        consume(advanceBytes)
    }

    func consume(_ bytes: Int) {
        precondition((0...count).contains(bytes))
        let advancedSamples = UInt64(bytes / MemoryLayout<Int16>.size)
        if bytes == count {
            baseSampleOffset += advancedSamples
            clearStorage()
            return
        }
        if file != nil {
            offset += UInt64(bytes)
            count -= bytes
            baseSampleOffset += advancedSamples
            if count <= memoryLimit {
                reclaimToMemory()
            } else if offset >= Self.compactThreshold && offset >= UInt64(count) {
                // Never copy more data than we've drained since the last compaction.
                // Rewriting the full tail every 4 MiB costs quadratic I/O after long outages.
                compactFile()
            }
        } else {
            memory.removeFirst(bytes)
            count -= bytes
            baseSampleOffset += advancedSamples
        }
    }

    private func createTempFile() throws -> FileHandle {
        let url = directory.appendingPathComponent(UUID().uuidString)
        #if os(iOS)
        let options: Data.WritingOptions = [.withoutOverwriting, .completeFileProtectionUntilFirstUserAuthentication]
        #else
        let options: Data.WritingOptions = [.withoutOverwriting]
        #endif
        try Data().write(to: url, options: options)
        // Keep only the open descriptor. No recoverable recording file
        // remains after process termination, even following a crash.
        defer { try? FileManager.default.removeItem(at: url) }
        return try FileHandle(forUpdating: url)
    }

    private func reclaimToMemory() {
        guard let file else { return }
        do {
            try file.seek(toOffset: offset)
            guard let remaining = try file.read(upToCount: count), remaining.count == count else { return }
            memory = remaining
            try? file.close()
            self.file = nil
            offset = 0
        } catch {
            // Keep file-backed state intact if reading back fails.
        }
    }

    private func compactFile() {
        guard let oldFile = file else { return }
        var newFile: FileHandle?
        do {
            let fresh = try createTempFile()
            newFile = fresh
            try oldFile.seek(toOffset: offset)
            var remaining = count
            let chunkSize = 256 * 1024
            while remaining > 0 {
                let want = min(remaining, chunkSize)
                guard let chunk = try oldFile.read(upToCount: want), chunk.count == want else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                try fresh.write(contentsOf: chunk)
                remaining -= chunk.count
            }
            try? oldFile.close()
            file = fresh
            offset = 0
        } catch {
            try? newFile?.close()
            // Keep oldFile and offset intact if compaction fails.
        }
    }

    private func clearStorage() {
        try? file?.close()
        file = nil
        memory = Data()
        count = 0
        offset = 0
    }

    func clear() {
        clearStorage()
        baseSampleOffset = 0
        totalCapturedSamples = 0
    }
}
