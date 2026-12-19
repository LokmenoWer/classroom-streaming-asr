import Foundation

/// One FIFO for the lifetime of a recording. Sending only peeks at the head.
/// File-backed while offline so a class-length outage doesn't exhaust RAM.
final class PCMBacklog {
    static let bytesPerSecond = 16_000 * MemoryLayout<Int16>.size
    private let memoryLimit: Int
    private let directory: URL
    private var memory = Data()
    private var file: FileHandle?
    private var offset: UInt64 = 0
    private(set) var count = 0

    init(memoryLimit: Int = 8 * PCMBacklog.bytesPerSecond,
         directory: URL = FileManager.default.temporaryDirectory) {
        self.memoryLimit = memoryLimit
        self.directory = directory
    }

    func append(_ pcm: Data) throws {
        if file == nil, count + pcm.count > memoryLimit {
            let url = directory.appendingPathComponent(UUID().uuidString)
            #if os(iOS)
            let options: Data.WritingOptions = [.withoutOverwriting, .completeFileProtectionUntilFirstUserAuthentication]
            #else
            let options: Data.WritingOptions = [.withoutOverwriting]
            #endif
            try memory.write(to: url, options: options)
            // Keep only the open descriptor. No recoverable recording file
            // remains after process termination, even following a crash.
            defer { try? FileManager.default.removeItem(at: url) }
            file = try FileHandle(forUpdating: url)
            memory = Data()
        }
        if let file {
            try file.seek(toOffset: offset + UInt64(count))
            try file.write(contentsOf: pcm)
        } else {
            memory.append(pcm)
        }
        count += pcm.count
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

    func consume(_ bytes: Int) {
        precondition((0...count).contains(bytes))
        if bytes == count { clear(); return }
        if file != nil { offset += UInt64(bytes) }
        else { memory.removeFirst(bytes) }
        count -= bytes
    }

    func clear() {
        try? file?.close()
        file = nil
        memory = Data()
        count = 0
        offset = 0
    }
}
