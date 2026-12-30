import Foundation

struct HistoryExport: Identifiable {
    enum Format: String { case txt, srt, wav }
    let id = UUID()
    let url: URL
    private init(url: URL) { self.url = url }

    static func filename(_ title: String, format: Format) -> String {
        let illegal = CharacterSet(charactersIn: "/\\:?*\"<>|").union(.controlCharacters)
        let stem = title.components(separatedBy: illegal).joined(separator: "_")
            .trimmingCharacters(in: .whitespacesAndNewlines.union(.init(charactersIn: ".")))
        var safe = ""
        for char in stem {
            if safe.utf8.count + String(char).utf8.count > 152 { break }
            safe.append(char)
        }
        return (safe.isEmpty ? "课堂转录" : safe) + "." + format.rawValue
    }

    static func prepare(_ detail: HistoryDetail, format: Format, client: HistoryClient,
                        progress: @escaping @Sendable (Double) async -> Void) async throws -> HistoryExport {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ClassroomExport-" + UUID().uuidString,
                                                                                isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        let target = dir.appendingPathComponent(filename(detail.item.title, format: format))
        let export = HistoryExport(url: target)
        do {
            try Task.checkCancellation()
            switch format {
            case .txt, .srt:
                let text = format == .txt ? detail.transcript : detail.subtitles()
                try Data(text.utf8).write(to: target, options: .atomic)
            case .wav:
                let total = detail.item.audio_samples
                guard total > 0 else { throw HistoryFailure.audio }
                let header = try HistoryWAV.header(samples: total)
                try header.write(to: target)
                let file = try FileHandle(forWritingTo: target)
                defer { try? file.close() }
                try file.seekToEnd()
                var offset = 0
                while offset < total {
                    try Task.checkCancellation()
                    let frames = min(total - offset, 480_000)
                    let part = try await client.audio(detail.item, from: offset, count: frames)
                    try file.write(contentsOf: part.dropFirst(44))
                    offset += frames
                    await progress(Double(offset) / Double(total))
                }
                try file.synchronize()
            }
            try Task.checkCancellation()
            return export
        } catch {
            export.discard()
            throw error
        }
    }

    func discard() {
        // Only prepare() can construct a value, in its own UUID directory.
        try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
    }
}
