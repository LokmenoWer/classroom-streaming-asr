import CryptoKit
import Foundation

/// Only text is kept on the phone. A different manual token or pairing key
/// must not silently open a previous server's offline copies.
actor HistoryArchive {
    static let keepKey = "keep_classroom_transcripts"
    static let shared = HistoryArchive()
    private let root: URL
    private let files = FileManager.default

    init(root: URL? = nil) {
        self.root = root ?? FileManager.default.urls(for: .applicationSupportDirectory,
                                                       in: .userDomainMask)[0]
            .appendingPathComponent("ClassroomHistory", isDirectory: true)
    }

    nonisolated private static func digest(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    nonisolated static func scope(for settings: ServerSettings) -> String? {
        guard settings.validationError == nil, let url = settings.url else { return nil }
        return digest(url.absoluteString + "\u{0}" +
                      settings.accessToken.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    private func folder(_ scope: String) -> URL {
        root.appendingPathComponent(Self.digest(scope), isDirectory: true)
    }

    private func location(_ id: String, _ scope: String) -> URL {
        folder(scope).appendingPathComponent(Self.digest(id)).appendingPathExtension("json")
    }

    func store(_ detail: HistoryDetail, scope: String) throws {
        guard detail.valid, !detail.item.unfinished else { throw HistoryFailure.malformed }
        let url = location(detail.id, scope)
        if detail.item.trashed {
            try remove(detail.id, scope: scope)
            return
        }
        var dir = folder(scope)
        try files.createDirectory(at: dir, withIntermediateDirectories: true,
                                  attributes: [.posixPermissions: 0o700])
        var options = URLResourceValues()
        options.isExcludedFromBackup = true
        try dir.setResourceValues(options)
        let data = try JSONEncoder().encode(detail)
        #if os(iOS)
        try data.write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        #else
        try data.write(to: url, options: [.atomic])
        #endif
    }

    func contains(_ id: String, scope: String) -> Bool {
        files.fileExists(atPath: location(id, scope).path)
    }

    func read(_ id: String, scope: String) throws -> HistoryDetail {
        let data = try Data(contentsOf: location(id, scope))
        let result = try JSONDecoder().decode(HistoryDetail.self, from: data)
        guard result.id == id, result.valid else { throw HistoryFailure.malformed }
        return result
    }

    func list(scope: String, query: String) throws -> HistoryPage {
        let dir = folder(scope)
        var items: [HistoryItem] = []
        var skipped = 0
        if files.fileExists(atPath: dir.path) {
            let urls = try files.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil,
                                                      options: .skipsHiddenFiles)
            for url in urls where url.pathExtension == "json" {
                try Task.checkCancellation()
                guard let data = try? Data(contentsOf: url),
                      let detail = try? JSONDecoder().decode(HistoryDetail.self, from: data),
                      detail.valid, location(detail.id, scope).lastPathComponent == url.lastPathComponent
                else { skipped += 1; continue }
                if query.isEmpty || detail.item.title.localizedCaseInsensitiveContains(query) ||
                    detail.note.localizedCaseInsensitiveContains(query) ||
                    detail.transcript.localizedCaseInsensitiveContains(query) {
                    items.append(detail.item)
                }
            }
        }
        items.sort { ($0.recorded_at_ms, $0.id) > ($1.recorded_at_ms, $1.id) }
        return HistoryPage(items: items, next_cursor: "", total: items.count, skipped: skipped,
                           paired: false, writable: false)
    }

    func remove(_ id: String, scope: String) throws {
        let url = location(id, scope)
        if files.fileExists(atPath: url.path) { try files.removeItem(at: url) }
    }

    func clear(scope: String) throws {
        let dir = folder(scope)
        if files.fileExists(atPath: dir.path) { try files.removeItem(at: dir) }
    }
}

extension HistoryDetail {
    /// Persist the same receipt that ended this recording, even with an
    /// older server that doesn't yet expose the catalog endpoint.
    static func completed(_ snapshot: RecordingSnapshot) -> HistoryDetail? {
        guard let id = snapshot.lastSavedID, snapshot.phase == .idle else { return nil }
        let date = snapshot.startedAt ?? Date()
        let text = snapshot.transcript.text
        let failed = Set(snapshot.savedFailedIDs)
        var parts = snapshot.transcript.confirmedSegments.map { s in
            HistorySegment(id: s.id, text: s.text, kind: s.kind.rawValue, sample_start: Int(s.sample_start),
                           sample_end: Int(s.sample_end), failed: failed.contains(s.id), edited: false)
        }
        let duration = max(parts.last?.sample_end ?? 0, snapshot.elapsed * HistoryTime.rate)
        // Some versions acknowledge a merged local edit before they echo its
        // segment map. Preserve the visible text in this read-only copy.
        if parts.map(\.text).joined() != text {
            parts = [HistorySegment(id: "saved", text: text, kind: "speech", sample_start: 0,
                                    sample_end: duration, failed: !failed.isEmpty, edited: true)]
        }
        let formatter = DateFormatter()
        formatter.dateFormat = "MM月dd日 HH:mm"
        let item = HistoryItem(lecture_id: id, revision: "local", title: formatter.string(from: date) + " 课堂转录",
                               starred: false, trashed: false,
                               recorded_at_ms: Int64(date.timeIntervalSince1970 * 1000),
                               state: "saved", duration_samples: duration, audio_samples: 0,
                               complete: snapshot.incompleteIssues.isEmpty, char_count: text.count,
                               preview: String(text.prefix(100)), doc_version: snapshot.transcript.docVersion,
                               can_edit: false, can_organize: false)
        return HistoryDetail(item: item, segments: parts, issues: snapshot.incompleteIssues, note: "")
    }
}
