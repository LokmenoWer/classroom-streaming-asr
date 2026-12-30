import Foundation

enum HistoryFilter: String, CaseIterable, Identifiable {
    case all, starred, incomplete, unfinished, trash, local
    var id: Self { self }

    var title: String {
        switch self {
        case .all: return "全部"
        case .starred: return "星标"
        case .incomplete: return "待核对"
        case .unfinished: return "未结束"
        case .trash: return "回收站"
        case .local: return "本机文稿"
        }
    }
    var icon: String {
        switch self {
        case .all: return "clock"
        case .starred: return "star"
        case .incomplete: return "exclamationmark.circle"
        case .unfinished: return "pause.circle"
        case .trash: return "trash"
        case .local: return "iphone"
        }
    }
}

struct HistoryItem: Identifiable, Codable, Equatable {
    let lecture_id: String
    let revision: String
    let title: String
    let starred: Bool
    let trashed: Bool
    let recorded_at_ms: Int64
    let state: String
    let duration_samples: Int
    let audio_samples: Int
    let complete: Bool?
    let char_count: Int
    let preview: String
    let doc_version: Int
    let can_edit: Bool
    let can_organize: Bool

    var id: String { lecture_id }
    var date: Date { Date(timeIntervalSince1970: Double(recorded_at_ms) / 1000) }
    var duration: String { HistoryTime.clock(duration_samples) }
    var unfinished: Bool { state == "paused" || state == "recording" }
    var status: String {
        if trashed { return "回收站" }
        if unfinished { return "未结束" }
        if state == "legacy" { return "早期录音" }
        if complete == false { return "待核对" }
        return "已保存"
    }

    var valid: Bool {
        !lecture_id.isEmpty && lecture_id.utf8.count <= 128 && !lecture_id.contains("..") &&
        !title.isEmpty && title.unicodeScalars.count <= 80 && preview.count <= 200 &&
        ["saved", "legacy", "paused", "recording"].contains(state) && doc_version >= 0 &&
        !revision.isEmpty && revision.utf8.count <= 128 &&
        (0...Int(UInt32.max - 36) / 2).contains(audio_samples) &&
        duration_samples >= audio_samples && duration_samples <= (1 << 40) &&
        (0...253402300799000).contains(recorded_at_ms) && char_count >= 0
    }
}

struct HistorySegment: Codable, Equatable, Identifiable {
    let id: String
    let text: String
    let kind: String
    let sample_start: Int
    let sample_end: Int
    let failed: Bool
    let edited: Bool

    var isVisible: Bool { kind == "speech" && (!text.isEmpty || failed || edited) }
    var timestamp: String { HistoryTime.clock(sample_start) }
}

struct HistoryPage: Decodable {
    let items: [HistoryItem]
    let next_cursor: String
    let total: Int
    let skipped: Int
    let paired: Bool
    let writable: Bool
}

struct HistoryDetail: Codable, Equatable, Identifiable {
    let item: HistoryItem
    let segments: [HistorySegment]
    let issues: [String]
    let note: String

    var id: String { item.id }
    var transcript: String { segments.map(\.text).joined() }
    var warnings: [String] {
        StreamSession.formatIssues(rawIssues: issues, gapCount: 0, failedSegmentCount: 0,
                                   pendingEditCount: 0, hasBacklog: false)
    }
    var valid: Bool {
        item.valid && note.unicodeScalars.count <= 4000 &&
            Set(segments.map(\.id)).count == segments.count &&
            segments.allSatisfy {
                !$0.id.isEmpty && $0.id.utf8.count <= 128 && $0.sample_start >= 0 && $0.sample_end >= $0.sample_start &&
                $0.sample_end <= 1 << 40 && ($0.kind == "speech" || $0.kind == "break")
            }
    }

    func subtitles() -> String {
        let timed = segments.filter {
            $0.kind == "speech" && $0.sample_end > $0.sample_start &&
            !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        return timed.enumerated().map { index, s in
            let time = HistoryTime.srt(s.sample_start) + " --> " + HistoryTime.srt(s.sample_end)
            let line = s.text.split(whereSeparator: \.isNewline).joined(separator: " ")
            return "\(index + 1)\n\(time)\n\(line)\n"
        }.joined(separator: "\n")
    }
}

struct HistoryChanges: Encodable {
    var title: String?
    var note: String?
    var starred: Bool?
    var trashed: Bool?
}

enum HistoryTime {
    static let rate = 16_000
    static func clock(_ samples: Int) -> String {
        let seconds = max(0, samples / rate)
        let suffix = String(format: "%02d:%02d", seconds / 60 % 60, seconds % 60)
        return seconds < 3600 ? suffix : String(format: "%d:", seconds / 3600) + suffix
    }
    static func srt(_ samples: Int) -> String {
        let ms = max(0, samples) / 16
        return String(format: "%02d:%02d:%02d,%03d", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, ms % 1000)
    }
}

enum HistoryFailure: LocalizedError {
    case server(String, String)
    case unsupported
    case disconnected
    case malformed
    case audio
    case settings

    var errorDescription: String? {
        switch self {
        case .server(_, let message): return message
        case .unsupported: return "电脑未响应历史请求。请确认服务端和自动配对程序均已更新并启动。"
        case .disconnected: return "暂时连不上电脑，请检查网络和转录服务，或查看本机文稿。"
        case .malformed: return "电脑返回的会话格式有误，请更新服务端后重试。"
        case .audio: return "这段录音无法播放，请刷新会话后重试。"
        case .settings: return "请先填写服务器地址和访问令牌，或启用已配对的 Mac。"
        }
    }
}
