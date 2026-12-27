import Foundation

enum SegmentState: String, Codable, Equatable {
    case draft
    case pendingCorrection = "pending_correction"
    case provisional
    case suspect
    case finalized

    var isDraftLike: Bool {
        self == .draft || self == .pendingCorrection
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = SegmentState(rawValue: raw) ?? .provisional
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

enum SegmentKind: String, Codable, Equatable {
    case speech
    case `break`

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = SegmentKind(rawValue: raw) ?? .speech
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

struct DocSegment: Codable, Equatable, Identifiable {
    let id: String
    var text: String
    var state: SegmentState
    var kind: SegmentKind
    var sample_start: UInt64
    var sample_end: UInt64
    var asr_version: Int
    var uncertain: Bool

    var isDraftLike: Bool { state.isDraftLike }
    var isBreak: Bool { kind == .break }

    init(id: String,
         text: String,
         state: SegmentState,
         kind: SegmentKind = .speech,
         sample_start: UInt64 = 0,
         sample_end: UInt64 = 0,
         asr_version: Int = 0,
         uncertain: Bool = false) {
        self.id = id
        self.text = text
        self.state = state
        self.kind = kind
        self.sample_start = sample_start
        self.sample_end = sample_end
        self.asr_version = asr_version
        self.uncertain = uncertain
    }

    enum CodingKeys: String, CodingKey {
        case id, text, state, kind, sample_start, sample_end, asr_version, uncertain
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        text = try c.decodeIfPresent(String.self, forKey: .text) ?? ""
        state = try c.decodeIfPresent(SegmentState.self, forKey: .state) ?? .provisional
        kind = try c.decodeIfPresent(SegmentKind.self, forKey: .kind) ?? .speech
        sample_start = try c.decodeIfPresent(UInt64.self, forKey: .sample_start) ?? 0
        sample_end = try c.decodeIfPresent(UInt64.self, forKey: .sample_end) ?? 0
        asr_version = try c.decodeIfPresent(Int.self, forKey: .asr_version) ?? 0
        uncertain = try c.decodeIfPresent(Bool.self, forKey: .uncertain) ?? false
    }
}

struct EditOp: Codable, Equatable {
    let start: Int
    let end: Int
    let old_text: String
    let new_text: String
    let left_context: String
    let right_context: String
}

struct PendingEdit: Codable, Equatable, Identifiable {
    let edit_id: String
    let base_version: Int
    let ops: [EditOp]

    var id: String { edit_id }
}

enum SyncState: Equatable {
    case synced
    case pendingSync
    case syncing
    case offline

    var label: String {
        switch self {
        case .synced: return "已同步"
        case .pendingSync: return "待同步"
        case .syncing: return "同步中"
        case .offline: return "离线"
        }
    }
}

struct AudioGapRecord: Codable, Equatable {
    let event_id: String
    let sample_offset: UInt64
    let duration_ms: Int
    let reason: String

    init(event_id: String = "", sample_offset: UInt64 = 0, duration_ms: Int = 0, reason: String = "interrupted") {
        self.event_id = event_id
        self.sample_offset = sample_offset
        self.duration_ms = duration_ms
        self.reason = reason
    }

    enum CodingKeys: String, CodingKey {
        case event_id, sample_offset, duration_ms, reason
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        event_id = try c.decodeIfPresent(String.self, forKey: .event_id) ?? ""
        sample_offset = try c.decodeIfPresent(UInt64.self, forKey: .sample_offset) ?? 0
        duration_ms = try c.decodeIfPresent(Int.self, forKey: .duration_ms) ?? 0
        reason = try c.decodeIfPresent(String.self, forKey: .reason) ?? "interrupted"
    }
}

struct TimelineEvent: Codable, Equatable {
    enum Kind: String, Codable {
        case pause
        case resume
        case audio_gap
    }

    let kind: Kind
    let event_id: String
    let sample_offset: UInt64
    let reason: String?
    let duration_ms: Int?
    var replay: Bool
}

struct DocSnapshotPayload: Codable, Equatable {
    let doc_version: Int
    let segments: [DocSegment]
    let transcript: String?
    let acked_audio_samples: UInt64?
    let recognized_samples: UInt64?
    let acked_edit_ids: [String]?

    enum CodingKeys: String, CodingKey {
        case doc_version, segments, transcript, acked_audio_samples, recognized_samples, acked_edit_ids
    }

    init(doc_version: Int,
         segments: [DocSegment],
         transcript: String? = nil,
         acked_audio_samples: UInt64? = nil,
         recognized_samples: UInt64? = nil,
         acked_edit_ids: [String]? = nil) {
        self.doc_version = doc_version
        self.segments = segments
        self.transcript = transcript
        self.acked_audio_samples = acked_audio_samples
        self.recognized_samples = recognized_samples
        self.acked_edit_ids = acked_edit_ids
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        doc_version = try c.decodeIfPresent(Int.self, forKey: .doc_version) ?? 0
        segments = try c.decodeIfPresent([DocSegment].self, forKey: .segments) ?? []
        transcript = try c.decodeIfPresent(String.self, forKey: .transcript)
        acked_audio_samples = try c.decodeIfPresent(UInt64.self, forKey: .acked_audio_samples)
        recognized_samples = try c.decodeIfPresent(UInt64.self, forKey: .recognized_samples)
        acked_edit_ids = try c.decodeIfPresent([String].self, forKey: .acked_edit_ids)
    }
}

struct StyledRun: Equatable {
    var text: String
    let isDraftLike: Bool
    let isUncertain: Bool
    let state: SegmentState
    let isBreak: Bool
}

enum LectureID {
    static func generate() -> String {
        let hex = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        return "lec_\(hex.prefix(16))"
    }
}
