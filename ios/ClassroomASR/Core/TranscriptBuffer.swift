import Foundation

struct TranscriptBuffer: Equatable {
    private(set) var stableText = ""
    private(set) var liveText = ""
    var text: String { stableText + liveText }
    var isEmpty: Bool { stableText.isEmpty && liveText.isEmpty }

    mutating func receive(_ packet: ServerMessage) {
        // Only the corrected field is a delta. Both draft fields are snapshots.
        if packet.stage == "corrected", let correction = packet.text {
            stableText.append(contentsOf: correction)
        }
        liveText = [packet.pending_text, packet.draft_text].compactMap { $0 }.joined()
    }

    mutating func finishLive(keepDraft: Bool = false) {
        if keepDraft { stableText.append(contentsOf: liveText) }
        liveText.removeAll()
    }

    mutating func replacePrefix(_ original: String, with replacement: String) {
        // A new correction can even extend the last grapheme of the snapshot.
        // Compare and slice at its original byte boundary.
        let current = stableText.utf8
        guard current.starts(with: original.utf8) else { return }
        let additions = current.dropFirst(original.utf8.count)
        stableText = replacement + String(decoding: additions, as: UTF8.self)
    }
}
