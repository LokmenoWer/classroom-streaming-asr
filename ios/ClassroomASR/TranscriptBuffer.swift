struct TranscriptBuffer: Equatable {
    private(set) var stableText = ""
    private(set) var liveText = ""

    var text: String { stableText + liveText }
    var isEmpty: Bool { stableText.isEmpty && liveText.isEmpty }

    mutating func receive(_ message: ServerMessage) {
        if message.stage == "corrected" { stableText += message.text ?? "" }
        liveText = (message.pending_text ?? "") + (message.draft_text ?? "")
    }

    mutating func finishLive(keepDraft: Bool = false) {
        // After a disconnect the new server session cannot correct the old tail.
        if keepDraft { stableText += liveText }
        liveText = ""
    }

    mutating func replacePrefix(_ original: String, with edited: String) {
        // Keep corrections that arrived while the snapshot was being edited.
        guard stableText.utf8.starts(with: original.utf8) else { return }
        let suffix = stableText.utf8.dropFirst(original.utf8.count)
        stableText = edited + String(decoding: suffix, as: UTF8.self)
    }
}
