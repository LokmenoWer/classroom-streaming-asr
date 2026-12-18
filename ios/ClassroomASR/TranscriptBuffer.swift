import Foundation

struct TranscriptBuffer {
    private(set) var stableText = ""
    private(set) var liveText = ""
    private(set) var stableLength = 0

    var text: String { stableText + liveText }

    mutating func reset() {
        stableText = ""
        liveText = ""
        stableLength = 0
    }

    mutating func appendCorrection(_ correction: String) {
        stableText += correction
        stableLength = stableText.utf16.count
    }

    mutating func updateLive(pending: String, draft: String) {
        liveText = pending + draft
    }

    mutating func finishLive() {
        liveText = ""
        stableLength = stableText.utf16.count
    }

    mutating func replaceWithEditedText(_ editedText: String) {
        stableText = editedText
        liveText = ""
        stableLength = editedText.utf16.count
    }

    func canEdit(range: NSRange) -> Bool {
        range.location >= 0 && NSMaxRange(range) <= stableLength
    }

    mutating func applyEdit(newText: String, range: NSRange, replacement: String) -> Bool {
        guard canEdit(range: range) else { return false }
        let newStableLength = stableLength - range.length + replacement.utf16.count
        guard newStableLength >= 0 && newStableLength <= newText.utf16.count else { return false }
        stableText = (newText as NSString).substring(to: newStableLength)
        stableLength = newStableLength
        return true
    }
}

extension TranscriptBuffer {
    mutating func replacePrefix(_ original: String, with edited: String) -> Bool {
        guard stableText.utf8.starts(with: original.utf8) else { return false }
        let suffix = String(decoding: stableText.utf8.dropFirst(original.utf8.count), as: UTF8.self)
        stableText = edited + suffix
        stableLength = stableText.utf16.count
        return true
    }
}
