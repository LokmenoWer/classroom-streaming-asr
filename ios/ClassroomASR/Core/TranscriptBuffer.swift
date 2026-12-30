import Foundation

struct TranscriptBuffer: Equatable {
    private(set) var docVersion: Int = 0
    // A recording snapshot is also retained by the UI. Keep the frequently
    // replaced draft separate so Swift needn't copy every previous segment.
    private var prefixSegments: [DocSegment] = []
    private var draft: DocSegment?
    var confirmedSegments: [DocSegment] {
        guard let draft else { return prefixSegments }
        return prefixSegments + [draft]
    }
    private(set) var pendingEdits: [PendingEdit] = []
    private(set) var appliedEditIDs: Set<String> = []
    private(set) var needsResync = false
    private var conflictEditIDs: Set<String> = []
    var hasEditConflict: Bool { !conflictEditIDs.isEmpty }
    var editConflictCount: Int { conflictEditIDs.count }

    // Legacy v1 compatibility storage (merged cleanly into displayed view when used).
    private var legacyStable = ""
    private var legacyLive = ""
    private var usesV2 = false

    /// Shared by successive snapshots, including those skipped during scrolling.
    /// Identity proves that both text and styling are unchanged for the entire prefix.
    private final class RenderedPrefix: Equatable {
        let runs: [StyledRun]
        let utf16Count: Int
        let hasDraft: Bool

        init(_ runs: [StyledRun]) {
            self.runs = runs
            utf16Count = runs.reduce(0) { $0 + $1.text.utf16.count }
            hasDraft = runs.contains(where: \.isDraftLike)
        }

        static func == (lhs: RenderedPrefix, rhs: RenderedPrefix) -> Bool {
            lhs === rhs || (lhs.utf16Count == rhs.utf16Count && lhs.runs == rhs.runs)
        }
    }

    private var rendered = RenderedPrefix([])
    private var draftRuns: [StyledRun] {
        guard let draft, !draft.text.isEmpty else { return [] }
        return [StyledRun(segment: draft)]
    }

    var displayedRuns: [StyledRun] {
        var runs = rendered.runs
        if let draft, !draft.text.isEmpty { appendRun(StyledRun(segment: draft), to: &runs) }
        return runs
    }
    var displayedText: String { rendered.runs.map(\.text).joined() + (draft?.text ?? "") }

    var text: String { displayedText }
    var isEmpty: Bool { rendered.runs.isEmpty && (draft?.text ?? "").isEmpty }
    var pendingEditCount: Int { pendingEdits.count }

    var confirmedText: String {
        if usesV2 { return confirmedSegments.map(\.text).joined() }
        return legacyStable + legacyLive
    }

    var stableText: String {
        if !usesV2 && pendingEdits.isEmpty { return legacyStable }
        var out = ""
        for run in displayedRuns where !run.isDraftLike { out.append(run.text) }
        return out
    }

    var liveText: String {
        if !usesV2 && pendingEdits.isEmpty { return legacyLive }
        var out = ""
        for run in displayedRuns where run.isDraftLike { out.append(run.text) }
        return out
    }

    var hasDraftText: Bool {
        rendered.hasDraft || draft?.text.isEmpty == false
    }

    var styledRuns: [StyledRun] {
        displayedRuns
    }

    init() {}

    // MARK: - Protocol v2 Atomic Document Operations

    mutating func applySnapshot(docVersion: Int, segments: [DocSegment], ackedEditIDs: [String] = []) {
        usesV2 = true
        self.docVersion = docVersion
        prefixSegments = segments
        draft = nil
        removeAckedEdits(ackedEditIDs)
        needsResync = false
        recomputeDisplay()
    }

    /// Applies a v2 `doc_patch` atomically along with `acked_edit_ids`.
    /// Returns `false` and flags `needsResync = true` on version gap or out-of-range indices.
    @discardableResult
    mutating func applyPatch(baseVersion: Int,
                             docVersion: Int,
                             replaceFrom: Int,
                             deleteCount: Int,
                             segments: [DocSegment],
                             ackedEditIDs: [String] = []) -> Bool {
        // Ignore stale or already-applied patches without regressing state.
        if docVersion <= self.docVersion && baseVersion < self.docVersion {
            markAppliedEdits(ackedEditIDs)
            return true
        }
        let count = prefixSegments.count + (draft == nil ? 0 : 1)
        guard baseVersion == self.docVersion,
              docVersion >= baseVersion,
              replaceFrom >= 0,
              deleteCount >= 0,
              replaceFrom <= count,
              deleteCount <= count - replaceFrom else {
            needsResync = true
            return false
        }
        self.docVersion = docVersion
        needsResync = false
        if usesV2 && pendingEdits.isEmpty,
           replaceFrom == prefixSegments.count, deleteCount == count - replaceFrom,
           segments.isEmpty || (segments.count == 1 && segments[0].state == .draft) {
            draft = segments.first
            removeAckedEdits(ackedEditIDs)
            return true
        }
        usesV2 = true
        foldDraftIntoPrefix()
        prefixSegments.replaceSubrange(replaceFrom..<(replaceFrom + deleteCount), with: segments)
        removeAckedEdits(ackedEditIDs)
        recomputeDisplay()
        return true
    }

    /// Removes edit from `pendingEdits` on terminal ack statuses; keeps pending on `"deferred"` / `"persist_failed"`.
    mutating func applyEditAck(editID: String, status: String) {
        switch status {
        case "applied", "duplicate":
            markAppliedEdits([editID])
        case "conflict_kept_user", "conflict":
            // The server sends the patch before edit_ack. Acknowledging the
            // edit in that patch does not mean we've already seen its status.
            conflictEditIDs.insert(editID)
            markAppliedEdits([editID])
        case "deferred", "persist_failed":
            break
        default:
            break
        }
    }

    mutating func markAppliedEdits(_ editIDs: [String]) {
        guard !editIDs.isEmpty else { return }
        let before = pendingEdits.count
        removeAckedEdits(editIDs)
        if pendingEdits.count != before { recomputeDisplay() }
    }

    mutating func enqueueEdit(_ edit: PendingEdit) {
        guard !edit.ops.isEmpty,
              !appliedEditIDs.contains(edit.edit_id),
              !pendingEdits.contains(where: { $0.edit_id == edit.edit_id }) else { return }
        pendingEdits.append(edit)
        recomputeDisplay()
    }

    mutating func clearResyncFlag() {
        needsResync = false
    }

    private mutating func removeAckedEdits(_ ids: [String]) {
        guard !ids.isEmpty else { return }
        let ackSet = Set(ids)
        appliedEditIDs.formUnion(ackSet)
        pendingEdits.removeAll { ackSet.contains($0.edit_id) }
    }

    // MARK: - Legacy v1 Compatibility

    /// Returns nil for a rewritten prefix, and an empty suffix for a draft-only change.
    func correctionSuffix(after old: TranscriptBuffer) -> String? {
        let currentStable = stableText
        let oldStable = old.stableText
        if currentStable.utf8.elementsEqual(oldStable.utf8) { return "" }
        let prefix = oldStable.utf8
        guard currentStable.utf8.starts(with: prefix) else { return nil }
        return String(decoding: currentStable.utf8.dropFirst(prefix.count), as: UTF8.self)
    }

    mutating func receive(_ packet: ServerMessage) {
        // Only the corrected field is a delta. Both draft fields are snapshots.
        if packet.stage == "corrected", let correction = packet.text {
            legacyStable.append(contentsOf: correction)
        }
        legacyLive = [packet.pending_text, packet.draft_text].compactMap { $0 }.joined()
        if !usesV2 { recomputeDisplay() }
    }

    mutating func finishLive(keepDraft: Bool = false) {
        if usesV2 {
            if keepDraft {
                foldDraftIntoPrefix()
                var changed = false
                for idx in prefixSegments.indices where prefixSegments[idx].isDraftLike {
                    prefixSegments[idx].state = .provisional
                    changed = true
                }
                if changed { recomputeDisplay() }
            }
            return
        }
        if keepDraft { legacyStable.append(contentsOf: legacyLive) }
        legacyLive.removeAll()
        recomputeDisplay()
    }

    mutating func replacePrefix(_ original: String, with replacement: String) {
        if usesV2 {
            let current = displayedText
            guard current.utf8.starts(with: original.utf8) else { return }
            let additions = String(decoding: current.utf8.dropFirst(original.utf8.count), as: UTF8.self)
            let ops = DiffEngine.diff(original: current, edited: replacement + additions)
            if !ops.isEmpty {
                enqueueEdit(PendingEdit(edit_id: "local_\(UUID().uuidString.prefix(8))",
                                        base_version: docVersion,
                                        ops: ops))
            }
            return
        }
        // A new correction can even extend the last grapheme of the snapshot.
        // Compare and slice at its original byte boundary.
        let current = legacyStable.utf8
        guard current.starts(with: original.utf8) else { return }
        let additions = current.dropFirst(original.utf8.count)
        legacyStable = replacement + String(decoding: additions, as: UTF8.self)
        recomputeDisplay()
    }

    // MARK: - Incremental UI Diff

    /// Computes a minimal UTF-16 suffix replacement from `old` to `self` using exact UTF-8 byte equality
    /// so NFC/NFD rewrites and style flips are always refreshed cleanly without touching earlier selections.
    func textPatch(after old: TranscriptBuffer) -> (keepUTF16: Int, insertedRuns: [StyledRun]) {
        let sharedPrefix = rendered === old.rendered
        let oldRuns = sharedPrefix ? old.draftRuns : old.displayedRuns
        let newRuns = sharedPrefix ? draftRuns : displayedRuns
        var runIdx = 0
        var keepUTF16 = sharedPrefix ? rendered.utf16Count : 0

        while runIdx < oldRuns.count && runIdx < newRuns.count {
            let a = oldRuns[runIdx]
            let b = newRuns[runIdx]
            if a.isDraftLike == b.isDraftLike &&
                a.isUncertain == b.isUncertain &&
                a.isBreak == b.isBreak &&
                a.text.utf8.elementsEqual(b.text.utf8) {
                keepUTF16 += a.text.utf16.count
                runIdx += 1
            } else {
                break
            }
        }

        if runIdx < oldRuns.count && runIdx < newRuns.count {
            let a = oldRuns[runIdx]
            let b = newRuns[runIdx]
            if a.isDraftLike == b.isDraftLike &&
                a.isUncertain == b.isUncertain &&
                a.isBreak == b.isBreak {
                let aUTF8 = Array(a.text.utf8)
                let bUTF8 = Array(b.text.utf8)
                var shared = 0
                let limit = min(aUTF8.count, bUTF8.count)
                while shared < limit && aUTF8[shared] == bUTF8[shared] {
                    shared += 1
                }
                // Walk back to a UTF-8 scalar boundary so we never split a multi-byte character.
                while shared > 0 && shared < aUTF8.count && (aUTF8[shared] & 0xC0) == 0x80 {
                    shared -= 1
                }
                while shared > 0 && shared < bUTF8.count && (bUTF8[shared] & 0xC0) == 0x80 {
                    shared -= 1
                }
                if shared > 0 {
                    let prefix = String(decoding: aUTF8[0..<shared], as: UTF8.self)
                    keepUTF16 += prefix.utf16.count
                    var tail: [StyledRun] = []
                    if shared < bUTF8.count {
                        let rest = String(decoding: bUTF8[shared...], as: UTF8.self)
                        tail.append(StyledRun(text: rest, isDraftLike: b.isDraftLike,
                                              isUncertain: b.isUncertain, state: b.state, isBreak: b.isBreak))
                    }
                    if runIdx + 1 < newRuns.count {
                        tail.append(contentsOf: newRuns[(runIdx + 1)...])
                    }
                    return (keepUTF16, tail)
                }
            }
        }

        let remaining = runIdx < newRuns.count ? Array(newRuns[runIdx...]) : []
        return (keepUTF16, remaining)
    }

    // MARK: - Display Computation

    private mutating func foldDraftIntoPrefix() {
        guard let draft else { return }
        prefixSegments.append(draft)
        self.draft = nil
    }

    private mutating func recomputeDisplay() {
        // Edits may cross the boundary. Resolve them against the complete
        // document until the server acknowledges the final pending edit.
        if !pendingEdits.isEmpty {
            foldDraftIntoPrefix()
        } else if draft == nil, prefixSegments.last?.state == .draft {
            draft = prefixSegments.removeLast()
        }
        let baseRuns = buildBaseRuns()
        if pendingEdits.isEmpty {
            rendered = RenderedPrefix(baseRuns)
            return
        }

        // Overlay pending edits in order onto scalar-tagged characters so edits never regress.
        struct TaggedScalar {
            let scalar: Unicode.Scalar
            let isDraftLike: Bool
            let isUncertain: Bool
            let state: SegmentState
            let isBreak: Bool
        }

        var tagged: [TaggedScalar] = []
        for run in baseRuns {
            for scalar in run.text.unicodeScalars {
                tagged.append(TaggedScalar(scalar: scalar,
                                           isDraftLike: run.isDraftLike,
                                           isUncertain: run.isUncertain,
                                           state: run.state,
                                           isBreak: run.isBreak))
            }
        }

        for edit in pendingEdits {
            let scalars = tagged.map(\.scalar)
            var resolved: [(Range<Int>, [Unicode.Scalar])] = []
            for op in edit.ops {
                if let range = DiffEngine.resolveRange(for: op, in: scalars) {
                    resolved.append((range, Array(op.new_text.unicodeScalars)))
                }
            }
            resolved.sort { $0.0.lowerBound > $1.0.lowerBound }
            var lastLower = Int.max
            for (range, replacement) in resolved where range.upperBound <= lastLower {
                let inserted = replacement.map {
                    TaggedScalar(scalar: $0, isDraftLike: false, isUncertain: false, state: .provisional, isBreak: false)
                }
                tagged.replaceSubrange(range, with: inserted)
                lastLower = range.lowerBound
            }
        }

        var runs: [StyledRun] = []
        var bufferScalars: [Unicode.Scalar] = []
        var activeStyle: (Bool, Bool, SegmentState, Bool)?

        func flush() {
            guard !bufferScalars.isEmpty, let style = activeStyle else { return }
            runs.append(StyledRun(text: String(String.UnicodeScalarView(bufferScalars)),
                                  isDraftLike: style.0, isUncertain: style.1,
                                  state: style.2, isBreak: style.3))
            bufferScalars.removeAll(keepingCapacity: true)
        }

        for item in tagged {
            let style = (item.isDraftLike, item.isUncertain, item.state, item.isBreak)
            if let current = activeStyle, current.0 == style.0 && current.1 == style.1 && current.3 == style.3 {
                bufferScalars.append(item.scalar)
            } else {
                flush()
                activeStyle = style
                bufferScalars.append(item.scalar)
            }
        }
        flush()

        rendered = RenderedPrefix(runs)
    }

    private func buildBaseRuns() -> [StyledRun] {
        var runs: [StyledRun] = []
        if usesV2 {
            for segment in prefixSegments where !segment.text.isEmpty {
                appendRun(StyledRun(segment: segment), to: &runs)
            }
            return runs
        }
        if !legacyStable.isEmpty {
            runs.append(StyledRun(text: legacyStable, isDraftLike: false, isUncertain: false, state: .finalized, isBreak: false))
        }
        if !legacyLive.isEmpty {
            runs.append(StyledRun(text: legacyLive, isDraftLike: true, isUncertain: false, state: .draft, isBreak: false))
        }
        return runs
    }

    private func appendRun(_ run: StyledRun, to runs: inout [StyledRun]) {
        let last = runs.count - 1
        if last >= 0,
           runs[last].isDraftLike == run.isDraftLike,
           runs[last].isUncertain == run.isUncertain,
           runs[last].isBreak == run.isBreak {
            runs[last].text.append(run.text)
        } else {
            runs.append(run)
        }
    }
}

private extension StyledRun {
    init(segment: DocSegment) {
        self.init(text: segment.text, isDraftLike: segment.isDraftLike, isUncertain: segment.uncertain,
                  state: segment.state, isBreak: segment.isBreak)
    }
}
