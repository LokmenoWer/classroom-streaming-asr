import XCTest
@testable import ClassroomASR

final class TranscriptBufferTests: XCTestCase {
    private var buffer = TranscriptBuffer()

    private func update(_ correction: String? = nil, pending: String = "", draft: String = "") {
        buffer.receive(ServerMessage(type: "text", stage: correction == nil ? "draft" : "corrected",
                                     text: correction, pending_text: pending, draft_text: draft))
    }

    // MARK: - Legacy Compatibility

    func testCorrectionReplacesLiveText() {
        update("老师", pending: "今天", draft: "讲")
        XCTAssertEqual(buffer.text, "老师今天讲")
        update("今天讲", draft: "内容")
        XCTAssertEqual(buffer.text, "老师今天讲内容")
    }

    func testEditWhileCorrectionsArrive() {
        update("第一段😀")
        let snapshot = buffer.stableText
        update("第二段", pending: "待", draft: "校正")
        buffer.replacePrefix(snapshot, with: "修改")
        XCTAssertEqual(buffer.text, "修改第二段待校正")
        buffer.replacePrefix(snapshot, with: "过期")
        XCTAssertEqual(buffer.text, "修改第二段待校正")
    }

    func testLiveTailCannotBeEditedViaLegacyStableReplacePrefix() {
        update("稳定", draft: "实时")
        buffer.replacePrefix(buffer.text, with: "覆盖")
        XCTAssertEqual(buffer.text, "稳定实时")
    }

    func testEmojiAndInsertionAtStableBoundary() {
        update("A😀B", draft: "尾")
        buffer.replacePrefix("A😀B", with: "AB！")
        XCTAssertEqual(buffer.text, "AB！尾")
    }

    func testPauseAndEditFullTranscript() {
        update("完整", draft: "草稿")
        buffer.finishLive()
        XCTAssertEqual(buffer.text, "完整")
        buffer.replacePrefix("完整", with: "人工修改")
        update("新段")
        XCTAssertEqual(buffer.text, "人工修改新段")
    }

    func testReconnectPreservesUnconfirmedTailOnce() {
        update("正文", pending: "待", draft: "校正")
        buffer.finishLive(keepDraft: true)
        buffer.finishLive(keepDraft: true)
        update("新段")
        XCTAssertEqual(buffer.text, "正文待校正新段")
    }

    func testCorrectionSuffixAfterMergedSnapshotsAndEditing() {
        update("中文😀e", draft: "甲")
        let old = buffer
        update(draft: "乙")
        XCTAssertEqual(buffer.correctionSuffix(after: old), "")
        update("\u{301}第一段")
        update("第二段", draft: "丙")
        XCTAssertEqual(buffer.correctionSuffix(after: old), "\u{301}第一段第二段")
        buffer.replacePrefix(buffer.stableText, with: "改写")
        XCTAssertNil(buffer.correctionSuffix(after: old))
    }

    func testCorrectionSuffixDetectsCanonicalNFCNFDRewrite() {
        var nfd = TranscriptBuffer()
        nfd.receive(ServerMessage(type: "text", stage: "corrected", text: "e\u{301}", draft_text: "尾"))
        var nfc = TranscriptBuffer()
        nfc.receive(ServerMessage(type: "text", stage: "corrected", text: "\u{00E9}", draft_text: "新尾"))
        XCTAssertEqual(nfd.stableText, nfc.stableText)
        XCTAssertNotEqual(nfd.stableText.utf16.count, nfc.stableText.utf16.count)
        XCTAssertNil(nfc.correctionSuffix(after: nfd))
        XCTAssertNil(nfd.correctionSuffix(after: nfc))
    }

    // MARK: - Protocol v2 DiffEngine & Scalar Indexing

    func testDiffEngineUsesUnicodeScalarOffsetsWithEmojiAndCJK() {
        // "A😀B中文测试" has 8 Unicode scalars (UTF-16 length is 9 because 😀 is a surrogate pair).
        let original = "A😀B中文测试"
        let edited = "A😀B英文测试"
        let ops = DiffEngine.diff(original: original, edited: edited)
        XCTAssertEqual(ops.count, 1)
        let op = ops[0]
        XCTAssertEqual(op.start, 3)
        XCTAssertEqual(op.end, 4)
        XCTAssertEqual(op.old_text, "中")
        XCTAssertEqual(op.new_text, "英")
        XCTAssertEqual(op.left_context, "A😀B")
        XCTAssertEqual(op.right_context, "文测试")
        XCTAssertEqual(DiffEngine.apply(ops: ops, to: original), edited)
    }

    func testDiffEngineMultipleDisjointEditsAndContextWindow() {
        let filler = String(repeating: "课堂内容稳定不变", count: 5) // 40 scalars
        let original = "开头错字一" + filler + "结尾错字二"
        let edited = "开头正字一" + filler + "结尾正字二"
        let ops = DiffEngine.diff(original: original, edited: edited)
        XCTAssertEqual(ops.count, 2)
        XCTAssertEqual(ops[0].old_text, "错")
        XCTAssertEqual(ops[0].new_text, "正")
        XCTAssertLessThanOrEqual(ops[0].right_context.unicodeScalars.count, 16)
        XCTAssertEqual(ops[1].old_text, "错")
        XCTAssertEqual(ops[1].new_text, "正")
        XCTAssertLessThanOrEqual(ops[1].left_context.unicodeScalars.count, 16)
        XCTAssertEqual(DiffEngine.apply(ops: ops, to: original), edited)
    }

    func testDiffEngineEmptyNoOpAndPureInsertionDeletion() {
        XCTAssertTrue(DiffEngine.diff(original: "一样", edited: "一样").isEmpty)
        let insertOps = DiffEngine.diff(original: "你好", edited: "你好呀😀")
        XCTAssertEqual(insertOps.count, 1)
        XCTAssertEqual(insertOps[0].old_text, "")
        XCTAssertEqual(insertOps[0].new_text, "呀😀")
        XCTAssertEqual(DiffEngine.apply(ops: insertOps, to: "你好"), "你好呀😀")

        let deleteOps = DiffEngine.diff(original: "删除这一段文字", edited: "删除文字")
        XCTAssertEqual(deleteOps.count, 1)
        XCTAssertEqual(deleteOps[0].old_text, "这一段")
        XCTAssertEqual(deleteOps[0].new_text, "")
        XCTAssertEqual(DiffEngine.apply(ops: deleteOps, to: "删除这一段文字"), "删除文字")
    }

    func testStaleEditsDoNotChangeUnrelatedNumbersOrIgnoreStrongerContext() {
        let original = "温度是5度"
        let ops = DiffEngine.diff(original: original, edited: "温度是7度")
        let unrelated = "温度是6度，打开第5章"
        XCTAssertEqual(DiffEngine.apply(ops: ops, to: unrelated), unrelated)
        // The old scalar offset still contains 5, but belongs to a different phrase.
        let shifted = "打开第5章，温度是5度"
        XCTAssertEqual(DiffEngine.apply(ops: ops, to: shifted), "打开第5章，温度是7度")
        let ambiguous = "今天温度是5度，明天温度是5度"
        XCTAssertEqual(DiffEngine.apply(ops: ops, to: ambiguous), ambiguous)
    }

    func testLongRepeatedAndOverlappingScalarMatches() {
        let text = String(repeating: "课", count: 50_000) + "程"
        let target = String(repeating: "课", count: 10_000) + "程"
        let op = EditOp(start: 0, end: 10_001, old_text: target, new_text: "改",
                        left_context: "", right_context: "")
        XCTAssertEqual(DiffEngine.resolveRange(for: op, in: Array(text.unicodeScalars)), 40_000..<50_001)

        let insertion = EditOp(start: 1, end: 1, old_text: "", new_text: "改",
                               left_context: "😀", right_context: "😀")
        XCTAssertEqual(DiffEngine.apply(ops: [insertion], to: "前😀😀😀"), "前😀😀😀")
        XCTAssertEqual(DiffEngine.apply(ops: [insertion], to: "前😀😀后"), "前😀改😀后")
    }

    // MARK: - Protocol v2 Document State & Atomic Ack

    func testPendingEditOverlayNeverRegressesAcrossPatchesAndAtomicAck() {
        var doc = TranscriptBuffer()
        doc.applySnapshot(docVersion: 1, segments: [
            DocSegment(id: "s1", text: "我们先看倒数。", state: .provisional),
            DocSegment(id: "s2", text: "切线斜率", state: .draft)
        ])
        XCTAssertEqual(doc.text, "我们先看倒数。切线斜率")
        XCTAssertEqual(doc.stableText, "我们先看倒数。")
        XCTAssertEqual(doc.liveText, "切线斜率")

        let ops = DiffEngine.diff(original: doc.text, edited: "我们先看导数。切线斜率")
        doc.enqueueEdit(PendingEdit(edit_id: "e1", base_version: 1, ops: ops))
        XCTAssertEqual(doc.text, "我们先看导数。切线斜率")
        XCTAssertEqual(doc.pendingEditCount, 1)

        // New draft patch arrives WITHOUT acking e1 yet — display must NOT regress!
        let ok = doc.applyPatch(
            baseVersion: 1,
            docVersion: 2,
            replaceFrom: 1,
            deleteCount: 1,
            segments: [DocSegment(id: "s2", text: "切线的斜率是", state: .draft)],
            ackedEditIDs: []
        )
        XCTAssertTrue(ok)
        XCTAssertEqual(doc.docVersion, 2)
        XCTAssertEqual(doc.pendingEditCount, 1)
        XCTAssertEqual(doc.text, "我们先看导数。切线的斜率是")

        // Deferred edit_ack must keep e1 pending.
        doc.applyEditAck(editID: "e1", status: "deferred")
        XCTAssertEqual(doc.pendingEditCount, 1)

        // Atomic patch with acked_edit_ids removes e1 in the exact same state transition.
        let ok2 = doc.applyPatch(
            baseVersion: 2,
            docVersion: 3,
            replaceFrom: 0,
            deleteCount: 1,
            segments: [DocSegment(id: "s1", text: "我们先看导数。", state: .finalized)],
            ackedEditIDs: ["e1"]
        )
        XCTAssertTrue(ok2)
        XCTAssertEqual(doc.pendingEditCount, 0)
        XCTAssertEqual(doc.text, "我们先看导数。切线的斜率是")
    }

    func testPatchVersionMismatchTriggersNeedsResync() {
        var doc = TranscriptBuffer()
        doc.applySnapshot(docVersion: 2, segments: [
            DocSegment(id: "s1", text: "第二版", state: .finalized)
        ])
        let ok = doc.applyPatch(
            baseVersion: 4,
            docVersion: 5,
            replaceFrom: 0,
            deleteCount: 1,
            segments: [DocSegment(id: "s1", text: "第五版", state: .finalized)]
        )
        XCTAssertFalse(ok)
        XCTAssertTrue(doc.needsResync)
        XCTAssertEqual(doc.text, "第二版")

        // Snapshot clears needsResync atomically.
        doc.applySnapshot(docVersion: 5, segments: [
            DocSegment(id: "s1", text: "第五版", state: .finalized)
        ])
        XCTAssertFalse(doc.needsResync)
        XCTAssertEqual(doc.docVersion, 5)
        XCTAssertEqual(doc.text, "第五版")
    }

    func testInvalidPatchCannotOverflowOrRollBackTheDocument() {
        var doc = TranscriptBuffer()
        doc.applySnapshot(docVersion: 2, segments: [DocSegment(id: "a", text: "保留", state: .draft)])
        XCTAssertFalse(doc.applyPatch(baseVersion: 2, docVersion: 3, replaceFrom: 1,
                                      deleteCount: .max, segments: []))
        XCTAssertFalse(doc.applyPatch(baseVersion: 2, docVersion: 1, replaceFrom: 0,
                                      deleteCount: 1, segments: []))
        XCTAssertTrue(doc.needsResync)
        XCTAssertEqual(doc.docVersion, 2)
        XCTAssertEqual(doc.text, "保留")
    }

    func testConflictAfterPatchAcknowledgementIsReportedOnce() {
        var doc = TranscriptBuffer()
        doc.applySnapshot(docVersion: 1, segments: [DocSegment(id: "a", text: "原", state: .draft)])
        doc.enqueueEdit(PendingEdit(edit_id: "e", base_version: 1,
                                    ops: DiffEngine.diff(original: "原", edited: "改")))
        XCTAssertTrue(doc.applyPatch(baseVersion: 1, docVersion: 2, replaceFrom: 0, deleteCount: 1,
                                     segments: [DocSegment(id: "a", text: "改", state: .suspect)],
                                     ackedEditIDs: ["e"]))
        XCTAssertEqual(doc.pendingEditCount, 0)
        doc.applyEditAck(editID: "e", status: "conflict_kept_user")
        doc.applyEditAck(editID: "e", status: "conflict_kept_user")
        XCTAssertTrue(doc.hasEditConflict)
        XCTAssertEqual(doc.editConflictCount, 1)
        XCTAssertEqual(doc.text, "改")
    }

    func testDraftPatchesMatchFullSnapshotsAcrossStyleChangesAndSkippedFrames() {
        var doc = TranscriptBuffer()
        var segments = (0..<1_000).map { DocSegment(id: "s\($0)", text: "课堂😀\($0)", state: .finalized) }
        segments.append(DocSegment(id: "pending", text: "待校", state: .pendingCorrection))
        doc.applySnapshot(docVersion: 0, segments: segments)
        let initial = doc

        func checkPatch(from old: TranscriptBuffer) {
            let patch = doc.textPatch(after: old)
            let reconstructed = Array(old.text.utf16.prefix(patch.keepUTF16))
                + patch.insertedRuns.flatMap { $0.text.utf16 }
            XCTAssertEqual(reconstructed, Array(doc.text.utf16))
        }
        func replace(_ start: Int, _ count: Int, _ replacement: [DocSegment]) {
            let old = doc
            let version = doc.docVersion + 1
            XCTAssertTrue(doc.applyPatch(baseVersion: version - 1, docVersion: version,
                                         replaceFrom: start, deleteCount: count, segments: replacement))
            segments.replaceSubrange(start..<(start + count), with: replacement)
            var reference = TranscriptBuffer()
            reference.applySnapshot(docVersion: version, segments: segments)
            XCTAssertEqual(doc.confirmedSegments, segments)
            XCTAssertEqual(doc.styledRuns, reference.styledRuns)
            XCTAssertEqual(doc.hasDraftText, reference.hasDraftText)
            XCTAssertEqual(doc.text, segments.map(\.text).joined())
            checkPatch(from: old)
            checkPatch(from: initial)
        }
        let tail = segments.count
        replace(tail, 0, [DocSegment(id: "d", text: "😀e\u{301}", state: .draft)])
        replace(tail, 1, [DocSegment(id: "d", text: "😀é", state: .draft)])
        replace(tail, 1, [DocSegment(id: "d", text: "😀é", state: .draft, uncertain: true)])
        replace(tail, 1, [DocSegment(id: "d", text: "", state: .draft)])
        replace(tail, 1, [])
        replace(tail, 0, [DocSegment(id: "d", text: "新草稿", state: .draft)])
        replace(1, 1, [DocSegment(id: "s1", text: "修订", state: .suspect, uncertain: true)])
        replace(tail, 1, [DocSegment(id: "d", text: "已确认", state: .finalized)])
        replace(tail + 1, 0, [DocSegment(id: "d2", text: "后续", state: .draft)])
        doc.finishLive(keepDraft: true)
        XCTAssertFalse(doc.hasDraftText)
        XCTAssertEqual(doc.stableText, segments.map(\.text).joined())
        XCTAssertTrue(initial.text.hasSuffix("待校"))
    }

    func testEditAckTerminalStatusesRemovePendingEdit() {
        for status in ["applied", "duplicate"] {
            var doc = TranscriptBuffer()
            doc.applySnapshot(docVersion: 1, segments: [DocSegment(id: "s1", text: "甲", state: .provisional)])
            let ops = DiffEngine.diff(original: "甲", edited: "乙")
            doc.enqueueEdit(PendingEdit(edit_id: "e_\(status)", base_version: 1, ops: ops))
            XCTAssertEqual(doc.pendingEditCount, 1)
            doc.applyEditAck(editID: "e_\(status)", status: status)
            XCTAssertEqual(doc.pendingEditCount, 0, "status \(status) should remove pending edit")
            XCTAssertFalse(doc.hasEditConflict)
            XCTAssertEqual(doc.editConflictCount, 0)
        }

        for status in ["conflict_kept_user", "conflict"] {
            var doc = TranscriptBuffer()
            doc.applySnapshot(docVersion: 1, segments: [DocSegment(id: "s1", text: "甲", state: .provisional)])
            let ops = DiffEngine.diff(original: "甲", edited: "乙")
            doc.enqueueEdit(PendingEdit(edit_id: "e_\(status)", base_version: 1, ops: ops))
            doc.applyEditAck(editID: "e_\(status)", status: status)
            XCTAssertEqual(doc.pendingEditCount, 0, "status \(status) should be terminal")
            XCTAssertTrue(doc.hasEditConflict)
            XCTAssertEqual(doc.editConflictCount, 1)
            // Replayed duplicate conflict ack must not double-count.
            doc.applyEditAck(editID: "e_\(status)", status: status)
            XCTAssertEqual(doc.editConflictCount, 1)
        }

        for status in ["deferred", "persist_failed"] {
            var doc = TranscriptBuffer()
            doc.applySnapshot(docVersion: 1, segments: [DocSegment(id: "s1", text: "甲", state: .provisional)])
            let ops = DiffEngine.diff(original: "甲", edited: "乙")
            doc.enqueueEdit(PendingEdit(edit_id: "e_\(status)", base_version: 1, ops: ops))
            doc.applyEditAck(editID: "e_\(status)", status: status)
            XCTAssertEqual(doc.pendingEditCount, 1, "status \(status) must keep edit pending")
            XCTAssertFalse(doc.hasEditConflict)
        }
    }

    func testStyledRunsDistinguishDraftLikeUncertainAndBreaks() {
        var doc = TranscriptBuffer()
        doc.applySnapshot(docVersion: 1, segments: [
            DocSegment(id: "s1", text: "已定稿。", state: .finalized),
            DocSegment(id: "b1", text: "\n", state: .finalized, kind: .break),
            DocSegment(id: "s2", text: "疑似词", state: .suspect, uncertain: true),
            DocSegment(id: "s3", text: "待校正", state: .pendingCorrection),
            DocSegment(id: "s4", text: "实时草稿", state: .draft)
        ])
        XCTAssertEqual(doc.text, "已定稿。\n疑似词待校正实时草稿")
        XCTAssertEqual(doc.styledRuns.count, 4)
        XCTAssertFalse(doc.styledRuns[0].isDraftLike)
        XCTAssertTrue(doc.styledRuns[1].isBreak)
        XCTAssertFalse(doc.styledRuns[2].isDraftLike)
        XCTAssertTrue(doc.styledRuns[2].isUncertain)
        XCTAssertTrue(doc.styledRuns[3].isDraftLike)
        XCTAssertEqual(doc.styledRuns[3].text, "待校正实时草稿")
    }

    func testTextPatchMatchesPrefixAndDetectsStyleChange() {
        var a = TranscriptBuffer()
        a.applySnapshot(docVersion: 1, segments: [
            DocSegment(id: "s1", text: "前文😀", state: .finalized),
            DocSegment(id: "s2", text: "草稿", state: .draft)
        ])
        var b = TranscriptBuffer()
        b.applySnapshot(docVersion: 2, segments: [
            DocSegment(id: "s1", text: "前文😀", state: .finalized),
            DocSegment(id: "s2", text: "草稿", state: .provisional)
        ])
        let patch = b.textPatch(after: a)
        XCTAssertEqual(patch.keepUTF16, "前文😀".utf16.count)
        XCTAssertEqual(patch.insertedRuns.count, 1)
        XCTAssertFalse(patch.insertedRuns[0].isDraftLike)
    }

    func testCoalesceManySameStyleRunsInOrder() {
        var doc = TranscriptBuffer()
        let segs = (0..<500).map { DocSegment(id: "s\($0)", text: "段\($0)", state: .provisional) }
        doc.applySnapshot(docVersion: 1, segments: segs)
        XCTAssertEqual(doc.styledRuns.count, 1)
        XCTAssertEqual(doc.text, segs.map(\.text).joined())
    }

    // MARK: - Server Settings

    func testServerSettingsValidation() {
        for address in ["ws://192.168.1.100:14514/ws", "wss://asr.example.com/ws"] {
            XCTAssertNil(ServerSettings(serverURL: address, accessToken: "secret").validationError)
        }
        for address in ["http://192.168.1.100/ws", "ws://192.168.1.100/", "ws://YOUR_SERVER_IP/ws"] {
            XCTAssertNotNil(ServerSettings(serverURL: address, accessToken: "secret").validationError)
        }
        XCTAssertNotNil(ServerSettings(serverURL: "ws://localhost/ws", accessToken: "replace-me").validationError)
    }

    func testTokenIsEncodedOnce() {
        let settings = ServerSettings(serverURL: " ws://localhost/ws?lang=en&token=old ", accessToken: " a+b&c ")
        XCTAssertEqual(settings.url?.absoluteString, "ws://localhost/ws?lang=en&token=a%2Bb%26c")
    }
}
