#if os(iOS)
import SwiftUI
import XCTest
@testable import ClassroomASR

final class TranscriptViewTests: XCTestCase {
    @MainActor private final class Reader {
        var following = true
        lazy var coordinator = DocumentText.Coordinator(following: Binding(
            get: { [unowned self] in self.following },
            set: { [unowned self] in self.following = $0 }
        ))
        let text = makeTranscriptTextView()
        var buffer = TranscriptBuffer()
        let font = UIFont.preferredFont(forTextStyle: .title3)

        init() {
            text.frame = CGRect(x: 0, y: 0, width: 350, height: 550)
            text.isEditable = false
            text.delegate = coordinator
            update(corrected: String(repeating: "文字😀课堂转录。", count: 2500), draft: "旧草稿")
            text.layoutIfNeeded()
        }

        func update(corrected: String? = nil, draft: String = "", jumpID: Int = 0) {
            buffer.receive(ServerMessage(type: "text", stage: corrected == nil ? "draft" : "corrected",
                                         text: corrected, draft_text: draft))
            coordinator.update(text, value: buffer, font: font, follow: following, jumpID: jumpID)
        }
    }

    @MainActor func testNewCorrectionOnlyReplacesDraftAndPreservesSelection() async {
        let reader = Reader()
        let text = reader.text
        XCTAssertTrue(text.layoutManager.allowsNonContiguousLayout)
        let boundary = reader.buffer.stableText.utf16.count
        let selected = NSRange(location: 2, length: 2)
        text.selectedRange = selected
        // A full rebuild would erase this attribute far outside the edited range.
        let marker = NSAttributedString.Key("TestMarker")
        text.textStorage.addAttribute(marker, value: true, range: selected)
        reader.update(corrected: "已校正", draft: "新草稿")
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertEqual(text.selectedRange, selected)
        XCTAssertEqual(text.textStorage.attribute(marker, at: 2, effectiveRange: nil) as? Bool, true)
        XCTAssertEqual(text.textStorage.attribute(.foregroundColor, at: boundary, effectiveRange: nil) as? UIColor, .label)
        XCTAssertEqual(text.textStorage.attribute(.foregroundColor, at: boundary + 3, effectiveRange: nil) as? UIColor, .secondaryLabel)
    }

    @MainActor func testV2SegmentStatesRenderPrimarySecondaryAndUncertainUnderline() async {
        var following = true
        let coordinator = DocumentText.Coordinator(following: Binding(
            get: { following },
            set: { following = $0 }
        ))
        let text = makeTranscriptTextView()
        let font = UIFont.preferredFont(forTextStyle: .title3)
        var doc = TranscriptBuffer()
        doc.applySnapshot(docVersion: 1, segments: [
            DocSegment(id: "s1", text: "已定稿", state: .finalized),
            DocSegment(id: "s2", text: "疑似", state: .suspect, uncertain: true),
            DocSegment(id: "s3", text: "待校", state: .pendingCorrection),
            DocSegment(id: "s4", text: "草稿", state: .draft)
        ])
        coordinator.update(text, value: doc, font: font, follow: true)
        XCTAssertEqual(text.text, "已定稿疑似待校草稿")
        XCTAssertEqual(text.textStorage.attribute(.foregroundColor, at: 0, effectiveRange: nil) as? UIColor, .label)
        XCTAssertEqual(text.textStorage.attribute(.foregroundColor, at: 3, effectiveRange: nil) as? UIColor, .label)
        XCTAssertEqual(text.textStorage.attribute(.underlineStyle, at: 3, effectiveRange: nil) as? Int, NSUnderlineStyle.single.rawValue)
        XCTAssertEqual(text.textStorage.attribute(.foregroundColor, at: 5, effectiveRange: nil) as? UIColor, .secondaryLabel)
        XCTAssertEqual(text.textStorage.attribute(.foregroundColor, at: 7, effectiveRange: nil) as? UIColor, .secondaryLabel)
    }

    @MainActor func testDraggingAndDeceleratingCoalesceUpdatesWithoutPullingReaderToEnd() async {
        let reader = Reader()
        let text = reader.text
        let initial = text.text
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = 100
        reader.update(corrected: "第一段", draft: "中间草稿")
        reader.coordinator.scrollViewDidEndDragging(text, willDecelerate: true)
        reader.update(corrected: "第二段", draft: "最新草稿")
        XCTAssertEqual(text.text, initial)
        reader.coordinator.scrollViewDidEndDecelerating(text)
        await nextMainTurn()
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertTrue(text.text.hasSuffix("第一段第二段最新草稿"))
        XCTAssertEqual(text.contentOffset.y, 100, accuracy: 1)
        XCTAssertFalse(reader.following)
    }

    @MainActor func testReturningToOldBottomFollowsPendingCorrections() async {
        let reader = Reader()
        let text = reader.text
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = text.contentSize.height - text.bounds.height
        reader.update(corrected: String(repeating: "待补充的内容", count: 50))
        reader.coordinator.scrollViewDidEndDragging(text, willDecelerate: false)
        await nextMainTurn()
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertTrue(reader.following)
        XCTAssertEqual(text.contentOffset.y, text.contentSize.height - text.bounds.height, accuracy: 1)
    }

    @MainActor func testInterruptedScrollCannotFreezeSubsequentDrafts() async throws {
        let reader = Reader()
        let text = reader.text
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = 100
        reader.update(corrected: "第一段", draft: "旧内容")
        reader.update(corrected: "第二段", draft: "正在说话")
        // No end-drag callback, but UIKit is already at rest.
        try await Task.sleep(nanoseconds: 350_000_000)
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertFalse(reader.following)
        XCTAssertEqual(text.contentOffset.y, 100, accuracy: 1)
        reader.update(draft: "新的实时内容")
        XCTAssertEqual(text.text, reader.buffer.text)
    }

    @MainActor func testBusyMainThreadReceivesLatestDraftWithoutLosingCorrectionsOrPause() async {
        var displayed: [RecordingSnapshot] = []
        let delivery = SnapshotDelivery { displayed.append($0) }
        var value = RecordingSnapshot(phase: .recording)
        for index in 1...500 {
            let correction = index.isMultiple(of: 50)
            value.transcript.receive(ServerMessage(type: "text", stage: correction ? "corrected" : "draft",
                                                    text: correction ? "正文" : nil, draft_text: "草稿\(index)"))
            delivery.submit(value)
        }
        value.phase = .pausing
        delivery.submit(value)
        value.phase = .paused
        delivery.submit(value)
        value.phase = .recording
        delivery.submit(value)
        await nextMainTurn()
        XCTAssertEqual(displayed.map(\.phase), [.recording, .pausing, .paused, .recording])
        XCTAssertEqual(displayed.first?.transcript.text, String(repeating: "正文", count: 10) + "草稿500")
    }

    @MainActor func testManualRewriteAndFontChangeRefreshThePrefix() async {
        let reader = Reader()
        reader.buffer.replacePrefix(reader.buffer.stableText, with: "编辑后的正文")
        reader.update(draft: "实时内容")
        XCTAssertEqual(reader.text.text, "编辑后的正文实时内容")
        let font = UIFont.systemFont(ofSize: 30)
        reader.coordinator.update(reader.text, value: reader.buffer, font: font, follow: reader.following)
        // TextKit substitutes a system CJK face for Chinese glyphs.
        let displayed = reader.text.textStorage.attribute(.font, at: 0, effectiveRange: nil) as? UIFont
        XCTAssertEqual(displayed?.pointSize, font.pointSize)
        XCTAssertEqual(reader.text.text, reader.buffer.text)
    }

    @MainActor func testStaleFollowTrueAfterDragStartStillDefersWithoutJumping() async {
        let reader = Reader()
        let text = reader.text
        await nextMainTurn()
        let initial = text.text
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = 120
        reader.buffer.receive(ServerMessage(type: "text", stage: "corrected", text: "延迟段落", draft_text: "草稿"))
        // Simulate a stale SwiftUI update carrying follow: true and unchanged jumpID.
        reader.coordinator.update(text, value: reader.buffer, font: reader.font, follow: true, jumpID: 0)
        await nextMainTurn()
        XCTAssertEqual(text.text, initial)
        XCTAssertFalse(reader.following)
        XCTAssertEqual(text.contentOffset.y, 120, accuracy: 1)
        reader.coordinator.scrollViewDidEndDragging(text, willDecelerate: false)
        await nextMainTurn()
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertFalse(reader.following)
        XCTAssertEqual(text.contentOffset.y, 120, accuracy: 1)
    }

    @MainActor func testSelectionStopsFollowingAndJumpClearsSelectionAndScrollsToEnd() async {
        let reader = Reader()
        let text = reader.text
        await nextMainTurn()
        text.contentOffset.y = 80
        text.selectedRange = NSRange(location: 2, length: 4)
        reader.coordinator.textViewDidChangeSelection(text)
        XCTAssertFalse(reader.following)
        reader.update(corrected: "新增一段", draft: "新草稿")
        await nextMainTurn()
        XCTAssertEqual(text.selectedRange, NSRange(location: 2, length: 4))
        XCTAssertEqual(text.contentOffset.y, 80, accuracy: 1)
        // Explicit jump via incremented jumpID clears selection and follows tail.
        reader.following = true
        reader.coordinator.update(text, value: reader.buffer, font: reader.font, follow: true, jumpID: 1)
        await nextMainTurn()
        XCTAssertEqual(text.selectedRange.length, 0)
        XCTAssertTrue(reader.following)
        let expectedY = max(-text.adjustedContentInset.top,
                            text.contentSize.height - text.bounds.height + text.adjustedContentInset.bottom)
        XCTAssertEqual(text.contentOffset.y, expectedY, accuracy: 1)
        // Subsequent drag + return to bottom keeps lastJumpID without bogus jump.
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = 100
        reader.update(corrected: "再加一段", draft: "后续", jumpID: 1)
        reader.coordinator.scrollViewDidEndDragging(text, willDecelerate: false)
        await nextMainTurn()
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertFalse(reader.following)
        XCTAssertEqual(text.contentOffset.y, 100, accuracy: 1)
    }

    @MainActor func testScrollToTopDuringScrollingFlushesPendingUpdates() async {
        let reader = Reader()
        let text = reader.text
        let initial = text.text
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = 200
        reader.update(corrected: "挂起段落", draft: "最新草稿")
        XCTAssertEqual(text.text, initial)
        XCTAssertTrue(reader.coordinator.scrollViewShouldScrollToTop(text))
        XCTAssertEqual(text.text, reader.buffer.text)
        XCTAssertFalse(reader.following)
        // Subsequent updates must not remain stuck deferred.
        reader.update(draft: "继续更新")
        XCTAssertEqual(text.text, reader.buffer.text)
    }

    @MainActor func testFinishScrollingAccountsForBottomAdjustedContentInset() async {
        let reader = Reader()
        let text = reader.text
        text.contentInset.bottom = 60
        text.layoutIfNeeded()
        XCTAssertEqual(text.adjustedContentInset.bottom, 60, accuracy: 0.5)

        // Resting at contentSize.height - bounds.height is 60pt short of the inset-adjusted bottom.
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = text.contentSize.height - text.bounds.height
        reader.update(corrected: String(repeating: "底部测试", count: 20))
        reader.coordinator.scrollViewDidEndDragging(text, willDecelerate: false)
        await nextMainTurn()
        XCTAssertFalse(reader.following)
        XCTAssertEqual(text.text, reader.buffer.text)

        // Resting at the inset-adjusted bottom re-enables following and scrolls to the new tail.
        reader.coordinator.scrollViewWillBeginDragging(text)
        text.contentOffset.y = text.contentSize.height - text.bounds.height + text.adjustedContentInset.bottom
        reader.update(corrected: String(repeating: "新底部内容", count: 30))
        reader.coordinator.scrollViewDidEndDragging(text, willDecelerate: false)
        await nextMainTurn()
        XCTAssertTrue(reader.following)
        let expectedY = text.contentSize.height - text.bounds.height + text.adjustedContentInset.bottom
        XCTAssertEqual(text.contentOffset.y, expectedY, accuracy: 1)
    }

    @MainActor func testEditorCommitsChineseCompositionAtUTF16Cursor() async {
        var value = "前文😀后文"
        let editor = TranscriptEditor.Coordinator(text: Binding(get: { value }, set: { value = $0 }))
        let text = editor.makeEditor()
        XCTAssertTrue(text.layoutManager.allowsNonContiguousLayout)
        text.selectedRange = NSRange(location: 4, length: 0)
        text.setMarkedText("ke", selectedRange: NSRange(location: 2, length: 0))
        XCTAssertNotNil(text.markedTextRange)
        text.insertText("课")
        text.unmarkText()
        XCTAssertEqual(value, "前文😀课后文")
        XCTAssertEqual(text.selectedRange, NSRange(location: 5, length: 0))
    }

    private func nextMainTurn() async {
        await withCheckedContinuation { continuation in
            DispatchQueue.main.async { continuation.resume() }
        }
    }
}
#endif
