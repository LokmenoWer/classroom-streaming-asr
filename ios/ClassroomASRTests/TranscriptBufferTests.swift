import XCTest
@testable import ClassroomASR

final class TranscriptBufferTests: XCTestCase {
    func testCorrectionReplacesLiveTextWithoutChangingUserPrefix() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("老师")
        buffer.updateLive(pending: "今天", draft: "讲")
        XCTAssertEqual(buffer.text, "老师今天讲")
        buffer.appendCorrection("今天讲")
        buffer.updateLive(pending: "", draft: "内容")
        XCTAssertEqual(buffer.text, "老师今天讲内容")
        XCTAssertEqual(buffer.stableLength, "老师今天讲".utf16.count)
    }

    func testStableTextEditUpdatesLengthAndKeepsLiveTail() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("课堂")
        buffer.updateLive(pending: "", draft: "草稿")
        let range = ("课堂草稿" as NSString).range(of: "课")
        XCTAssertTrue(buffer.applyEdit(newText: "学堂草稿", range: range, replacement: "学"))
        XCTAssertEqual(buffer.text, "学堂草稿")
        XCTAssertEqual(buffer.stableLength, 2)
    }

    func testLiveTailEditIsRejected() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("稳定")
        buffer.updateLive(pending: "", draft: "实时")
        let range = ("稳定实时" as NSString).range(of: "时")
        XCTAssertFalse(buffer.canEdit(range: range))
        XCTAssertFalse(buffer.applyEdit(newText: "稳定实", range: range, replacement: ""))
        XCTAssertEqual(buffer.text, "稳定实时")
    }

    func testEmojiUsesUTF16Offsets() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("A😀B")
        buffer.updateLive(pending: "", draft: "尾")
        let original = "A😀B尾"
        let range = (original as NSString).range(of: "😀")
        XCTAssertTrue(buffer.applyEdit(newText: "AB尾", range: range, replacement: ""))
        XCTAssertEqual(buffer.stableText, "AB")
        XCTAssertEqual(buffer.stableLength, 2)
        XCTAssertEqual(buffer.text, "AB尾")
    }

    func testPauseMakesWholeTranscriptEditable() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("完整")
        buffer.updateLive(pending: "", draft: "尾部")
        buffer.finishLive()
        buffer.replaceWithEditedText("人工修改")
        XCTAssertEqual(buffer.stableText, "人工修改")
        XCTAssertEqual(buffer.text, "人工修改")
        XCTAssertEqual(buffer.stableLength, 4)
    }

    func testInsertionAtStableBoundaryKeepsLiveTail() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("稳定")
        buffer.updateLive(pending: "", draft: "实时")
        let range = NSRange(location: buffer.stableLength, length: 0)
        XCTAssertTrue(buffer.applyEdit(newText: "稳定！实时", range: range, replacement: "！"))
        XCTAssertEqual(buffer.stableText, "稳定！")
        XCTAssertEqual(buffer.text, "稳定！实时")
    }

    func testServerSettingsValidation() {
        XCTAssertNil(ServerSettings.validationError(serverURL: "ws://192.168.1.100:14514/ws", accessToken: "secret"))
        XCTAssertNil(ServerSettings.validationError(serverURL: "wss://asr.example.com/ws", accessToken: "secret"))
        XCTAssertNotNil(ServerSettings.validationError(serverURL: "http://192.168.1.100:14514/ws", accessToken: "secret"))
        XCTAssertNotNil(ServerSettings.validationError(serverURL: "ws://192.168.1.100:14514/", accessToken: "secret"))
        XCTAssertNotNil(ServerSettings.validationError(serverURL: "ws://192.168.1.100:14514/ws", accessToken: "replace-with-a-long-random-token"))
    }
}

extension TranscriptBufferTests {
    func testEditWhileCorrectionsArrive() {
        var buffer = TranscriptBuffer()
        buffer.appendCorrection("第一段😀")
        let snapshot = buffer.stableText
        buffer.appendCorrection("第二段")
        buffer.updateLive(pending: "待", draft: "校正")
        XCTAssertTrue(buffer.replacePrefix(snapshot, with: "修改"))
        XCTAssertEqual(buffer.text, "修改第二段待校正")
        XCTAssertEqual(buffer.stableLength, 5)
        XCTAssertFalse(buffer.replacePrefix(snapshot, with: "过期"))
    }
}
