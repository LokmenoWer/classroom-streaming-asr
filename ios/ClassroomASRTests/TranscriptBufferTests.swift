import XCTest
@testable import ClassroomASR

final class TranscriptBufferTests: XCTestCase {
    private var buffer = TranscriptBuffer()

    private func update(_ correction: String? = nil, pending: String = "", draft: String = "") {
        buffer.receive(ServerMessage(type: "text", stage: correction == nil ? "draft" : "corrected",
                                     text: correction, pending_text: pending, draft_text: draft))
    }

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

    func testLiveTailCannotBeEdited() {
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
