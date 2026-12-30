import XCTest

/// Always use a throwaway simulator and the loopback server in server/tests/history_fixture.py.
final class HistoryUITests: XCTestCase {
    private let app = XCUIApplication()

    override func setUpWithError() throws {
        #if !targetEnvironment(simulator)
        throw XCTSkip("UI tests run on the simulator only")
        #else
        continueAfterFailure = false
        guard let raw = ProcessInfo.processInfo.environment["ASR_FIXTURE_PORT"],
              let port = UInt16(raw), port > 0 else {
            throw XCTSkip("Set TEST_RUNNER_ASR_FIXTURE_PORT to a history_fixture.py port")
        }
        app.launchArguments = [
            "-server_url", "ws://127.0.0.1:\(port)/ws", "-access_token", "library-test-only",
            "-paired_server_enabled", "NO", "-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"
        ]
        app.launch()
        tap("历史会话")
        XCTAssertTrue(button("history.row.lec_gear").waitForExistence(timeout: 10))
        #endif
    }

    private func button(_ id: String) -> XCUIElement { app.buttons[id].firstMatch }

    private func tap(_ id: String, file: StaticString = #filePath, line: UInt = #line) {
        let element = button(id)
        XCTAssertTrue(element.waitForExistence(timeout: 6), "Missing \(id)", file: file, line: line)
        element.tap()
    }

    private func snap(_ name: String) {
        let photo = XCTAttachment(screenshot: app.screenshot())
        photo.name = name
        photo.lifetime = .keepAlways
        add(photo)
    }

    func testSearchListenAndEdit() {
        snap("catalog")
        let query = app.searchFields.firstMatch
        query.tap()
        query.typeText("齿距")
        XCTAssertTrue(button("history.row.lec_design").waitForNonExistence(timeout: 5))
        tap("history.row.lec_gear")
        XCTAssertTrue(button("播放原声").waitForExistence(timeout: 6))
        snap("lecture")
        tap("回听 00:12")
        tap("前进十秒")
        tap("暂停回听")
        tap("校订 00:00")
        let text = app.textViews.firstMatch
        XCTAssertTrue(text.waitForExistence(timeout: 4))
        text.tap()
        text.typeText("QA")
        snap("revision")
        tap("保存")
        XCTAssertTrue(button("播放原声").waitForExistence(timeout: 6))
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'QA'")).firstMatch
            .waitForExistence(timeout: 4))
    }

    func testPlaybackContinuesAcrossRangesAndStopsAtEnd() {
        tap("history.row.lec_gear")
        tap("播放倍速")
        tap("2×")
        tap("回听 00:12")
        // Playback begins with a five-second range. The next paragraph
        // cannot become active if the scheduled handoff fails.
        XCTAssertTrue(button("暂停 00:24").waitForExistence(timeout: 13))
        XCTAssertTrue(button("播放原声").waitForExistence(timeout: 12))
    }

    func testFilterAndKeepOffline() {
        tap("history.filter.incomplete")
        tap("history.row.lec_history")
        tap("只看待核对")
        XCTAssertTrue(button("回听 00:12").waitForExistence(timeout: 4))
        XCTAssertFalse(button("回听 00:00").exists)
        snap("needs-review")
        tap("更多操作")
        if button("保存本机文稿").exists { tap("保存本机文稿") }
        else { app.coordinate(withNormalizedOffset: CGVector(dx: 0.4, dy: 0.9)).tap() }
        app.navigationBars.firstMatch.buttons.firstMatch.tap()
        tap("history.filter.local")
        tap("history.row.lec_history")
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS '本机文稿副本'")).firstMatch
            .waitForExistence(timeout: 4))
        XCTAssertFalse(button("播放原声").exists)
        snap("offline")
        tap("更多操作")
        tap("移除本机文稿")
        app.alerts.firstMatch.buttons["移除"].tap()
        XCTAssertTrue(app.staticTexts["还没有本机文稿"].waitForExistence(timeout: 6))
    }

    func testOrganizeAndRecover() {
        tap("history.row.lec_design")
        tap("更多操作")
        tap("修改标题和备注")
        let name = app.textFields["课程名称"]
        XCTAssertTrue(name.waitForExistence(timeout: 4))
        name.tap()
        name.typeText("2026")
        let note = app.textViews.firstMatch
        note.tap()
        note.typeText("Review")
        tap("保存")
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Review'")).firstMatch
            .waitForExistence(timeout: 6))
        tap("更多操作")
        tap("移到回收站")
        app.alerts.firstMatch.buttons["移到回收站"].tap()
        XCTAssertTrue(button("history.row.lec_gear").waitForExistence(timeout: 6))
        XCTAssertFalse(button("history.row.lec_design").exists)
        button("history.filter.incomplete").swipeLeft()
        tap("history.filter.trash")
        tap("history.row.lec_design")
        XCTAssertFalse(button("校订 00:00").exists)
        tap("更多操作")
        tap("恢复会话")
        XCTAssertTrue(app.staticTexts["回收站是空的"].waitForExistence(timeout: 6))
    }

    func testConnectionCheckWithoutRecording() {
        tap("完成")
        tap("服务器设置")
        tap("测试历史会话连接")
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS '连接成功'")).firstMatch
            .waitForExistence(timeout: 6))
        snap("connection")
        tap("取消")
        XCTAssertTrue(button("开始转录").waitForExistence(timeout: 4))
    }
}
