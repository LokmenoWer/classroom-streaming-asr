import XCTest
@testable import ClassroomASR

final class HistoryTests: XCTestCase {
    private func snapshot() -> RecordingSnapshot {
        var state = RecordingSnapshot()
        state.lastSavedID = "lec_12"
        state.startedAt = Date(timeIntervalSince1970: 120)
        state.savedFailedIDs = ["b"]
        state.incompleteIssues = ["有 1 段文稿校正失败"]
        state.transcript.applySnapshot(docVersion: 88, segments: [
            DocSegment(id: "a", text: "第一次讨论🎙️", state: .finalized, sample_end: 8_000),
            DocSegment(id: "b", text: "", state: .suspect, sample_start: 8_000, sample_end: 48_000),
            DocSegment(id: "c", text: "重点。\n复习", state: .finalized, sample_start: 48_000, sample_end: 72_000)
        ])
        return state
    }

    func testOnlyAcknowledgedSavedDocumentsCanBecomeLocalCopies() throws {
        var live = snapshot()
        live.phase = .paused
        XCTAssertNil(HistoryDetail.completed(live))
        live.phase = .idle
        live.lastSavedID = nil
        XCTAssertNil(HistoryDetail.completed(live))
        let detail = try XCTUnwrap(HistoryDetail.completed(snapshot()))
        XCTAssertTrue(detail.valid)
        XCTAssertEqual(detail.transcript, "第一次讨论🎙️重点。\n复习")
        XCTAssertTrue(detail.segments[1].isVisible)
        XCTAssertTrue(detail.segments[1].failed)
        XCTAssertEqual(detail.item.status, "待核对")
        XCTAssertEqual(detail.item.doc_version, 88)
        XCTAssertFalse(detail.item.can_edit)
        XCTAssertEqual(detail.warnings, ["有 1 段文稿校正失败"])
    }

    func testOfflineFoldersAndSearchDoNotCrossServersOrTokens() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = HistoryArchive(root: root)
        var settings = ServerSettings(serverURL: "ws://127.0.0.1:9123/ws", accessToken: "secret-one")
        let one = try XCTUnwrap(HistoryArchive.scope(for: settings))
        settings.accessToken = "secret-two"
        let two = try XCTUnwrap(HistoryArchive.scope(for: settings))
        XCTAssertNotEqual(one, two)
        settings.serverURL = "ws://another.test/ws"
        XCTAssertNotEqual(HistoryArchive.scope(for: settings), two)
        XCTAssertFalse(one.contains("secret"))
        let detail = try XCTUnwrap(HistoryDetail.completed(snapshot()))
        try await archive.store(detail, scope: one)
        let entries = try await archive.list(scope: one, query: "重点")
        let other = try await archive.list(scope: two, query: "")
        XCTAssertEqual(entries.items.map(\.id), ["lec_12"])
        XCTAssertTrue(other.items.isEmpty)
        let cached = try await HistoryArchive(root: root).read("lec_12", scope: one)
        XCTAssertEqual(cached, detail)
        try await archive.store(detail, scope: two)
        try await archive.clear(scope: one)
        let left = await archive.contains("lec_12", scope: two)
        XCTAssertTrue(left)
        try await archive.remove("lec_12", scope: two)
        let empty = try await archive.list(scope: two, query: "")
        XCTAssertTrue(empty.items.isEmpty)
    }

    func testTextAndSubtitlesPreserveTextAndFrameTimes() throws {
        let doc = try XCTUnwrap(HistoryDetail.completed(snapshot()))
        XCTAssertEqual(doc.subtitles(), "1\n00:00:00,000 --> 00:00:00,500\n第一次讨论🎙️\n\n2\n00:00:03,000 --> 00:00:04,500\n重点。 复习\n")
        XCTAssertEqual(HistoryTime.clock(16_000 * 3752), "1:02:32")
        XCTAssertEqual(HistoryTime.clock(15999), "00:00")
        XCTAssertEqual(HistoryTime.srt(16_000 * 3752 + 800), "01:02:32,050")
        XCTAssertFalse(HistoryExport.filename("../../新/课", format: .txt).contains("/"))
        XCTAssertEqual(HistoryExport.filename("...", format: .srt), "课堂转录.srt")
        XCTAssertThrowsError(try HistoryWAV.header(samples: -1))
        XCTAssertThrowsError(try HistoryWAV.header(samples: Int.max))
    }

    #if os(macOS)
    func testSwiftLibraryUsesPythonProtocolIncludingPagedSearchEditingAndAudio() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let python = root.appendingPathComponent(".venv/bin/python")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: python.path), "需要项目的 Python 虚拟环境")
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let server = Process()
        server.executableURL = python
        server.arguments = [root.appendingPathComponent("server/tests/history_fixture.py").path, folder.path]
        try server.run()
        defer { if server.isRunning { server.terminate() }; server.waitUntilExit() }
        let portPath = folder.appendingPathComponent("port")
        for _ in 0..<300 {
            if FileManager.default.fileExists(atPath: portPath.path) || !server.isRunning { break }
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        let port = try String(contentsOf: portPath, encoding: .utf8)
        let settings = ServerSettings(serverURL: "ws://127.0.0.1:\(port)/ws", accessToken: "library-test-only")
        let client = HistoryClient(settings: settings)
        let page = try await client.list(limit: 2)
        XCTAssertEqual(page.total, 4)
        XCTAssertFalse(page.next_cursor.isEmpty)
        let next = try await client.list(cursor: page.next_cursor, limit: 2)
        XCTAssertEqual(Set((page.items + next.items).map(\.id)).count, 4)
        let match = try await client.list(query: "分度圆")
        XCTAssertEqual(match.items.map(\.id), ["lec_gear"])
        let first = try await client.read("lec_gear")
        let other = try await client.read("lec_history")
        XCTAssertEqual(other.item.status, "待核对")
        XCTAssertTrue(other.segments[1].failed)
        let renamed = try await client.update(first.item, changes: .init(title: "第 1 课", note: "重点笔记"))
        XCTAssertEqual(renamed.item.title, "第 1 课")
        do {
            _ = try await client.edit(first.item, segment: "seg_0001", text: "过期修改")
            XCTFail("must reject a stale revision")
        } catch HistoryFailure.server(let code, _) { XCTAssertEqual(code, "stale") }
        let edited = try await client.edit(renamed.item, segment: "seg_0001", text: "修订✅")
        XCTAssertTrue(edited.transcript.hasPrefix("修订✅"))
        XCTAssertTrue(edited.segments[0].edited)
        let short = try await client.audio(edited.item, from: edited.item.audio_samples - 1, count: 200)
        XCTAssertEqual(short.count, 46)
        let wav = try await HistoryExport.prepare(edited, format: .wav, client: client) { _ in }
        let source = try Data(contentsOf: folder.appendingPathComponent("lec_gear.wav"))
        XCTAssertEqual(try Data(contentsOf: wav.url), source)
        wav.discard()
        XCTAssertFalse(FileManager.default.fileExists(atPath: wav.url.path))
        let trashed = try await client.update(edited.item, changes: .init(trashed: true))
        let list = try await client.list(filter: .trash)
        XCTAssertEqual(list.items.map(\.id), [edited.id])
        _ = try await client.update(trashed.item, changes: .init(trashed: false))
        await client.close()
    }
    #endif
}
