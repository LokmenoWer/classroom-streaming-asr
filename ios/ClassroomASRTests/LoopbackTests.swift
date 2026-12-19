#if os(macOS)
import AVFoundation
import XCTest
@testable import ClassroomASR

final class LoopbackTests: XCTestCase {
    func testSwiftToPythonPauseResumeAndSave() throws {
        let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let python = ios.deletingLastPathComponent().appendingPathComponent(".venv/bin/python")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: python.path), "需要项目的 Python 虚拟环境")
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let server = Process()
        server.executableURL = python
        server.arguments = [ios.appendingPathComponent("TestSupport/loopback.py").path, folder.path]
        try server.run()
        defer { if server.isRunning { server.terminate() }; server.waitUntilExit() }
        let portFile = folder.appendingPathComponent("port")
        for _ in 0..<200 where server.isRunning {
            if let number = try? String(contentsOf: portFile, encoding: .utf8), Int(number) != nil { break }
            Thread.sleep(forTimeInterval: 0.05)
        }
        let port = try String(contentsOf: portFile, encoding: .utf8)
        let settings = ServerSettings(serverURL: "ws://127.0.0.1:\(port)/ws", accessToken: "local+token&1")
        let url = try XCTUnwrap(settings.url)
        let first = Data(repeating: 3, count: 16_000)
        let second = Data(repeating: 7, count: 12_800)
        let queue = DispatchQueue(label: "test.loopback")
        let complete = expectation(description: "服务器确认保存")
        var pauses = 0
        var corrections: [String] = []
        var drafts: [String] = []
        var stream: StreamSession!
        stream = StreamSession(factory: { WebSocketClient(url: url, queue: queue, emit: $0) }) { event in
            switch event {
            case .ready:
                stream.append(pauses == 0 ? first : second)
                stream.pause()
            case .text(let packet):
                if packet.stage == "corrected" { corrections.append(packet.text ?? "") }
                else { drafts.append(packet.draft_text ?? "") }
            case .paused(let reason, let confirmed):
                guard confirmed else { XCTFail(reason); complete.fulfill(); return }
                pauses += 1
                if pauses == 1 { stream.resume(text: "手动改写") }
                else { stream.save(text: "已编辑的终稿") }
            case .done: complete.fulfill()
            case .disconnected(let error): XCTFail(error); complete.fulfill()
            }
        }
        queue.sync { stream.start() }
        wait(for: [complete], timeout: 10)
        queue.sync { stream.close(); stream = nil }
        XCTAssertEqual(pauses, 2)
        XCTAssertEqual(drafts, ["草稿", "草稿"])
        XCTAssertEqual(corrections, ["上半节", "下半节"])
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        let wav = try XCTUnwrap(files.first { $0.pathExtension == "wav" })
        let audio = try AVAudioFile(forReading: wav)
        XCTAssertEqual(audio.fileFormat.sampleRate, 16_000)
        XCTAssertEqual(audio.fileFormat.channelCount, 1)
        XCTAssertEqual(audio.length, 14_400)
        XCTAssertEqual(try Data(contentsOf: wav).suffix(first.count + second.count), first + second)
        let text = wav.deletingPathExtension().appendingPathExtension("txt")
        XCTAssertEqual(try String(contentsOf: text, encoding: .utf8), "已编辑的终稿")
    }
}
#endif
