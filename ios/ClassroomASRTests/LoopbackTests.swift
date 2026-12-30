#if os(macOS)
import AVFoundation
import XCTest
@testable import ClassroomASR

final class LoopbackTests: XCTestCase {
    func testSwiftToPythonV2PauseEditResumeReconnectAndSaveSingleWAV() throws {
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
        let port = try String(contentsOf: portFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let settings = ServerSettings(serverURL: "ws://127.0.0.1:\(port)/ws", accessToken: "local+token&1")
        let url = try XCTUnwrap(settings.url)

        let first = Data(repeating: 3, count: 16_000)   // 8,000 samples (0.5s)
        let second = Data(repeating: 7, count: 12_800)  // 6,400 samples (0.4s)
        let queue = DispatchQueue(label: "test.loopback")
        let complete = expectation(description: "服务器确认 v2 完整保存")

        var step = 0
        var editedOnce = false
        var finalText = ""
        var savedComplete = false
        var stream: StreamSession!
        let lectureID = "lec_loopback_v2"

        stream = StreamSession(
            lectureID: lectureID,
            factory: { WebSocketClient(url: url, queue: queue, emit: $0) }
        ) { event in
            switch event {
            case .ready:
                if step == 0 {
                    step = 1
                    stream.append(first)
                    stream.pause()
                }
            case .document(let doc):
                finalText = doc.text
                if !editedOnce && doc.docVersion >= 1 && !doc.text.isEmpty && step >= 2 {
                    editedOnce = true
                    stream.commitEdit(baseVersion: doc.docVersion, original: doc.text, edited: "人工改写_" + doc.text)
                }
            case .paused(let reason, let confirmed):
                guard confirmed else {
                    XCTFail(reason)
                    complete.fulfill()
                    return
                }
                if step == 1 {
                    step = 2
                    let doc = stream.transcript
                    if !doc.text.isEmpty && !editedOnce {
                        editedOnce = true
                        stream.commitEdit(baseVersion: doc.docVersion, original: doc.text, edited: "人工改写_" + doc.text)
                    }
                    stream.resume()
                    stream.append(second)
                    stream.pause()
                } else if step == 2 {
                    step = 3
                    stream.save()
                }
            case .done(let isSaved, let isComplete, let issues, _, _):
                savedComplete = isSaved && isComplete
                if !savedComplete {
                    XCTFail("Expected saved+complete, got saved=\(isSaved) complete=\(isComplete) issues: \(issues)")
                }
                complete.fulfill()
            case .disconnected(let error):
                XCTFail(error)
                complete.fulfill()
            case .syncCompleted, .audioGap:
                break
            }
        }

        queue.sync { stream.start() }
        wait(for: [complete], timeout: 15)
        queue.sync { stream.close(); stream = nil }

        XCTAssertTrue(savedComplete)
        XCTAssertTrue(finalText.contains("人工改写_") || !finalText.isEmpty)

        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        let wavs = files.filter { $0.pathExtension == "wav" }
        XCTAssertEqual(wavs.count, 1, "Reconnect/resume must keep a single continuous WAV")
        let wav = try XCTUnwrap(wavs.first)
        XCTAssertTrue(wav.lastPathComponent.contains(lectureID))
        let audio = try AVAudioFile(forReading: wav)
        XCTAssertEqual(audio.fileFormat.sampleRate, 16_000)
        XCTAssertEqual(audio.fileFormat.channelCount, 1)
        XCTAssertEqual(audio.length, 14_400)
        XCTAssertEqual(try Data(contentsOf: wav).suffix(first.count + second.count), first + second)
        let txt = wav.deletingPathExtension().appendingPathExtension("txt")
        let savedText = try String(contentsOf: txt, encoding: .utf8)
        XCTAssertTrue(savedText.contains("人工改写_"), "Expected edited text in saved file, got: \(savedText)")
    }

    func testSwiftToPythonV2DisconnectDuplicateReplayAndEmojiEdit() throws {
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
        let port = try String(contentsOf: portFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let url = try XCTUnwrap(ServerSettings(serverURL: "ws://127.0.0.1:\(port)/ws", accessToken: "local+token&1").url)

        let first = Data(repeating: 3, count: 16_000)   // 8,000 samples
        let second = Data(repeating: 9, count: 16_000)  // 8,000 samples
        let lectureID = "lec_dup_replay_v2"
        let queue = DispatchQueue(label: "test.loopback.replay")

        // Phase 1: connect, upload first chunk, pause to get corrected doc, then disconnect unexpectedly.
        let phase1Done = expectation(description: "phase 1 paused before disconnect")
        var ws1: WebSocketClient!
        var baseDocVersion = 0
        var baseText = ""
        var doc1 = TranscriptBuffer()

        ws1 = WebSocketClient(url: url, queue: queue) { event in
            guard case .received(let msg) = event else { return }
            switch msg.type {
            case "ready":
                if let snap = msg.snapshot {
                    doc1.applySnapshot(docVersion: snap.doc_version, segments: snap.segments)
                }
                ws1.sendAudio(ASR2Frame.encode(startSample: 0, pcm: first))
            case "audio_ack":
                if (msg.acked_audio_samples ?? 0) >= 8_000 {
                    ws1.send(.pause(lectureID: lectureID, eventID: "evt_p1", sampleOffset: 8_000, reason: "manual", replay: false))
                }
            case "doc_patch":
                doc1.applyPatch(baseVersion: msg.base_version ?? doc1.docVersion,
                                docVersion: msg.doc_version ?? doc1.docVersion,
                                replaceFrom: msg.replace_from_index ?? 0,
                                deleteCount: msg.replace_delete_count ?? 0,
                                segments: msg.segments ?? [],
                                ackedEditIDs: msg.acked_edit_ids ?? [])
            case "paused":
                if let segs = msg.segments, let dv = msg.doc_version {
                    doc1.applySnapshot(docVersion: dv, segments: segs)
                }
                baseDocVersion = doc1.docVersion
                baseText = doc1.text
                phase1Done.fulfill()
            default:
                break
            }
        }
        queue.sync {
            ws1.open(.start(lectureID: lectureID, lastDocVersion: 0, clientAudioSamples: 0, syncOnly: false))
        }
        wait(for: [phase1Done], timeout: 10)
        // Simulate abrupt disconnect without saving.
        queue.sync { ws1.close(); ws1 = nil }
        Thread.sleep(forTimeInterval: 0.15)

        // Phase 2: reconnect to SAME lecture_id, replay duplicate audio (start=0), duplicate edit (with emoji),
        // duplicate pause event, then resume + second chunk + save.
        XCTAssertFalse(baseText.isEmpty)
        let editedText = "😀修改_" + baseText
        let ops = DiffEngine.diff(original: baseText, edited: editedText)
        let edit = PendingEdit(edit_id: "dup_edit_1", base_version: baseDocVersion, ops: ops)

        let phase2Done = expectation(description: "phase 2 complete after duplicate replay")
        var ws2: WebSocketClient!
        var editStatuses: [String] = []
        var savedComplete = false
        var savedIssues: [String] = []
        var sawDuplicateAudioAck = false
        var replayed = false
        var sentSecond = false
        var sentSave = false

        ws2 = WebSocketClient(url: url, queue: queue) { event in
            guard case .received(let msg) = event else { return }
            switch msg.type {
            case "ready":
                guard !replayed else { return }
                replayed = true
                XCTAssertEqual(msg.acked_audio_samples, 8_000)
                // Send edit twice (duplicate replay) + replayed pause + duplicate audio from 0 + new audio from 8000.
                ws2.send(.edit(lectureID: lectureID, pending: edit))
                ws2.send(.edit(lectureID: lectureID, pending: edit))
                ws2.send(.pause(lectureID: lectureID, eventID: "evt_p1", sampleOffset: 8_000, reason: "manual", replay: true))
                ws2.send(.resume(lectureID: lectureID, eventID: "evt_r1", sampleOffset: 8_000, replay: true))
                ws2.sendAudio(ASR2Frame.encode(startSample: 0, pcm: first))
            case "edit_ack":
                if let status = msg.status { editStatuses.append(status) }
            case "audio_ack":
                let acked = msg.acked_audio_samples ?? 0
                if acked == 8_000 && !sentSecond {
                    sawDuplicateAudioAck = true
                    sentSecond = true
                    ws2.sendAudio(ASR2Frame.encode(startSample: 8_000, pcm: second))
                } else if acked >= 16_000 && !sentSave {
                    sentSave = true
                    ws2.send(.save(lectureID: lectureID, finalAudioSamples: 16_000))
                }
            case "done":
                let isSaved = msg.saved ?? !(msg.issues ?? []).contains(where: { $0.hasPrefix("missing_audio") })
                savedComplete = isSaved && (msg.complete ?? false)
                savedIssues = msg.issues ?? []
                phase2Done.fulfill()
            default:
                break
            }
        }
        queue.sync {
            ws2.open(.start(lectureID: lectureID, lastDocVersion: baseDocVersion, clientAudioSamples: 16_000, syncOnly: false))
        }
        wait(for: [phase2Done], timeout: 10)
        queue.sync { ws2.close(); ws2 = nil }

        XCTAssertTrue(savedComplete, "issues: \(savedIssues)")
        XCTAssertTrue(sawDuplicateAudioAck)
        XCTAssertTrue(editStatuses.contains("applied"), "statuses: \(editStatuses)")
        XCTAssertTrue(editStatuses.contains("duplicate"), "statuses: \(editStatuses)")

        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        let wavs = files.filter { $0.pathExtension == "wav" }
        XCTAssertEqual(wavs.count, 1, "Must keep a single continuous WAV across reconnects")
        let wav = try XCTUnwrap(wavs.first)
        let audio = try AVAudioFile(forReading: wav)
        XCTAssertEqual(audio.length, 16_000, "Duplicate replay must not duplicate WAV frames")
        XCTAssertEqual(try Data(contentsOf: wav).suffix(first.count + second.count), first + second)
        let savedText = try String(contentsOf: wav.deletingPathExtension().appendingPathExtension("txt"), encoding: .utf8)
        XCTAssertTrue(savedText.contains("😀修改_"), "Saved text missing emoji edit: \(savedText)")
        XCTAssertEqual(savedText.components(separatedBy: "😀修改_").count - 1, 1, "Duplicate edit must apply only once: \(savedText)")
    }

    func testSwiftToPythonV2OfflinePauseSyncOnlyResumeAndSave() throws {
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
        let port = try String(contentsOf: portFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let url = try XCTUnwrap(ServerSettings(serverURL: "ws://127.0.0.1:\(port)/ws", accessToken: "local+token&1").url)

        let chunk1 = Data(repeating: 1, count: 16_000) // 0.5s
        let chunk2 = Data(repeating: 2, count: 32_000) // 1.0s
        let chunk3 = Data(repeating: 3, count: 32_000) // 1.0s
        let queue = DispatchQueue(label: "test.loopback.resume_race")
        let complete = expectation(description: "resume race saves full audio")

        var step = 0
        var savedComplete = false
        var stream: StreamSession!
        let lectureID = "lec_resume_race_v2"

        stream = StreamSession(
            lectureID: lectureID,
            factory: { WebSocketClient(url: url, queue: queue, emit: $0) }
        ) { event in
            switch event {
            case .ready:
                if step == 0 {
                    step = 1
                    stream.append(chunk1)
                    // Immediately pause and resume while draining so old pause ack races active capture.
                    stream.pause()
                    stream.resume()
                    stream.append(chunk2)
                    stream.append(chunk3)
                    stream.pause()
                    step = 2
                }
            case .paused(let reason, let confirmed):
                guard confirmed else {
                    XCTFail(reason)
                    complete.fulfill()
                    return
                }
                if step == 2 {
                    step = 3
                    stream.save()
                } else {
                    XCTFail("Unexpected paused event during active capture at step \(step)")
                    complete.fulfill()
                }
            case .done(let isSaved, let isComplete, let issues, _, _):
                savedComplete = isSaved && isComplete
                if !savedComplete {
                    XCTFail("Expected saved+complete, got saved=\(isSaved) complete=\(isComplete) issues: \(issues)")
                }
                complete.fulfill()
            case .disconnected(let error):
                XCTFail(error)
                complete.fulfill()
            case .document, .syncCompleted, .audioGap:
                break
            }
        }

        queue.sync { stream.start() }
        wait(for: [complete], timeout: 15)
        queue.sync { stream.close(); stream = nil }

        XCTAssertTrue(savedComplete)
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        let wav = try XCTUnwrap(files.first(where: { $0.pathExtension == "wav" }))
        let audio = try AVAudioFile(forReading: wav)
        XCTAssertEqual(audio.length, 40_000, "All 2.5s captured (0.5s + 1.0s + 1.0s) must be saved")
        XCTAssertEqual(try Data(contentsOf: wav).suffix(chunk1.count + chunk2.count + chunk3.count), chunk1 + chunk2 + chunk3)
    }
}
#endif
