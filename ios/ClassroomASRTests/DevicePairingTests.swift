import XCTest
@testable import ClassroomASR

final class DevicePairingTests: XCTestCase {
    private var file: URL!
    private var defaults: UserDefaults!
    private let key = "test-0123456789abcdef-abcdef"

    override func setUpWithError() throws {
        let id = UUID().uuidString
        file = FileManager.default.temporaryDirectory.appendingPathComponent(id)
        defaults = UserDefaults(suiteName: id)!
        addTeardownBlock { [file, defaults] in
            try? FileManager.default.removeItem(at: file!)
            defaults?.removePersistentDomain(forName: id)
        }
    }

    func testImportsOnceAndLeavesManualSettingsAlone() throws {
        let previous = ServerSettings(serverURL: "ws://192.168.2.6:14514/ws", accessToken: "manual")
        previous.save(to: defaults)
        let incoming = DevicePairing(serverURL: "wss://example.org/ws", accessToken: key)
        try JSONEncoder().encode(incoming).write(to: file)
        var stored: Data?
        XCTAssertTrue(DevicePairing.importOnce(from: file, defaults: defaults) {
            stored = $0
            return true
        })
        XCTAssertEqual(try JSONDecoder().decode(DevicePairing.self, from: XCTUnwrap(stored)), incoming)
        XCTAssertTrue(defaults.bool(forKey: DevicePairing.enabledKey))
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
        XCTAssertFalse(DevicePairing.importOnce(from: file, defaults: defaults) { _ in XCTFail(); return true })
        XCTAssertEqual(ServerSettings(defaults: defaults, manual: true).url, previous.url)
        previous.save(to: defaults)
        XCTAssertFalse(defaults.bool(forKey: DevicePairing.enabledKey))
        XCTAssertEqual(ServerSettings(defaults: defaults).url, previous.url)
    }

    func testNoLossIfKeychainUnavailable() throws {
        let pairing = DevicePairing(serverURL: "wss://example.org/ws", accessToken: key)
        try JSONEncoder().encode(pairing).write(to: file)
        XCTAssertFalse(DevicePairing.importOnce(from: file, defaults: defaults) { _ in false })
        XCTAssertFalse(defaults.bool(forKey: DevicePairing.enabledKey))
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
    }

    func testRejectsUnusableOrUnprotectedProfiles() throws {
        for (address, token) in [
            ("ws://example.org/ws", key), ("wss://example.org/ws?token=old", key),
            ("wss://example.org/other", key), ("wss://user:pass@example.org/ws", key),
            ("wss://example.org/ws", "weak"), ("wss://example.org/ws", key + "\n"),
            ("wss://example.org/ws", String(repeating: "a", count: 6000))
        ] {
            try JSONEncoder().encode(DevicePairing(serverURL: address, accessToken: token)).write(to: file)
            XCTAssertFalse(DevicePairing.importOnce(from: file, defaults: defaults) { _ in XCTFail(); return true })
        }
        XCTAssertFalse(defaults.bool(forKey: DevicePairing.enabledKey))
    }
}
