import CryptoKit
import XCTest
@testable import ClassroomASR

final class PairedSocketTests: XCTestCase {
    private let key = Data(repeating: 1, count: 32)
    private let proof = Data(repeating: 2, count: 32)
    private let directory = "https://api.github.com/gists/" + String(repeating: "a", count: 32)

    private var profile: DevicePairing {
        DevicePairing(serverURL: directory, accessToken: key.base64EncodedString())
    }

    func testOfflineLookupsRemainWithinHourlyBudget() {
        var retry = PairedDirectory.Retry()
        let start = Date()
        let requests = (0..<3600).filter { retry.begin(at: start.addingTimeInterval(Double($0))) }
        XCTAssertEqual(Array(requests.prefix(4)), [0, 12, 36, 84])
        XCTAssertLessThan(requests.count, 50)
        XCTAssertTrue(retry.begin(at: start.addingTimeInterval(4000)))
        XCTAssertTrue(retry.begin(at: start.addingTimeInterval(4012)))
    }

    private func seal(_ url: String = "wss://test-node.trycloudflare.com/ws") throws -> Data {
        let data = try JSONSerialization.data(withJSONObject: [
            "version": 1, "url": url, "token": String(repeating: "t", count: 32),
            "issued": 1234567890, "proof": proof.base64EncodedString()
        ])
        return try XCTUnwrap(AES.GCM.seal(data, using: SymmetricKey(data: key),
                                         authenticating: Data("ClassroomASR pairing v1".utf8)).combined)
    }

    func testDirectoryDoesNotExposeKeyOrAcceptLookalikes() {
        XCTAssertEqual(profile.settings.url?.absoluteString, directory)
        XCTAssertNil(profile.settings.validationError)
        for url in [directory + "/raw", directory + "?url=bad", String(directory.dropLast()),
                    directory.replacingOccurrences(of: "github.com", with: "github.com.invalid")] {
            XCTAssertNil(DevicePairing(serverURL: url, accessToken: profile.accessToken).directory)
        }
        XCTAssertNil(DevicePairing(serverURL: directory, accessToken: "short").directory)
    }

    func testEncryptedDirectoryAndProofBoundToChallenge() throws {
        let sealed = try seal()
        let body = try JSONSerialization.data(withJSONObject: [
            "files": ["endpoint.txt": ["content": sealed.base64EncodedString() + "\n", "truncated": false]]
        ])
        let endpoint = try PairedEndpoint.open(PairedEndpoint.envelope(body), for: profile)
        XCTAssertEqual(endpoint.url, "wss://test-node.trycloudflare.com/ws")
        let nonce = String(repeating: "a", count: 64)
        let response = Data(HMAC<SHA256>.authenticationCode(for: Data(nonce.utf8), using: SymmetricKey(data: proof)))
        XCTAssertTrue(endpoint.verifies(response.base64EncodedString(), for: nonce))
        XCTAssertFalse(endpoint.verifies(response.base64EncodedString(), for: String(repeating: "b", count: 64)))
        XCTAssertFalse(endpoint.verifies("invalid", for: nonce))
    }

    func testRejectsCorruptionAndWrongKeys() throws {
        var sealed = try seal()
        let wrong = DevicePairing(serverURL: directory, accessToken: proof.base64EncodedString())
        XCTAssertThrowsError(try PairedEndpoint.open(sealed, for: wrong))
        sealed[13] ^= 1
        XCTAssertThrowsError(try PairedEndpoint.open(sealed, for: profile))
        let truncated = try JSONSerialization.data(withJSONObject: [
            "files": ["endpoint.txt": ["content": sealed.base64EncodedString(), "truncated": true]]
        ])
        XCTAssertThrowsError(try PairedEndpoint.envelope(truncated))
    }

    func testRejectsUnexpectedDestinationEvenWithValidSignature() throws {
        for url in ["ws://test.trycloudflare.com/ws", "wss://test.trycloudflare.com/ws?token=bad",
                    "wss://test.trycloudflare.com.evil.org/ws", "wss://user@test.trycloudflare.com/ws"] {
            let blob = try seal(url)
            XCTAssertThrowsError(try PairedEndpoint.open(blob, for: profile))
        }
    }
}
