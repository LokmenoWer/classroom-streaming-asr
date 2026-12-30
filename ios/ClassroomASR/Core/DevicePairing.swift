import Foundation
import Security

/// A one-time setup sent to the app's private Library directory by a paired Mac.
/// Never package a per-device credential in Info.plist or the app bundle.
struct DevicePairing: Codable, Equatable {
    let serverURL: String
    let accessToken: String

    var settings: ServerSettings {
        ServerSettings(serverURL: serverURL, accessToken: accessToken)
    }

    static func isDirectory(_ value: String) -> Bool {
        let prefix = "https://api.github.com/gists/"
        let id = value.dropFirst(prefix.count)
        return value.hasPrefix(prefix) && id.utf8.count == 32 && id.utf8.allSatisfy {
            (48...57).contains($0) || (97...102).contains($0)
        }
    }

    var directory: URL? {
        guard Self.isDirectory(serverURL),
              Data(base64Encoded: accessToken)?.count == 32 else { return nil }
        return URL(string: serverURL)
    }

    private var valid: Bool {
        if directory != nil { return true }
        guard settings.validationError == nil,
              let components = URLComponents(string: serverURL),
              components.scheme == "wss", components.query == nil,
              accessToken.utf8.count >= 20, accessToken.utf8.count <= 256 else { return false }
        return accessToken.utf8.allSatisfy { (33...126).contains($0) }
    }

    static let enabledKey = "paired_server_enabled"

    /// Preserve manual settings and remove the transfer file only after a
    /// successful write. The system may deny keychain access before first unlock.
    @discardableResult
    static func importOnce(from file: URL, defaults: UserDefaults, store: (Data) -> Bool) -> Bool {
        guard let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize,
              size <= 4096, let data = try? Data(contentsOf: file),
              let value = try? JSONDecoder().decode(Self.self, from: data),
              value.valid, let encoded = try? JSONEncoder().encode(value),
              store(encoded) else { return false }
        defaults.set(true, forKey: enabledKey)
        try? FileManager.default.removeItem(at: file)
        return true
    }

    private static var query: [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: (Bundle.main.bundleIdentifier ?? "ClassroomASR") + ".pairing",
            kSecAttrAccount as String: "transcriber"
        ]
    }

    static func installIfPresent() {
        guard let library = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first else { return }
        importOnce(from: library.appendingPathComponent("ClassroomASR-pairing.json"), defaults: .standard) { data in
            let attributes: [String: Any] = [
                kSecValueData as String: data,
                kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
            ]
            let result = SecItemUpdate(query as CFDictionary, attributes as CFDictionary)
            if result == errSecSuccess { return true }
            guard result == errSecItemNotFound else { return false }
            let item = query.merging(attributes) { _, new in new }
            return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
        }
    }

    static func load() -> DevicePairing? {
        var request = query
        request[kSecReturnData as String] = true
        request[kSecMatchLimit as String] = kSecMatchLimitOne
        var value: CFTypeRef?
        guard SecItemCopyMatching(request as CFDictionary, &value) == errSecSuccess,
              let data = value as? Data,
              let pairing = try? JSONDecoder().decode(Self.self, from: data),
              pairing.valid else { return nil }
        return pairing
    }
}
