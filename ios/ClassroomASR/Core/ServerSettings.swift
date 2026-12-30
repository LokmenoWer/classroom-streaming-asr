import Foundation

struct ServerSettings {
    var serverURL: String
    var accessToken: String

    init(serverURL: String, accessToken: String) {
        self.serverURL = serverURL
        self.accessToken = accessToken
    }

    init(defaults: UserDefaults = .standard, manual: Bool = false) {
        if !manual && defaults.bool(forKey: DevicePairing.enabledKey) {
            self = DevicePairing.load()?.settings ?? ServerSettings(serverURL: "", accessToken: "")
            return
        }
        func load(_ key: String, _ fallback: String) -> String {
            defaults.string(forKey: key) ?? (Bundle.main.object(forInfoDictionaryKey: fallback) as? String) ?? ""
        }
        self.init(serverURL: load("server_url", "ASRServerURL"), accessToken: load("access_token", "ASRAccessToken"))
    }

    private var address: String { serverURL.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var token: String { accessToken.trimmingCharacters(in: .whitespacesAndNewlines) }

    var url: URL? {
        if DevicePairing.isDirectory(address) {
            // This URL identifies the Mac across launches. The directory key
            // stays on the device and is never appended to a network URL.
            return DevicePairing(serverURL: address, accessToken: token).directory
        }
        guard var parts = URLComponents(string: address),
              let scheme = parts.scheme?.lowercased(), ["ws", "wss"].contains(scheme),
              let host = parts.host, !host.isEmpty, host.lowercased() != "your_server_ip",
              parts.user == nil, parts.password == nil, parts.fragment == nil,
              (1...65535).contains(parts.port ?? 80), parts.path == "/ws" else { return nil }
        var items = parts.queryItems ?? []
        items.removeAll { $0.name == "token" }
        items.append(URLQueryItem(name: "token", value: token))
        parts.queryItems = items
        // The Python server decodes query strings as form data.
        parts.percentEncodedQuery = parts.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        return parts.url
    }

    var validationError: String? {
        if url == nil { return "请输入以 ws:// 或 wss:// 开头、以 /ws 结尾的地址" }
        if token.isEmpty || token.hasPrefix("replace-") { return "请输入电脑端配置的访问令牌" }
        return nil
    }

    func save(to defaults: UserDefaults = .standard) {
        defaults.set(false, forKey: DevicePairing.enabledKey)
        defaults.set(address, forKey: "server_url")
        defaults.set(token, forKey: "access_token")
    }
}
