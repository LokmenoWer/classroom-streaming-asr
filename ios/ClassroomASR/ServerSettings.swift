import Foundation

struct ServerSettings {
    private static let urlKey = "server_url"
    private static let tokenKey = "access_token"

    static var serverURL: String {
        UserDefaults.standard.string(forKey: urlKey)
            ?? (Bundle.main.object(forInfoDictionaryKey: "ASRServerURL") as? String)
            ?? "ws://YOUR_SERVER_IP:14514/ws"
    }

    static var accessToken: String {
        UserDefaults.standard.string(forKey: tokenKey)
            ?? (Bundle.main.object(forInfoDictionaryKey: "ASRAccessToken") as? String)
            ?? "replace-with-a-long-random-token"
    }

    static func save(serverURL: String, accessToken: String) {
        UserDefaults.standard.set(serverURL.trimmingCharacters(in: .whitespacesAndNewlines), forKey: urlKey)
        UserDefaults.standard.set(accessToken.trimmingCharacters(in: .whitespacesAndNewlines), forKey: tokenKey)
    }

    static func validationError(serverURL: String, accessToken: String) -> String? {
        let rawURL = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let token = accessToken.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: rawURL), let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let scheme = components.scheme?.lowercased(), ["ws", "wss"].contains(scheme),
              components.host != nil, components.path == "/ws", !rawURL.contains("YOUR_SERVER_IP") else {
            return "请输入正确地址，例如 ws://192.168.1.100:14514/ws"
        }
        if token.isEmpty || token.hasPrefix("replace-") {
            return "请输入与服务端 config.json 一致的访问令牌"
        }
        return nil
    }

    static func needsConfiguration(serverURL: String, accessToken: String) -> Bool {
        validationError(serverURL: serverURL, accessToken: accessToken) != nil
    }
}
