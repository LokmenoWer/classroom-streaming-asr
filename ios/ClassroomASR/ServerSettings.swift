import Foundation

struct ServerSettings {
    var serverURL = UserDefaults.standard.string(forKey: "server_url")
        ?? Bundle.main.object(forInfoDictionaryKey: "ASRServerURL") as? String ?? ""
    var accessToken = UserDefaults.standard.string(forKey: "access_token")
        ?? Bundle.main.object(forInfoDictionaryKey: "ASRAccessToken") as? String ?? ""

    private var token: String { accessToken.trimmingCharacters(in: .whitespacesAndNewlines) }

    var url: URL? {
        let address = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var parts = URLComponents(string: address),
              let scheme = parts.scheme?.lowercased(), ["ws", "wss"].contains(scheme),
              let host = parts.host, !host.isEmpty, host != "YOUR_SERVER_IP",
              parts.path == "/ws" else { return nil }
        var query = (parts.queryItems ?? []).filter { $0.name != "token" }
        query.append(URLQueryItem(name: "token", value: token))
        parts.queryItems = query
        // Python parses a literal plus in a query as a space.
        parts.percentEncodedQuery = parts.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        return parts.url
    }

    var validationError: String? {
        if url == nil { return "请输入正确地址，例如 ws://192.168.1.100:14514/ws" }
        if token.isEmpty || token.hasPrefix("replace-") { return "请输入与服务端一致的访问令牌" }
        return nil
    }

    func save() {
        UserDefaults.standard.set(serverURL.trimmingCharacters(in: .whitespacesAndNewlines), forKey: "server_url")
        UserDefaults.standard.set(token, forKey: "access_token")
    }
}
