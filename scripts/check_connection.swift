import Foundation

/// Use the actual iPhone client. Random searches test both authorization
/// scopes without requesting the contents of any lecture.
@main
struct ClassroomConnectionCheck {
    private struct Config: Decodable {
        let port: Int
        let token: String
        let history_enabled: Bool?
    }

    private static func check(_ settings: ServerSettings, paired: Bool) async -> Bool {
        let client = HistoryClient(settings: settings)
        do {
            let result = try await client.list(query: UUID().uuidString, limit: 1)
            await client.close()
            return result.paired == paired && result.writable && result.items.isEmpty && result.total == 0
        } catch {
            await client.close()
            return false
        }
    }

    static func main() async {
        let fs = FileManager.default
        let root = URL(fileURLWithPath: fs.currentDirectoryPath, isDirectory: true)
        let remote = fs.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/ClassroomASR/Remote")
        guard let contents = try? Data(contentsOf: root.appendingPathComponent("config.json")),
              let cfg = try? JSONDecoder().decode(Config.self, from: contents),
              (1...65535).contains(cfg.port), !cfg.token.isEmpty else {
            print("无法读取配置。请检查项目目录下的 config.json。")
            exit(1)
        }
        guard cfg.history_enabled != false else {
            print("历史接口已关闭。电脑仍可通过“历史会话”只读浏览。")
            exit(1)
        }
        let local = ServerSettings(serverURL: "ws://127.0.0.1:\(cfg.port)/ws", accessToken: cfg.token)
        guard await check(local, paired: false) else {
            print("未能连上本机历史服务。请确认已启动新版“启动服务”，并检查配置中的端口和令牌。")
            exit(1)
        }
        print("本机历史服务可用。")
        guard fs.fileExists(atPath: root.appendingPathComponent("tools/.paired-enabled").path) else {
            print("此 Mac 未启用跨网自动配对。")
            return
        }
        guard let data = try? Data(contentsOf: remote.appendingPathComponent("pairing.json")),
              let profile = try? JSONDecoder().decode(DevicePairing.self, from: data),
              profile.directory != nil else {
            print("未找到有效的 Mac 配对设置。请保留原配对文件，参考 README 检查配置。")
            exit(1)
        }
        guard fs.fileExists(atPath: remote.appendingPathComponent("current.json").path) else {
            print("自动配对网关暂未发布地址。请查看启动窗口。")
            exit(1)
        }
        print("正在从公网验证配对和历史查询。")
        guard await check(profile.settings, paired: true) else {
            print("本机可用，公网回连尚未通过。刚启动时请保留原窗口，稍后重试。也可在手机设置里点“测试历史会话连接”。")
            exit(1)
        }
        print("跨网验证通过。已从这台 Mac 通过手机端的配对流程查询历史，无需重新填写地址和令牌。")
    }
}
