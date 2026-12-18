import SwiftUI

struct ContentView: View {
    @ObservedObject var controller: TranscriptionController
    @Environment(\.verticalSizeClass) private var height
    @State private var snapshot: Snapshot?
    @State private var confirmLocalFinish = false
    @State private var confirmStart = false
    @State private var showError = false
    private let accent = Color(red: 0.04, green: 0.44, blue: 0.39)

    private struct Snapshot: Identifiable {
        let id = UUID()
        let text: String
        let recording: Bool
    }

    private var action: (String, String) {
        switch controller.state {
        case .idle: return ("开始转录", "mic.fill")
        case .error: return ("重新连接", "arrow.clockwise")
        case .recording: return ("暂停", "pause.fill")
        case .paused: return ("继续转录", "play.fill")
        case .connecting: return ("连接中", "network")
        case .stopping: return ("暂停中", "hourglass")
        case .saving: return ("保存中", "hourglass")
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 14) {
                Text("课堂转录").font(.title2.bold())
                Spacer()
                if controller.state == .paused {
                    Button("仅本机结束") { confirmLocalFinish = true }
                        .font(.subheadline)
                }
                if !controller.transcript.isEmpty {
                    ShareLink(item: controller.transcript) {
                        Image(systemName: "square.and.arrow.up").frame(width: 44, height: 44)
                    }.accessibilityLabel("分享文稿")
                }
                Button { controller.settingsPresented = true } label: {
                    Image(systemName: "gearshape").frame(width: 44, height: 44)
                }
                .accessibilityLabel("服务器设置")
                .disabled(!controller.canStart)
            }
            .padding(.leading, 20).padding(.trailing, 10)
            .padding(.vertical, height == .compact ? 0 : 6)

            HStack(spacing: 9) {
                if controller.state == .error {
                    Button { showError = true } label: {
                        Label(controller.status, systemImage: "exclamationmark.circle.fill")
                            .lineLimit(2).multilineTextAlignment(.leading)
                    }.foregroundStyle(.red)
                } else {
                    Circle().fill(controller.reconnecting ? Color.orange : controller.state == .recording ? Color.red : Color.secondary)
                        .frame(width: 8, height: 8)
                    Text(controller.status).lineLimit(2)
                }
                Spacer(minLength: 4)
                Text(String(format: "%02d:%02d", controller.elapsed / 60, controller.elapsed % 60))
                    .font(.headline.monospacedDigit())
                    .fixedSize()
            }
            .font(.subheadline.weight(.medium))
            .padding(.horizontal, 20).padding(.vertical, height == .compact ? 6 : 12)
            .background(Color(uiColor: .secondarySystemBackground))

            if controller.transcript.isEmpty {
                emptyState
            } else {
                TranscriptTextView(stable: controller.stableText, live: controller.liveText)
            }

            if controller.canEdit || !controller.liveText.isEmpty {
                HStack {
                    if !controller.liveText.isEmpty {
                        Text("灰色文字正在校正").font(.footnote).foregroundStyle(.secondary)
                    }
                    Spacer()
                    if controller.canEdit {
                        Button {
                            snapshot = Snapshot(text: controller.stableText, recording: controller.state == .recording)
                        } label: {
                            Label(controller.state == .paused ? "编辑全文" : "编辑已校正文字", systemImage: "pencil")
                                .font(.subheadline.bold()).frame(minHeight: 44)
                        }
                    }
                }.padding(.horizontal, 20)
            }
            Divider()
            controls.padding(.horizontal, 18).padding(.vertical, height == .compact ? 6 : 14)
        }
        .tint(accent)
        .onAppear(perform: controller.showSettingsIfNeeded)
        .sheet(item: $snapshot) { item in
            TranscriptEditor(original: item.text, recording: item.recording, commit: controller.commitEdit)
        }
        .sheet(isPresented: $controller.settingsPresented) { SettingsView(controller: controller) }
        .alert("转录中断", isPresented: $showError) {
            Button("关闭", role: .cancel) {}
        } message: { Text(controller.status) }
        .confirmationDialog("未发送的录音将被丢弃，文稿仅保留在当前页面。需要保留时请先分享副本。",
                            isPresented: $confirmLocalFinish, titleVisibility: .visible) {
            Button("放弃补发并结束", role: .destructive, action: controller.finishLocally)
        }
        .confirmationDialog("新转录开始后会替换当前文稿。需要保留时，请先分享副本。",
                            isPresented: $confirmStart, titleVisibility: .visible) {
            Button("开始新转录", role: .destructive, action: controller.primaryAction)
        }
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            if height != .compact {
                Image(systemName: controller.state == .error ? "wifi.exclamationmark" : "waveform")
                    .font(.system(size: 38, weight: .medium)).foregroundStyle(accent)
                    .frame(width: 84, height: 84).background(accent.opacity(0.10), in: Circle())
            }
            switch controller.state {
            case .idle:
                Text("准备好上课了吗？").font(.headline)
                Text("点击下方按钮，语音会实时转为文字。")
            case .recording:
                Text(controller.reconnecting ? "网络中断，正在暂存录音" : "正在聆听…").font(.headline)
                Text("锁屏或切换应用后会继续录音，点击暂停即可停止。")
            case .error:
                if controller.permissionDenied {
                    Button("打开系统设置") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                } else {
                    Button("检查服务器设置") { controller.settingsPresented = true }
                }
            case .paused: Text("暂无文字，可编辑全文或继续转录")
            default: ProgressView()
            }
        }
        .font(.subheadline).foregroundStyle(.secondary)
        .multilineTextAlignment(.center).padding(.horizontal)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var controls: some View {
        HStack(spacing: 12) {
            Button {
                if controller.canStart && controller.needsConfiguration {
                    controller.settingsPresented = true
                } else if controller.canStart && !controller.transcript.isEmpty {
                    confirmStart = true
                } else {
                    controller.primaryAction()
                }
            } label: {
                Label(action.0, systemImage: action.1)
                    .frame(maxWidth: .infinity, minHeight: 32)
            }
            .buttonStyle(.borderedProminent)
            .disabled(!(controller.canStart || controller.state == .recording || controller.state == .paused))
            if controller.canCancel {
                Button("取消", action: controller.cancelConnection).frame(minHeight: 44)
            } else if controller.state == .paused {
                Button(action: controller.save) {
                    Label("保存并结束", systemImage: "checkmark").frame(minHeight: 32)
                }.buttonStyle(.bordered)
            }
        }
        .font(.headline).controlSize(.large)
    }
}

private struct SettingsView: View {
    @ObservedObject var controller: TranscriptionController
    @State private var serverURL = ""
    @State private var accessToken = ""

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("ws://192.168.1.100:14514/ws", text: $serverURL)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("服务器地址（以 /ws 结尾）")
                } footer: {
                    Text("iPhone 与 Mac 需连接到同一网络；公网部署建议使用 wss://。")
                }
                Section("访问令牌") {
                    SecureField("输入服务器令牌", text: $accessToken)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                }
                if let error = controller.settingsError {
                    Text(error).foregroundStyle(.red)
                }
            }
            .navigationTitle("服务器设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { controller.settingsPresented = false }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        _ = controller.saveSettings(serverURL: serverURL, accessToken: accessToken)
                    }
                }
            }
            .onAppear {
                serverURL = controller.serverURL.contains("YOUR_SERVER_IP") ? "" : controller.serverURL
                accessToken = controller.accessToken.hasPrefix("replace-") ? "" : controller.accessToken
                controller.settingsError = nil
            }
        }
    }
}
