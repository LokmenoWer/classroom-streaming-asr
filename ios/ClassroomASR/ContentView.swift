import SwiftUI

struct ContentView: View {
    @ObservedObject var model: RecordingModel
    @Environment(\.verticalSizeClass) private var height
    @State private var settingsOpen = ServerSettings().validationError != nil
    @State private var editor: EditSnapshot?
    @State private var confirmNew = false
    @State private var confirmDiscard = false
    private var state: RecordingSnapshot { model.view }
    private var compact: Bool { height == .compact }

    var body: some View {
        NavigationStack {
            VStack(spacing: compact ? 6 : 14) {
                status
                document
                controls
            }
            .padding(.horizontal, compact ? 12 : 18)
            .padding(.vertical, compact ? 4 : 12)
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle("课堂转录")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    Button { settingsOpen = true } label: { Label("服务器设置", systemImage: "gearshape") }
                        .disabled(!state.canConfigure || model.requesting)
                }
                ToolbarItemGroup(placement: .navigationBarTrailing) {
                    if !state.transcript.isEmpty {
                        ShareLink(item: state.transcript.text) {
                            Label("分享文稿", systemImage: "square.and.arrow.up")
                        }
                    }
                    if state.phase == .paused {
                        Menu {
                            Button("仅本机结束", role: .destructive) { confirmDiscard = true }
                        } label: { Label("更多操作", systemImage: "ellipsis.circle") }
                    }
                }
            }
        }
        .tint(.classroom)
        .sheet(isPresented: $settingsOpen) { ServerForm(hasRecording: state.phase == .paused) }
        .sheet(item: $editor) { item in EditorSheet(snapshot: item, commit: model.edit) }
        .alert("无法开始转录", isPresented: Binding(get: { model.issue != nil }, set: { if !$0 { model.issue = nil } })) {
            if model.denied {
                Button("打开设置") {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
            }
            Button("关闭", role: .cancel) {}
        } message: { Text(model.issue ?? "") }
        .confirmationDialog("开始后会替换当前页面的文稿。需要副本时，请先分享文稿。",
                            isPresented: $confirmNew, titleVisibility: .visible) {
            Button("开始新转录", role: .destructive, action: model.record)
        }
        .confirmationDialog("未发送的录音将被丢弃，修改不会保存到电脑。文稿仍可在本页分享。",
                            isPresented: $confirmDiscard, titleVisibility: .visible) {
            Button("放弃补发并结束", role: .destructive, action: model.finishLocally)
        }
    }

    private var status: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 9) {
                if model.requesting || state.phase == .pausing || state.phase == .saving {
                    ProgressView().controlSize(.small)
                } else {
                    Circle().fill(indicator).frame(width: 9, height: 9).accessibilityHidden(true)
                }
                Text(model.requesting ? "正在检查麦克风权限" : state.status)
                    .font(.subheadline.weight(.medium)).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 2)
                Text(time(state.elapsed))
                    .font(.system(compact ? .headline : .title2, design: .rounded, weight: .semibold))
                    .monospacedDigit().fixedSize().accessibilityLabel("已录音 \(state.elapsed) 秒")
            }
            if state.queuedSeconds > 0 || state.splitRecording {
                HStack(spacing: 12) {
                    if state.queuedSeconds > 0 {
                        Label("待发送 \(time(state.queuedSeconds))", systemImage: "icloud.and.arrow.up")
                    }
                    if state.splitRecording { Text("重连后录音分段保存") }
                }.font(.caption).foregroundStyle(.secondary)
            }
        }.padding(.horizontal, 4)
    }

    private var indicator: Color {
        if state.phase == .interrupted || state.phase == .recovering || state.connection == .retrying { return .orange }
        if state.phase == .recording { return .red }
        if state.phase == .paused { return .classroom }
        return .secondary
    }

    private func time(_ seconds: Int) -> String {
        let tail = String(format: "%02d:%02d", seconds / 60 % 60, seconds % 60)
        return seconds >= 3600 ? String(format: "%d:", seconds / 3600) + tail : tail
    }

    private var document: some View {
        VStack(spacing: 0) {
            if !state.transcript.isEmpty || state.editable {
                HStack {
                    Text(state.transcript.liveText.isEmpty ? "课堂文稿" : "灰色部分待校正")
                        .font(.footnote).foregroundStyle(.secondary)
                    Spacer()
                    if state.editable {
                        Button {
                            editor = EditSnapshot(original: state.transcript.stableText, duringRecording: state.capturing)
                        } label: {
                            Label(state.capturing ? "编辑已校正文字" : "编辑全文", systemImage: "pencil")
                                .font(.subheadline.weight(.medium)).frame(minHeight: compact ? 32 : 44)
                        }
                    }
                }.padding(.horizontal, 18).frame(minHeight: compact ? 32 : 44)
                Divider()
            }
            if state.transcript.isEmpty {
                placeholder
            } else {
                TranscriptReader(value: state.transcript)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 20))
        .clipShape(RoundedRectangle(cornerRadius: 20))
    }

    private var placeholder: some View {
        VStack(spacing: compact ? 5 : 12) {
            if !compact {
                Image(systemName: state.capturing ? "waveform" : "waveform.circle.fill")
                    .font(.system(size: 60, weight: .light))
                    .foregroundStyle(Color.classroom).padding(.bottom, 4).accessibilityHidden(true)
            }
            switch state.phase {
            case .idle:
                Text("准备好记录这堂课了").font(.headline)
                Text("开始后可以锁屏或切换应用，\n语音会发送到你设置的电脑进行转录。")
            case .recording:
                Text(state.connection == .online ? "正在聆听…" : "正在暂存录音").font(.headline)
                Text(state.connection == .online ? "识别出的文字会出现在这里。" : "连上电脑后会自动补发，暂存期间请勿退出进程。")
            case .interrupted:
                Text("录音暂时中断").font(.headline)
                Text("通话或其他应用释放麦克风后，系统允许时会自动恢复。")
            case .paused:
                Text("暂无文字").font(.headline)
                Text("可以继续录音，也可以编辑文稿。")
            case .recovering, .pausing, .saving:
                Text(state.status).font(.headline)
            }
        }.multilineTextAlignment(.center).font(.subheadline).foregroundStyle(.secondary)
            .padding(.horizontal, 16).frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var controls: some View {
        HStack(spacing: 12) {
            switch state.phase {
            case .idle:
                action(state.transcript.isEmpty ? "开始转录" : "开始新转录", icon: "mic.fill") {
                    if ServerSettings().validationError != nil { settingsOpen = true }
                    else if !state.transcript.isEmpty { confirmNew = true }
                    else { model.record() }
                }
            case .recording, .recovering:
                action("暂停录音", icon: "pause.fill", perform: model.pause)
            case .interrupted:
                action("恢复录音", icon: "mic.fill", perform: model.retryMicrophone)
                Button("暂停", action: model.pause).buttonStyle(.bordered)
            case .paused:
                action("继续转录", icon: "play.fill", perform: model.record)
                Button(action: model.save) {
                    Label("保存并结束", systemImage: "checkmark").frame(maxWidth: .infinity, minHeight: 24)
                }.buttonStyle(.bordered)
            case .saving, .pausing:
                action(state.phase == .saving ? "保存中" : "暂停中", icon: "hourglass") {}.disabled(true)
            }
        }.controlSize(.large).font(.headline).disabled(model.requesting)
    }

    private func action(_ title: String, icon: String, perform: @escaping () -> Void) -> some View {
        Button(action: perform) {
            Label(title, systemImage: icon).frame(maxWidth: .infinity, minHeight: 24)
        }.buttonStyle(.borderedProminent).foregroundStyle(.white)
    }
}

extension Color {
    static let classroom = Color(uiColor: UIColor { traits in
        traits.userInterfaceStyle == .dark
        ? UIColor(red: 0.13, green: 0.57, blue: 0.51, alpha: 1)
        : UIColor(red: 0.02, green: 0.42, blue: 0.39, alpha: 1)
    })
}

private struct ServerForm: View {
    let hasRecording: Bool
    @Environment(\.dismiss) private var dismiss
    @State private var values = ServerSettings()
    @State private var error: String?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("ws://192.168.1.100:14514/ws", text: $values.serverURL)
                        .keyboardType(.URL).accessibilityLabel("服务器地址")
                } header: { Text("服务器地址") } footer: {
                    Text("填写电脑的 WebSocket 地址，以 /ws 结尾。公网连接请使用加密的 wss://。")
                }
                Section("访问令牌") {
                    SecureField("与电脑端的 token 保持一致", text: $values.accessToken).accessibilityLabel("访问令牌")
                }
                if hasRecording {
                    Text("修改后，继续或保存会把待发送的音频和文稿发送到新地址。").foregroundStyle(.orange)
                }
                if let error { Text(error).foregroundStyle(.red) }
            }
            .textInputAutocapitalization(.never).autocorrectionDisabled()
            .navigationTitle("服务器设置").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        error = values.validationError
                        guard error == nil else { return }
                        values.save()
                        dismiss()
                    }
                }
            }
        }.tint(.classroom)
    }
}
