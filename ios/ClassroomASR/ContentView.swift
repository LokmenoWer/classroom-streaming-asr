import SwiftUI

struct ContentView: View {
    @ObservedObject var model: RecordingModel
    @Environment(\.verticalSizeClass) private var height
    @State private var settingsOpen = ServerSettings().validationError != nil
    @State private var editor: EditSnapshot?
    @State private var confirmNew = false
    @State private var historyOpen = false
    @State private var confirmDiscard = false
    private var state: RecordingSnapshot { model.view }
    private var compact: Bool { height == .compact }

    var body: some View {
        NavigationStack {
            VStack(spacing: compact ? 6 : 14) {
                status
                warnings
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
                    Button { historyOpen = true } label: {
                        Label("历史会话", systemImage: "clock.arrow.circlepath")
                    }.disabled(model.requesting)
                }
                ToolbarItemGroup(placement: .navigationBarTrailing) {
                    if state.canConfigure {
                        Button { settingsOpen = true } label: { Label("服务器设置", systemImage: "gearshape") }
                            .disabled(model.requesting)
                    }
                    if !state.transcript.isEmpty {
                        ShareLink(item: TranscriptShareItem(buffer: state.transcript),
                                  preview: SharePreview("课堂文稿")) {
                            Label("分享文稿", systemImage: "square.and.arrow.up")
                        }
                    }
                    if state.phase == .paused {
                        Menu {
                            if (state.connection == .offline || state.connection == .retrying) &&
                                (state.pendingEditCount > 0 || state.queuedSeconds > 0) &&
                                state.serverMismatchWarning == nil {
                                Button("仅同步离线修改", action: model.syncNow)
                            }
                            Button("仅本机结束", role: .destructive) { confirmDiscard = true }
                        } label: { Label("更多操作", systemImage: "ellipsis.circle") }
                    }
                }
            }
        }
        .tint(.classroom)
        .sheet(isPresented: $historyOpen) {
            HistoryLibraryView(allowPlayback: !state.hasUnfinishedLecture, onRead: model.reflectHistory)
        }
        .sheet(isPresented: $settingsOpen) {
            ServerForm(hasRecording: state.hasUnfinishedLecture, onSaved: model.notifyServerSettingsChanged)
        }
        .sheet(item: $editor) { item in
            EditorSheet(snapshot: item) { baseVersion, original, edited in
                model.commitEdit(baseVersion: baseVersion, original: original, edited: edited)
            }
        }
        .alert("无法开始转录", isPresented: Binding(get: { model.issue != nil }, set: { if !$0 { model.issue = nil } })) {
            if model.denied {
                Button("打开设置") {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
            }
            Button("关闭", role: .cancel) {}
        } message: { Text(model.issue ?? "") }
        .confirmationDialog(state.lastSavedID == nil ? "新转录会替换当前文稿，请先分享需要保留的内容。" :
                                "当前课程已保存，可在历史会话中回看。",
                            isPresented: $confirmNew, titleVisibility: .visible) {
            Button("开始新转录", role: state.lastSavedID == nil ? .destructive : nil, action: model.record)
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
            HStack(spacing: 12) {
                if state.hasUnfinishedLecture || state.pendingEditCount > 0 {
                    syncBadge
                }
                if state.queuedSeconds > 0 {
                    Label("待上传 \(time(state.queuedSeconds))", systemImage: "icloud.and.arrow.up")
                }
                if state.recognitionLag >= 2 {
                    Label("识别落后 \(state.recognitionLag)秒", systemImage: "clock")
                }
                if state.hasAudioGap {
                    Label("存在缺口", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
            }.font(.caption).foregroundStyle(.secondary)
        }.padding(.horizontal, 4)
    }

    private var syncBadge: some View {
        let icon: String
        let color: Color
        let label: String
        switch state.syncState {
        case .synced:
            icon = "checkmark.circle"
            color = .classroom
            label = "已同步"
        case .pendingSync:
            icon = "arrow.triangle.2.circlepath.circle"
            color = .orange
            label = state.pendingEditCount > 0 ? "待同步(\(state.pendingEditCount))" : "待同步"
        case .syncing:
            icon = "arrow.triangle.2.circlepath"
            color = .classroom
            label = state.pendingEditCount > 0 ? "同步中(\(state.pendingEditCount))" : "同步中"
        case .offline:
            icon = "wifi.slash"
            color = .secondary
            label = "离线"
        }
        return Label(label, systemImage: icon).foregroundStyle(color)
    }

    @ViewBuilder
    private var warnings: some View {
        if let message = model.archiveWarning {
            Label(message, systemImage: "iphone.slash").font(.footnote).foregroundStyle(.orange)
        }
        if let mismatch = state.serverMismatchWarning, !mismatch.isEmpty {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.shield.fill").foregroundStyle(.orange)
                Text(mismatch).font(.footnote).foregroundStyle(.primary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(Color.orange.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
        }
        if state.transcript.hasEditConflict && state.incompleteIssues.isEmpty {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                Text("有 \(max(1, state.transcript.editConflictCount)) 处修改与服务器识别存在冲突，请核对文稿。")
                    .font(.footnote).foregroundStyle(.primary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(Color.orange.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
        }
        if !state.incompleteIssues.isEmpty {
            let isSaved = state.phase == .idle
            let accent: Color = isSaved ? .orange : .red
            let icon = isSaved ? "exclamationmark.triangle.fill" : "exclamationmark.circle.fill"
            let title = isSaved
                ? "已保存到电脑，但存在不完整项（文稿已保留，可分享）"
                : "保存未完整，本地文稿与缓存已保留"
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: icon).foregroundStyle(accent)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.footnote.weight(.semibold))
                    Text(state.incompleteIssues.joined(separator: "；")).font(.caption).foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(accent.opacity(isSaved ? 0.14 : 0.10), in: RoundedRectangle(cornerRadius: 12))
        }
    }

    private var indicator: Color {
        if state.serverMismatchWarning != nil || !state.incompleteIssues.isEmpty ||
            state.phase == .interrupted || state.phase == .recovering || state.connection == .retrying {
            return .orange
        }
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
                    Text(state.transcript.hasDraftText ? "灰色部分待校正" : "课堂文稿")
                        .font(.footnote).foregroundStyle(.secondary)
                    Spacer()
                    if state.editable && !state.transcript.isEmpty {
                        Button {
                            editor = EditSnapshot(
                                baseDocVersion: state.transcript.docVersion,
                                original: state.transcript.text,
                                duringRecording: state.capturing
                            )
                        } label: {
                            Label("编辑文稿", systemImage: "pencil")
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
                if !compact {
                    Button { historyOpen = true } label: {
                        Label("查看历史会话", systemImage: "clock.arrow.circlepath")
                    }.buttonStyle(.bordered).foregroundStyle(Color.classroom).padding(.top, 8)
                }
            case .recording:
                Text(state.connection == .online ? "正在聆听…" : "正在暂存录音").font(.headline)
                Text(state.connection == .online ? "识别出的文字会出现在这里。" : "连上电脑后会自动补发，暂存期间请勿退出进程。")
            case .interrupted:
                Text("录音暂时中断").font(.headline)
                Text("通话或其他应用释放麦克风后，系统允许时会自动恢复。")
            case .paused:
                Text("暂无文字").font(.headline)
                Text("可以继续录音，也可以保存或结束。")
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
                if !state.incompleteIssues.isEmpty {
                    action("重试保存", icon: "arrow.clockwise", perform: model.save)
                        .disabled(state.serverMismatchWarning != nil)
                    Button(action: model.forceSave) {
                        Label("强制保存并结束", systemImage: "checkmark.shield").frame(maxWidth: .infinity, minHeight: 24)
                    }.buttonStyle(.bordered)
                        .disabled(state.serverMismatchWarning != nil)
                } else {
                    action("继续转录", icon: "play.fill", perform: model.record)
                        .disabled(state.serverMismatchWarning != nil)
                    Button(action: model.save) {
                        Label("保存并结束", systemImage: "checkmark").frame(maxWidth: .infinity, minHeight: 24)
                    }.buttonStyle(.bordered)
                        .disabled(state.serverMismatchWarning != nil)
                }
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

private struct TranscriptShareItem: Transferable {
    let buffer: TranscriptBuffer

    static var transferRepresentation: some TransferRepresentation {
        ProxyRepresentation(exporting: { $0.buffer.text })
    }
}

private struct ServerForm: View {
    let hasRecording: Bool
    let onSaved: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var values = ServerSettings(manual: true)
    @State private var paired = UserDefaults.standard.bool(forKey: DevicePairing.enabledKey)
    private let hasPairing = DevicePairing.load() != nil
    @State private var error: String?
    @State private var keepText = UserDefaults.standard.object(forKey: HistoryArchive.keepKey) as? Bool ?? true
    @State private var confirmClear = false
    @State private var checking = false
    @State private var testResult: String?
    @State private var checkTask: Task<Void, Never>?
    @State private var cleared = false

    private var proposed: ServerSettings {
        if paired && hasPairing, let saved = DevicePairing.load() { return saved.settings }
        return values
    }

    private func invalidateCheck() {
        checkTask?.cancel()
        checkTask = nil
        checking = false
        testResult = nil
        error = nil
    }

    private func checkConnection() {
        invalidateCheck()
        let target = proposed
        if let message = target.validationError { error = message; return }
        checking = true
        checkTask = Task {
            let client = HistoryClient(settings: target)
            do {
                let page = try await client.list(limit: 1)
                if !Task.isCancelled { testResult = "连接成功，可查看 \(page.total) 份电脑文稿。" }
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
            if !Task.isCancelled { checking = false }
            await client.close()
        }
    }

    var body: some View {
        NavigationStack {
            Form {
                if hasPairing {
                    Section {
                        Toggle("使用已配对的 Mac", isOn: $paired)
                    } footer: {
                        Text("电脑开启跨网转录后即可连接。关闭此选项可改用以前手动填写的服务器。")
                    }
                }
                if !paired || !hasPairing {
                    Section {
                        TextField("ws://192.168.1.100:14514/ws", text: $values.serverURL)
                            .keyboardType(.URL).accessibilityLabel("服务器地址")
                    } header: { Text("服务器地址") } footer: {
                        Text("填写电脑的 WebSocket 地址，以 /ws 结尾。公网连接请使用加密的 wss://。")
                    }
                    Section("访问令牌") {
                        SecureField("与电脑端的 token 保持一致", text: $values.accessToken).accessibilityLabel("访问令牌")
                    }
                }
                if hasRecording {
                    Text("当前有未保存的文稿绑定在原地址；若改为新地址，需改回原地址才能继续同步，或选择「仅本机结束」。")
                        .foregroundStyle(.orange)
                }
                Section {
                    Button(action: checkConnection) {
                        HStack {
                            if checking { ProgressView() }
                            Text(checking ? "正在检查连接…" : "测试历史会话连接")
                        }
                    }.disabled(checking)
                    if let testResult { Label(testResult, systemImage: "checkmark.circle").foregroundStyle(Color.classroom) }
                    if let error { Text(error).foregroundStyle(.red) }
                } footer: { Text("使用当前填写的设置检查历史权限，不启动录音。") }
                Section {
                    Toggle("保存本机文稿", isOn: $keepText)
                    Button("清除当前服务器的本机文稿", role: .destructive) {
                        confirmClear = true
                    }.disabled(HistoryArchive.scope(for: ServerSettings()) == nil)
                    if cleared { Text("已清除本机文稿。").font(.footnote) }
                } header: { Text("历史会话") } footer: {
                    Text("收到保存回执后保留文字副本，便于离线阅读。原录音保留在电脑上。关闭此项不会清除已有副本。")
                }
            }
            .onChange(of: values.serverURL) { _ in invalidateCheck() }
            .onChange(of: values.accessToken) { _ in invalidateCheck() }
            .onChange(of: paired) { _ in invalidateCheck() }
            .onDisappear { checkTask?.cancel() }
            .textInputAutocapitalization(.never).autocorrectionDisabled()
            .navigationTitle("服务器设置").navigationBarTitleDisplayMode(.inline)
            .alert("清除本机文稿？", isPresented: $confirmClear) {
                Button("取消", role: .cancel) {}
                Button("清除", role: .destructive) {
                    guard let scope = HistoryArchive.scope(for: ServerSettings()) else { return }
                    Task {
                        do { try await HistoryArchive.shared.clear(scope: scope); cleared = true }
                        catch { self.error = "清除本机文稿失败，请重试。" }
                    }
                }
            } message: { Text("只清除当前已连接服务器的本机副本。电脑上的录音和文稿不受影响。") }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        if paired && hasPairing {
                            UserDefaults.standard.set(true, forKey: DevicePairing.enabledKey)
                        } else {
                            error = values.validationError
                            guard error == nil else { return }
                            values.save()
                        }
                        UserDefaults.standard.set(keepText, forKey: HistoryArchive.keepKey)
                        onSaved()
                        dismiss()
                    }
                }
            }
        }.tint(.classroom)
    }
}
