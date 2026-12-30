import AVFoundation
import SwiftUI

@MainActor
private final class DetailModel: ObservableObject {
    let id: String
    let client: HistoryClient
    let scope: String?
    let onRead: (HistoryDetail) -> Void
    @Published var local: Bool
    @Published var cached = false
    @Published var loading = false
    @Published var saving = false
    @Published var detail: HistoryDetail?
    @Published var problem: String?
    @Published var progress: Double?
    @Published var sharing: HistoryExport?
    private var exportTask: Task<Void, Never>?

    init(id: String, local: Bool, settings: ServerSettings, onRead: @escaping (HistoryDetail) -> Void) {
        self.id = id
        self.local = local
        self.onRead = onRead
        client = HistoryClient(settings: settings)
        scope = HistoryArchive.scope(for: settings)
    }

    func load(online: Bool = false) async {
        guard !loading && !saving else { return }
        problem = nil
        loading = true
        defer { loading = false }
        do {
            guard let scope else { throw HistoryFailure.settings }
            cached = await HistoryArchive.shared.contains(id, scope: scope)
            if local && !online {
                detail = try await HistoryArchive.shared.read(id, scope: scope)
            } else {
                let result = try await client.read(id)
                try Task.checkCancellation()
                local = false
                await apply(result)
            }
        } catch {
            if !Task.isCancelled { problem = error.localizedDescription }
        }
    }

    private func apply(_ result: HistoryDetail) async {
        detail = result
        onRead(result)
        if cached { await cache(keep: !result.item.trashed) }
    }

    func cache(keep: Bool) async {
        guard let detail, let scope else { return }
        do {
            if keep { try await HistoryArchive.shared.store(detail, scope: scope) }
            else { try await HistoryArchive.shared.remove(id, scope: scope) }
            cached = keep
        } catch { problem = "本机文稿更新失败，请检查手机的剩余空间。" }
    }

    func update(_ item: HistoryItem, changes: HistoryChanges) async throws {
        guard !saving && !local else { throw HistoryFailure.disconnected }
        saving = true
        defer { saving = false }
        let result = try await client.update(item, changes: changes)
        await apply(result)
    }

    func edit(_ item: HistoryItem, segment: String, text: String) async throws {
        guard !saving && !local else { throw HistoryFailure.disconnected }
        saving = true
        defer { saving = false }
        let result = try await client.edit(item, segment: segment, text: text)
        await apply(result)
    }

    func export(_ format: HistoryExport.Format) {
        guard let detail, progress == nil else { return }
        problem = nil
        progress = 0
        exportTask = Task { [weak self, client] in
            defer { self?.progress = nil }
            do {
                let file = try await HistoryExport.prepare(detail, format: format, client: client) { [weak self] value in
                    await self?.setProgress(value)
                }
                if Task.isCancelled || self == nil { file.discard() }
                else { self?.sharing = file }
            } catch {
                if !Task.isCancelled { self?.problem = "导出未完成，" + error.localizedDescription }
            }
        }
    }

    private func setProgress(_ value: Double) { progress = value }
    func cancelExport() { exportTask?.cancel() }
    func close() {
        cancelExport()
        Task { [client] in await client.close() }
    }
}

private enum RevisionTarget: Identifiable {
    case information(HistoryDetail)
    case segment(HistoryItem, HistorySegment)

    var id: String {
        switch self {
        case .information: return "metadata"
        case .segment(_, let s): return "speech_" + s.id
        }
    }
}

struct HistoryDetailView: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @StateObject private var model: DetailModel
    @StateObject private var player: HistoryPlayer
    @State private var query = ""
    @State private var onlyFailed = false
    @State private var editing: RevisionTarget?
    @State private var confirmTrash = false
    @State private var confirmAudio = false
    @State private var confirmRemove = false
    private let allowPlayback: Bool

    init(id: String, local: Bool, settings: ServerSettings, allowPlayback: Bool,
         onRead: @escaping (HistoryDetail) -> Void) {
        self.allowPlayback = allowPlayback
        _model = StateObject(wrappedValue: DetailModel(id: id, local: local, settings: settings, onRead: onRead))
        _player = StateObject(wrappedValue: HistoryPlayer(settings: settings))
    }

    var body: some View {
        Group {
            if let detail = model.detail {
                content(detail)
                    .safeAreaInset(edge: .top, spacing: 0) {
                        if let progress = model.progress {
                            HStack {
                                ProgressView(value: progress).tint(.classroom)
                                Text(progress.formatted(.percent.precision(.fractionLength(0)))).font(.caption)
                                Button("取消", action: model.cancelExport)
                            }.padding(.horizontal).padding(.vertical, 8).background(.regularMaterial)
                        }
                    }
                    .safeAreaInset(edge: .bottom, spacing: 0) {
                        if canPlay(detail.item) { HistoryPlaybackBar(player: player, item: detail.item) }
                    }
                    .toolbar {
                        ToolbarItemGroup(placement: .primaryAction) {
                            if !model.local && !detail.item.trashed && detail.item.can_organize {
                                Button { change(detail, .init(starred: !detail.item.starred)) } label: {
                                    Label(detail.item.starred ? "取消星标" : "星标",
                                          systemImage: detail.item.starred ? "star.fill" : "star")
                                }.disabled(busy)
                            }
                            shareMenu(detail)
                            actions(detail)
                        }
                    }
            } else if model.loading {
                ProgressView("正在加载文稿")
            } else {
                VStack(spacing: 16) {
                    Image(systemName: "doc.text.magnifyingglass").font(.largeTitle).foregroundStyle(Color.classroom)
                    Text(model.problem ?? "暂时无法查看").multilineTextAlignment(.center).foregroundStyle(.secondary)
                    Button("重试") { Task { await model.load() } }.buttonStyle(.borderedProminent)
                    if !model.local && model.cached {
                        Button("打开本机副本") { model.local = true; Task { await model.load() } }
                    }
                }.padding(28)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(uiColor: .systemGroupedBackground))
        .navigationTitle(model.local ? "本机文稿" : "会话详情")
        .navigationBarTitleDisplayMode(.inline)
        .task { if model.detail == nil { await model.load() } }
        .onDisappear { player.close(); model.close() }
        .onChange(of: phase) { if $0 == .background { player.stop() } }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in
            player.stop()
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.mediaServicesWereResetNotification)) { _ in
            player.stop()
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) { event in
            if event.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue {
                player.stop()
            }
        }
        .sheet(item: $editing) { target in HistoryRevisionSheet(target: target, model: model) }
        .sheet(item: $model.sharing) { file in
            FileShareView(url: file.url).onDisappear { file.discard() }
        }
        .alert("移到回收站？", isPresented: $confirmTrash) {
            Button("取消", role: .cancel) {}
            Button("移到回收站", role: .destructive) {
                if let detail = model.detail { change(detail, .init(trashed: true), leave: true) }
            }
        } message: { Text("电脑上的录音和文稿可以从回收站恢复。本机副本将移除。") }
        .alert("移除本机文稿？", isPresented: $confirmRemove) {
            Button("取消", role: .cancel) {}
            Button("移除", role: .destructive) {
                Task {
                    await model.cache(keep: false)
                    if model.local && !model.cached { dismiss() }
                }
            }
        } message: { Text("电脑上的文稿和录音将保留。") }
        .alert("导出整段原录音？", isPresented: $confirmAudio) {
            Button("取消", role: .cancel) {}
            Button("下载并分享") { player.stop(); model.export(.wav) }
        } message: {
            Text("需要从电脑下载约 " + ByteCountFormatter.string(fromByteCount: Int64((model.detail?.item.audio_samples ?? 0) * 2 + 44),
                                                        countStyle: .file) + "，请保持页面打开。")
        }
    }

    private var busy: Bool { model.saving || model.progress != nil || model.loading }
    private func canPlay(_ item: HistoryItem) -> Bool {
        allowPlayback && !model.local && item.audio_samples > 0
    }

    private func shareMenu(_ detail: HistoryDetail) -> some View {
        Menu {
            Button { UIPasteboard.general.string = detail.transcript } label: {
                Label("复制全文", systemImage: "doc.on.doc")
            }.disabled(detail.transcript.isEmpty)
            Button { model.export(.txt) } label: {
                Label("分享文稿 TXT", systemImage: "doc.plaintext")
            }
            Button { model.export(.srt) } label: {
                Label("分享字幕 SRT", systemImage: "captions.bubble")
            }.disabled(detail.subtitles().isEmpty)
            if !model.local && detail.item.audio_samples > 0 {
                Button { confirmAudio = true } label: {
                    Label("导出原录音 WAV", systemImage: "waveform")
                }.disabled(detail.item.unfinished)
            }
        } label: { Label("分享与导出", systemImage: "square.and.arrow.up") }.disabled(busy)
    }

    private func actions(_ detail: HistoryDetail) -> some View {
        Menu {
            if model.local {
                Button { Task { await model.load(online: true) } } label: {
                    Label("查看电脑最新版", systemImage: "desktopcomputer")
                }
            } else {
                Button { player.stop(); Task { await model.load() } } label: {
                    Label("刷新会话", systemImage: "arrow.clockwise")
                }
                if detail.item.can_organize {
                    if detail.item.trashed {
                        Button { change(detail, .init(trashed: false), leave: true) } label: {
                            Label("恢复会话", systemImage: "arrow.uturn.backward")
                        }
                    } else {
                        Button { player.stop(); editing = .information(detail) } label: {
                            Label("修改标题和备注", systemImage: "square.and.pencil")
                        }
                        Button(role: .destructive) { confirmTrash = true } label: {
                            Label("移到回收站", systemImage: "trash")
                        }
                    }
                }
            }
            if model.cached {
                Button(role: .destructive) { confirmRemove = true } label: {
                    Label("移除本机文稿", systemImage: "iphone.slash")
                }
            } else if !detail.item.trashed && !detail.item.unfinished {
                Button { Task { await model.cache(keep: true) } } label: {
                    Label("保存本机文稿", systemImage: "arrow.down.circle")
                }
            }
        } label: { Label("更多操作", systemImage: "ellipsis.circle") }.disabled(busy)
    }

    private func change(_ detail: HistoryDetail, _ changes: HistoryChanges, leave: Bool = false) {
        player.stop()
        Task {
            do {
                try await model.update(detail.item, changes: changes)
                if leave { dismiss() }
            } catch { model.problem = error.localizedDescription }
        }
    }

    private func content(_ detail: HistoryDetail) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    header(detail)
                    if let error = model.problem ?? player.problem {
                        Label(error, systemImage: "exclamationmark.triangle")
                            .font(.footnote).foregroundStyle(.orange)
                            .onTapGesture { model.problem = nil; player.problem = nil }
                    }
                    controls(detail)
                    HistoryParagraphs(detail: detail, query: query, failedOnly: onlyFailed,
                                      canPlay: canPlay(detail.item), canEdit: !model.local && detail.item.can_edit &&
                                          !detail.item.trashed && !busy,
                                      player: player, editing: $editing)
                }
                .padding(16)
            }
            .refreshable { if !busy { player.stop(); await model.load() } }
            .searchable(text: $query, placement: .navigationBarDrawer, prompt: "在这节课内查找")
            .overlay(alignment: .bottomTrailing) {
                if player.playing, let segment = detail.segments.last(where: { $0.isVisible && $0.sample_start <= player.sample }) {
                    Button {
                        query = ""
                        onlyFailed = false
                        withAnimation { proxy.scrollTo(segment.id, anchor: .center) }
                    } label: {
                        Label("定位当前句", systemImage: "scope").font(.caption.weight(.medium)).padding(10)
                            .background(.regularMaterial, in: Capsule())
                    }.padding()
                }
            }
        }
    }

    private func header(_ detail: HistoryDetail) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(detail.item.title).font(.title2.bold()).textSelection(.enabled)
            Text(detail.item.date.formatted(.dateTime.year().month().day().hour().minute()) +
                 "　·　\(detail.item.duration)　·　\(detail.item.char_count) 字")
                .font(.caption).foregroundStyle(.secondary)
            if !detail.note.isEmpty { Text(detail.note).font(.subheadline).textSelection(.enabled) }
            if !model.local && !detail.item.can_organize && !detail.item.unfinished {
                Label("电脑以只读方式共享了这节课。", systemImage: "lock")
                    .foregroundStyle(.secondary).font(.footnote)
            }
            if model.local {
                Label("这是本机文稿副本，原声和最新修改保存在电脑上。", systemImage: "iphone")
                    .foregroundStyle(.secondary).font(.footnote)
            } else if detail.item.unfinished {
                Label("这节课尚未结束，仅显示电脑已收到的部分。", systemImage: "clock")
                    .foregroundStyle(.secondary).font(.footnote)
            } else if !allowPlayback {
                Text("当前转录结束后可以回听。").font(.footnote).foregroundStyle(.secondary)
            } else if detail.item.audio_samples == 0 {
                Text("原录音不可用，文稿仍可查看和导出。").font(.footnote).foregroundStyle(.secondary)
            }
            if !detail.warnings.isEmpty || detail.item.complete == false {
                Label(detail.warnings.isEmpty ? "有片段需要核对" : detail.warnings.joined(separator: "。"),
                      systemImage: "exclamationmark.triangle.fill")
                    .font(.footnote).foregroundStyle(.orange)
            }
        }.frame(maxWidth: .infinity, alignment: .leading).padding(18)
            .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18))
    }

    private func controls(_ detail: HistoryDetail) -> some View {
        HStack {
            Text(onlyFailed ? "待核对片段" : "课堂文稿").font(.headline)
            Spacer()
            if detail.segments.contains(where: \.failed) {
                Button(onlyFailed ? "显示全部" : "只看待核对") { onlyFailed.toggle() }
                    .font(.subheadline)
            }
        }.padding(.top, 4)
    }
}

private struct HistoryParagraphs: View {
    let detail: HistoryDetail
    let query: String
    let failedOnly: Bool
    let canPlay: Bool
    let canEdit: Bool
    @ObservedObject var player: HistoryPlayer
    @Binding var editing: RevisionTarget?

    var body: some View {
        let terms = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let rows = detail.segments.filter {
            $0.isVisible && (!failedOnly || $0.failed) &&
            (terms.isEmpty || $0.text.localizedCaseInsensitiveContains(terms))
        }
        if rows.isEmpty {
            Text(terms.isEmpty ? "这段录音还没有可显示的文字。" : "未找到匹配的片段。")
                .font(.subheadline).foregroundStyle(.secondary).frame(maxWidth: .infinity).padding(30)
        }
        ForEach(rows) { segment in
            let active = player.playing && player.sample >= segment.sample_start && player.sample < segment.sample_end
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    if canPlay && segment.sample_start < detail.item.audio_samples {
                        Button {
                            if active { player.stop() }
                            else { player.play(detail.item, from: segment.sample_start) }
                        } label: {
                            Label(segment.timestamp, systemImage: active ? "pause.circle.fill" : "play.circle")
                                .font(.subheadline.monospacedDigit()).frame(minHeight: 40)
                        }.accessibilityLabel((active ? "暂停 " : "回听 ") + segment.timestamp)
                    } else {
                        Text(segment.timestamp).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    if segment.failed {
                        Label("待核对", systemImage: "exclamationmark.circle").font(.caption).foregroundStyle(.orange)
                    }
                    if segment.edited { Text("已校订").font(.caption).foregroundStyle(.secondary) }
                    Spacer()
                    if canEdit {
                        Button {
                            player.stop()
                            editing = .segment(detail.item, segment)
                        } label: {
                            Image(systemName: "pencil").frame(width: 40, height: 40)
                        }.accessibilityLabel("校订 " + segment.timestamp)
                    }
                }
                if segment.text.isEmpty {
                    Text(segment.failed ? "未能听清，请回听原声。" : "这段文字已清空。")
                        .foregroundStyle(.secondary).font(.subheadline)
                } else {
                    Text(highlight(segment.text, terms)).lineSpacing(5).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, 16).padding(.top, 6).padding(.bottom, 15)
            .background(active ? Color.classroom.opacity(0.10) : Color(uiColor: .secondarySystemGroupedBackground),
                        in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(active ? Color.classroom : .clear))
            .id(segment.id)
        }
    }

    private func highlight(_ text: String, _ terms: String) -> AttributedString {
        var result = AttributedString(text)
        if !terms.isEmpty, let range = result.range(of: terms, options: .caseInsensitive) {
            result[range].backgroundColor = Color.yellow.opacity(0.42)
        }
        return result
    }
}

private struct HistoryRevisionSheet: View {
    let target: RevisionTarget
    @ObservedObject var model: DetailModel
    @Environment(\.dismiss) private var dismiss
    @State private var title = ""
    @State private var text = ""
    @State private var issue: String?
    @State private var confirmDiscard = false
    @FocusState private var focused: Bool

    init(target: RevisionTarget, model: DetailModel) {
        self.target = target
        self.model = model
        switch target {
        case .information(let detail):
            _title = State(initialValue: detail.item.title)
            _text = State(initialValue: detail.note)
        case .segment(_, let segment):
            _text = State(initialValue: segment.text)
        }
    }

    private var clean: String { title.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var changed: Bool {
        switch target {
        case .information(let d): return clean != d.item.title || text != d.note
        case .segment(_, let segment): return text != segment.text
        }
    }
    private var valid: Bool {
        switch target {
        case .information: return !clean.isEmpty && clean.unicodeScalars.count <= 80 && text.unicodeScalars.count <= 4000
        case .segment: return text.unicodeScalars.count <= 16000
        }
    }

    var body: some View {
        NavigationStack {
            Form {
                switch target {
                case .information:
                    Section("标题") { TextField("课程名称", text: $title).focused($focused) }
                    Section("备注") { TextEditor(text: $text).frame(minHeight: 140) }
                    Text("标题最多 80 字，备注最多 4,000 字。").font(.caption).foregroundStyle(.secondary)
                case .segment(_, let part):
                    Section {
                        TextEditor(text: $text).frame(minHeight: 180).focused($focused)
                    } header: { Text(part.timestamp + " – " + HistoryTime.clock(part.sample_end)) }
                    footer: {
                        Text("只修改这一段文字，录音和原来的完整性提示会保留。")
                    }
                }
                if !valid { Text("请检查标题和文字长度。").foregroundStyle(.red) }
                if let issue {
                    Text(issue).foregroundStyle(.red)
                    Button("复制当前修改") {
                        UIPasteboard.general.string = (title.isEmpty ? "" : title + "\n") + text
                    }
                }
            }
            .disabled(model.saving)
            .navigationTitle(titleForEditor)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") {
                        if changed { confirmDiscard = true } else { dismiss() }
                    }.disabled(model.saving)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(model.saving ? "保存中" : "保存") {
                        Task {
                            do {
                                switch target {
                                case .information(let detail):
                                    try await model.update(detail.item, changes: .init(title: clean, note: text))
                                case .segment(let item, let s):
                                    try await model.edit(item, segment: s.id, text: text)
                                }
                                dismiss()
                            } catch { issue = error.localizedDescription }
                        }
                    }.disabled(!valid || !changed || model.saving)
                }
            }
            .onAppear { focused = true }
            .interactiveDismissDisabled(changed || model.saving)
            .confirmationDialog("放弃未保存的修改？", isPresented: $confirmDiscard, titleVisibility: .visible) {
                Button("放弃修改", role: .destructive) { dismiss() }
                Button("继续编辑", role: .cancel) {}
            }
        }.tint(.classroom)
    }

    private var titleForEditor: String {
        if case .information = target { return "标题和备注" }
        return "校订文稿"
    }
}

private struct FileShareView: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }
    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
