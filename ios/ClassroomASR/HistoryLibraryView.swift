import SwiftUI

private struct CatalogQuery: Hashable {
    let filter: HistoryFilter
    let text: String
}

private struct LibraryRoute: Hashable {
    let id: String
    let local: Bool
}

@MainActor
private final class CatalogModel: ObservableObject {
    let settings: ServerSettings
    let client: HistoryClient
    let scope: String?
    @Published var filter: HistoryFilter = .all
    @Published var query = ""
    @Published var rows: [HistoryItem] = []
    @Published var loading = false
    @Published var changing = false
    @Published var problem: String?
    @Published var total = 0
    @Published var skipped = 0
    @Published var cursor = ""
    @Published var paired = false
    private var generation = 0

    init() {
        let settings = ServerSettings()
        self.settings = settings
        client = HistoryClient(settings: settings)
        scope = HistoryArchive.scope(for: settings)
    }

    var request: CatalogQuery {
        CatalogQuery(filter: filter, text: String(query.trimmingCharacters(in: .whitespacesAndNewlines).prefix(128)))
    }

    func load(more: Bool = false, debounce: Bool = false) async {
        if more && (loading || cursor.isEmpty) { return }
        generation &+= 1
        let attempt = generation
        let search = request
        problem = nil
        loading = true
        if !more {
            rows = []
            cursor = ""
            skipped = 0
            total = 0
        }
        defer { if generation == attempt { loading = false } }
        do {
            if debounce && !search.text.isEmpty { try await Task.sleep(nanoseconds: 300_000_000) }
            let page: HistoryPage
            guard let scope else { throw HistoryFailure.settings }
            if search.filter == .local {
                page = try await HistoryArchive.shared.list(scope: scope, query: search.text)
            } else {
                page = try await client.list(query: search.text, filter: search.filter, cursor: more ? cursor : "")
            }
            guard !Task.isCancelled, generation == attempt, search == request else { return }
            let existing = Set(rows.map(\.id))
            rows.append(contentsOf: page.items.filter { !existing.contains($0.id) })
            total = page.total
            skipped = page.skipped
            paired = page.paired
            cursor = page.next_cursor
        } catch {
            guard !Task.isCancelled, generation == attempt, search == request else { return }
            problem = error.localizedDescription
        }
    }

    func change(_ item: HistoryItem, _ changes: HistoryChanges?) async {
        guard !changing, let scope else { return }
        changing = true
        defer { changing = false }
        do {
            if let changes {
                let detail = try await client.update(item, changes: changes)
                if await HistoryArchive.shared.contains(item.id, scope: scope) {
                    try await HistoryArchive.shared.store(detail, scope: scope)
                }
            } else {
                try await HistoryArchive.shared.remove(item.id, scope: scope)
            }
            await load()
        } catch {
            problem = error.localizedDescription
        }
    }
}

struct HistoryLibraryView: View {
    @Environment(\.dismiss) private var dismiss
    @StateObject private var model = CatalogModel()
    @State private var removal: HistoryItem?
    let allowPlayback: Bool
    let onRead: (HistoryDetail) -> Void

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                filters
                Divider()
                if model.rows.isEmpty {
                    empty
                } else {
                    results
                }
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle("历史会话")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $model.query, placement: .navigationBarDrawer(displayMode: .always),
                        prompt: "搜索标题、备注或文稿")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("完成") { dismiss() }
                }
                ToolbarItem(placement: .primaryAction) {
                    Button { Task { await model.load() } } label: {
                        Label("刷新", systemImage: "arrow.clockwise")
                    }.disabled(model.loading || model.changing)
                }
            }
            .task(id: model.request) { await model.load(debounce: true) }
            .navigationDestination(for: LibraryRoute.self) { route in
                HistoryDetailView(id: route.id, local: route.local, settings: model.settings,
                                  allowPlayback: allowPlayback, onRead: onRead)
            }
            .confirmationDialog(local ? "移除本机文稿？电脑上的文稿和录音会保留。" : "将这节课移到回收站？可随时恢复电脑上的文稿和录音。本机文稿副本将移除。",
                                isPresented: Binding(get: { removal != nil }, set: { if !$0 { removal = nil } }),
                                titleVisibility: .visible, presenting: removal) { item in
                Button(local ? "移除本机文稿" : "移到回收站", role: .destructive) {
                    let changes: HistoryChanges? = local ? nil : .init(trashed: true)
                    Task { await model.change(item, changes) }
                }
                Button("取消", role: .cancel) {}
            }
        }
        .tint(.classroom)
        .onDisappear { Task { await model.client.close() } }
    }

    private var local: Bool { model.filter == .local }

    private var filters: some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach([HistoryFilter.all, .starred, .incomplete, .local, .unfinished, .trash]) { filter in
                        let active = filter == model.filter
                        Button { model.filter = filter } label: {
                            Label(filter.title, systemImage: filter.icon)
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(active ? .white : Color.primary)
                                .padding(.horizontal, 14).padding(.vertical, 9)
                                .background(active ? Color.classroom : Color(uiColor: .secondarySystemGroupedBackground),
                                            in: Capsule())
                                .frame(minHeight: 44)
                        }
                        .id(filter)
                        .accessibilityIdentifier("history.filter." + filter.rawValue)
                        .accessibilityAddTraits(active ? .isSelected : [])
                        .disabled(model.changing)
                    }
                }.padding(.horizontal, 16)
            }
            .padding(.vertical, 7)
            .onChange(of: model.filter) { selected in
                withAnimation { proxy.scrollTo(selected, anchor: .center) }
            }
        }
    }

    private var scopeText: String {
        if local { return "本机副本 · 可离线阅读" }
        if model.filter == .trash { return "可恢复 · 原文件仍在电脑上" }
        if model.filter == .unfinished { return "仅显示电脑已收到的内容" }
        return model.paired ? "已配对的 Mac" : "电脑文稿"
    }

    private var results: some View {
        List {
            if model.skipped > 0 || model.problem != nil {
                Label(model.problem ?? "另有 \(model.skipped) 份记录暂时无法读取。", systemImage: "exclamationmark.triangle")
                    .font(.footnote).foregroundStyle(.orange)
            }
            Section {
                ForEach(model.rows) { row in
                    NavigationLink(value: LibraryRoute(id: row.id, local: local)) {
                        HistoryRow(item: row, local: local)
                    }.disabled(model.changing)
                        .accessibilityIdentifier("history.row." + row.id)
                        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                            if row.trashed {
                                Button {
                                    Task { await model.change(row, .init(trashed: false)) }
                                } label: { Label("恢复", systemImage: "arrow.uturn.backward") }.tint(.classroom)
                            } else if row.can_organize || local {
                                Button(role: .destructive) { removal = row } label: {
                                    Label(local ? "移除" : "回收站", systemImage: "trash")
                                }
                            }
                        }
                        .swipeActions(edge: .leading, allowsFullSwipe: false) {
                            if !local && row.can_organize && !row.trashed {
                                Button {
                                    Task { await model.change(row, .init(starred: !row.starred)) }
                                } label: {
                                    Label(row.starred ? "取消星标" : "星标", systemImage: row.starred ? "star.slash" : "star")
                                }.tint(.orange)
                            }
                        }
                }
                if !model.cursor.isEmpty {
                    Button {
                        Task { await model.load(more: true) }
                    } label: {
                        HStack { Spacer(); if model.loading { ProgressView() } else { Text("加载更多") }; Spacer() }
                    }.disabled(model.loading)
                }
            } header: {
                HStack {
                    Text(scopeText)
                    Spacer()
                    if model.changing { ProgressView().controlSize(.small) }
                    Text("共 \(model.total) 份")
                }.textCase(nil)
            }
        }
        .listStyle(.insetGrouped)
        .refreshable { await model.load() }
    }

    private var emptyMessage: String {
        if !model.query.isEmpty { return "没有找到匹配的课程" }
        switch model.filter {
        case .local: return "还没有本机文稿"
        case .starred: return "还没有星标课程"
        case .incomplete: return "没有待核对的会话"
        case .unfinished: return "没有未结束的会话"
        case .trash: return "回收站是空的"
        case .all: return "还没有保存的课程"
        }
    }

    private var emptyHelp: String {
        if model.skipped > 0 { return "有 \(model.skipped) 份记录暂时无法读取，请在电脑上检查原文件。" }
        if !model.query.isEmpty { return "换一个关键词，或清除搜索条件。" }
        switch model.filter {
        case .local: return "新录音保存后会自动保留本机文稿。也可以从历史会话中选择“保存本机文稿”。"
        case .starred: return "向右滑动一节课，或在详情中点星标。"
        case .incomplete: return "这里会列出存在中断、校正失败等提示的已保存课程。"
        case .unfinished: return "尚未保存的课程可在这里查看电脑收到的部分。"
        case .trash: return "移入回收站的课程可以在这里恢复。"
        case .all: return model.paired ? "没有可查看的课程。请在 Mac 上检查历史会话共享范围。" : "转录结束并保存后，可以在这里回看文稿和录音。"
        }
    }

    @ViewBuilder private var empty: some View {
        if model.loading {
            ProgressView(local ? "正在读取本机文稿" : "正在连接电脑")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ScrollView {
                VStack(spacing: 14) {
                    Image(systemName: model.problem == nil ? model.filter.icon : "wifi.exclamationmark")
                        .font(.system(size: 46, weight: .light)).foregroundStyle(Color.classroom)
                    Text(model.problem == nil ? emptyMessage : "暂时无法读取会话").font(.headline)
                    Text(model.problem ?? emptyHelp).foregroundStyle(.secondary).font(.subheadline)
                    if model.problem != nil {
                        Button("重试") { Task { await model.load() } }.buttonStyle(.borderedProminent)
                        if !local && model.scope != nil {
                            Button("查看本机文稿") { model.query = ""; model.filter = .local }
                        }
                    } else if !model.query.isEmpty {
                        Button("清除搜索") { model.query = "" }
                    }
                }.multilineTextAlignment(.center).frame(maxWidth: .infinity).padding(35).padding(.top, 55)
            }.refreshable { await model.load() }
        }
    }
}

private struct HistoryRow: View {
    let item: HistoryItem
    let local: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 5) {
                if item.starred { Image(systemName: "star.fill").font(.caption).foregroundStyle(.orange) }
                Text(item.title).font(.headline).lineLimit(2)
            }
            if !item.preview.isEmpty {
                Text(item.preview).font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) { metadata }
                VStack(alignment: .leading) { metadata }
            }.font(.caption).foregroundStyle(.secondary)
        }.padding(.vertical, 6).accessibilityElement(children: .combine)
    }

    @ViewBuilder private var metadata: some View {
        Text(item.date.formatted(.dateTime.month().day().hour().minute()))
        Label(item.duration, systemImage: "waveform").monospacedDigit()
        if item.complete == false {
            Label("待核对", systemImage: "exclamationmark.circle").foregroundStyle(.orange)
        } else if item.unfinished || item.state == "legacy" {
            Text(item.status)
        } else {
            Text("\(item.char_count) 字")
        }
        if local {
            Image(systemName: "iphone").accessibilityLabel("本机文稿")
        } else if !item.can_organize && !item.unfinished {
            Text("只读")
        }
    }
}
