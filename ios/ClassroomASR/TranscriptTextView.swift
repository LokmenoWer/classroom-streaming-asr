import SwiftUI

struct TranscriptTextView: View {
    let transcript: TranscriptBuffer
    @State private var following = true

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 0) {
                    (Text(transcript.stableText) + Text(transcript.liveText).foregroundColor(.secondary))
                        .font(.title3)
                        .lineSpacing(8)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 20)
                        .padding(.vertical, 16)
                    Color.clear.frame(height: 1).id("end")
                }
            }
            .simultaneousGesture(DragGesture(minimumDistance: 12).onChanged { value in
                if value.translation.height > 10 { following = false }
            })
            .safeAreaInset(edge: .bottom) {
                if !following {
                    Button {
                        following = true
                        proxy.scrollTo("end", anchor: .bottom)
                    } label: {
                        Label("回到最新", systemImage: "arrow.down")
                            .font(.subheadline.bold())
                    }
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .padding(.bottom, 6)
                }
            }
            .onChange(of: transcript) { _ in
                if following { proxy.scrollTo("end", anchor: .bottom) }
            }
        }
    }
}

struct TranscriptEditor: View {
    @Environment(\.dismiss) private var dismiss
    @State private var draft: String
    @State private var confirmDiscard = false
    let original: String
    let recording: Bool
    let commit: (String, String) -> Void

    init(original: String, recording: Bool, commit: @escaping (String, String) -> Void) {
        self.original = original
        self.recording = recording
        self.commit = commit
        _draft = State(initialValue: original)
    }

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading) {
                if recording {
                    Text("录音继续进行。新识别的文字会自动追加在本段之后。")
                        .font(.footnote).foregroundStyle(.secondary).padding(.horizontal)
                }
                TextEditor(text: $draft)
                    .font(.title3).lineSpacing(6)
                    .padding(.horizontal, 12)
                    .accessibilityLabel("编辑文稿")
                    .scrollDismissesKeyboard(.interactively)
            }
            .navigationTitle(recording ? "编辑已校正文字" : "编辑全文")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") {
                        if draft == original { dismiss() } else { confirmDiscard = true }
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { commit(original, draft); dismiss() }
                }
            }
            .interactiveDismissDisabled(draft != original)
            .confirmationDialog("放弃本次修改？", isPresented: $confirmDiscard) {
                Button("放弃修改", role: .destructive) { dismiss() }
            }
        }
    }
}
