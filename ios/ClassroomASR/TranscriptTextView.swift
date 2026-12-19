import SwiftUI

struct TranscriptReader: View {
    let value: TranscriptBuffer
    @State private var following = true

    var body: some View {
        ZStack(alignment: .bottom) {
            DocumentText(value: value, following: $following)
                .padding(.vertical, 8)
            if !following {
                Button { following = true } label: {
                    Label("回到最新", systemImage: "arrow.down")
                        .font(.subheadline.bold()).padding(.horizontal, 15).frame(height: 42)
                        .background(.regularMaterial, in: Capsule())
                }.padding(.bottom, 10)
            }
        }
    }
}

/// Keep the laid-out, corrected prefix in TextKit as the draft changes.
private struct DocumentText: UIViewRepresentable {
    let value: TranscriptBuffer
    @Binding var following: Bool

    func makeCoordinator() -> Coordinator { Coordinator(following: $following) }

    func makeUIView(context: Context) -> UITextView {
        let text = UITextView()
        text.delegate = context.coordinator
        text.backgroundColor = .clear
        text.isEditable = false
        text.isSelectable = true
        text.alwaysBounceVertical = true
        text.adjustsFontForContentSizeCategory = true
        text.textContainerInset = UIEdgeInsets(top: 16, left: 14, bottom: 22, right: 14)
        return text
    }

    func updateUIView(_ text: UITextView, context: Context) {
        let state = context.coordinator
        let font = UIFont.preferredFont(forTextStyle: .title3)
        let changed = state.value != value || state.font != font
        let jump = following && !state.wasFollowing
        state.wasFollowing = following
        guard changed || jump else { return }
        if changed {
            let paragraph = NSMutableParagraphStyle()
            paragraph.lineSpacing = 7
            func styled(_ body: String, color: UIColor) -> NSAttributedString {
                NSAttributedString(string: body, attributes: [.font: font, .foregroundColor: color, .paragraphStyle: paragraph])
            }
            let storage = text.textStorage
            let samePrefix = state.value.stableText == value.stableText && state.font == font
            let keep = samePrefix ? state.prefixLength : 0
            storage.beginEditing()
            storage.deleteCharacters(in: NSRange(location: keep, length: storage.length - keep))
            if !samePrefix { storage.append(styled(value.stableText, color: .label)) }
            state.prefixLength = storage.length
            storage.append(styled(value.liveText, color: .secondaryLabel))
            storage.endEditing()
            state.value = value
            state.font = font
        }
        guard following else { return }
        DispatchQueue.main.async { [weak text] in
            guard let text, !text.isDragging, !text.isDecelerating, text.selectedRange.length == 0 else { return }
            text.layoutIfNeeded()
            let bottom = text.contentSize.height - text.bounds.height + text.adjustedContentInset.bottom
            text.setContentOffset(CGPoint(x: 0, y: max(-text.adjustedContentInset.top, bottom)), animated: false)
        }
    }

    final class Coordinator: NSObject, UITextViewDelegate {
        var value = TranscriptBuffer()
        var prefixLength = 0
        var font: UIFont?
        var wasFollowing = true
        @Binding var following: Bool
        init(following: Binding<Bool>) { _following = following }

        func scrollViewWillBeginDragging(_ scrollView: UIScrollView) { following = false }
        func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) {
            if !decelerate { checkBottom(scrollView) }
        }
        func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) { checkBottom(scrollView) }
        private func checkBottom(_ view: UIScrollView) {
            if view.contentOffset.y + view.bounds.height >= view.contentSize.height - 12 { following = true }
        }
    }
}

struct EditSnapshot: Identifiable {
    let id = UUID()
    let original: String
    let duringRecording: Bool
}

struct EditorSheet: View {
    let snapshot: EditSnapshot
    let commit: (String, String) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var text: String
    @State private var discarding = false

    init(snapshot: EditSnapshot, commit: @escaping (String, String) -> Void) {
        self.snapshot = snapshot
        self.commit = commit
        _text = State(initialValue: snapshot.original)
    }

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading) {
                if snapshot.duringRecording {
                    Text("编辑期间新增的转录会自动接在后面。").font(.footnote).foregroundStyle(.secondary)
                }
                TextEditor(text: $text).font(.title3).lineSpacing(7).scrollDismissesKeyboard(.interactively)
                    .accessibilityLabel("编辑文稿")
            }.padding(.horizontal)
            .navigationTitle(snapshot.duringRecording ? "编辑已校正文字" : "编辑全文")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { if text == snapshot.original { dismiss() } else { discarding = true } }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { commit(snapshot.original, text); dismiss() }
                }
            }
            .interactiveDismissDisabled(text != snapshot.original)
            .confirmationDialog("放弃本次修改？", isPresented: $discarding) {
                Button("放弃修改", role: .destructive) { dismiss() }
            }
        }.tint(.classroom)
    }
}
