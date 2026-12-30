import SwiftUI

struct TranscriptReader: View {
    let value: TranscriptBuffer
    @State private var following = true
    @State private var jumpID = 0

    var body: some View {
        ZStack(alignment: .bottom) {
            DocumentText(value: value, following: $following, jumpID: jumpID)
                .padding(.vertical, 8)
            if !following {
                Button {
                    following = true
                    jumpID += 1
                } label: {
                    Label("回到最新", systemImage: "arrow.down")
                        .font(.subheadline.bold()).padding(.horizontal, 15).frame(height: 42)
                        .background(.regularMaterial, in: Capsule())
                }.padding(.bottom, 10)
            }
        }
    }
}

/// The server can return a whole lecture as one paragraph. In that case
/// TextKit 2 repeatedly lays out a very large fragment while scrolling.
/// Use noncontiguous line layout without inserting breaks into the transcript.
@MainActor
func makeTranscriptTextView() -> UITextView {
    let text = UITextView(usingTextLayoutManager: false)
    text.layoutManager.allowsNonContiguousLayout = true
    text.adjustsFontForContentSizeCategory = true
    text.alwaysBounceVertical = true
    return text
}

/// Updates only the diverging suffix of the document. All ranges used by NSTextStorage
/// are UTF-16 offsets. The recording model continues to accept every packet.
struct DocumentText: UIViewRepresentable {
    let value: TranscriptBuffer
    @Binding var following: Bool
    let jumpID: Int

    func makeCoordinator() -> Coordinator { Coordinator(following: $following) }

    func makeUIView(context: Context) -> UITextView {
        let text = makeTranscriptTextView()
        text.delegate = context.coordinator
        text.backgroundColor = .clear
        text.isEditable = false
        text.isSelectable = true
        text.textContainerInset = UIEdgeInsets(top: 16, left: 14, bottom: 22, right: 14)
        return text
    }

    func updateUIView(_ text: UITextView, context: Context) {
        context.coordinator.update(text, value: value, font: .preferredFont(forTextStyle: .title3),
                                   follow: following, jumpID: jumpID)
    }

    @MainActor
    final class Coordinator: NSObject, UITextViewDelegate {
        private var rendered = TranscriptBuffer()
        private var currentFont: UIFont?
        private var pending: (TranscriptBuffer, UIFont)?
        private var checkingScrollEnd = false
        private var scrolling = false
        private var followsTail = true
        private var scrollScheduled = false
        private var lastJumpID = 0
        private let following: Binding<Bool>

        init(following: Binding<Bool>) { self.following = following }

        // Read the current SwiftUI value from updateUIView. The binding
        // captured when making the coordinator is only for delegate writes.
        func update(_ text: UITextView, value: TranscriptBuffer, font: UIFont, follow: Bool, jumpID: Int = 0) {
            let jump = jumpID != lastJumpID
            lastJumpID = jumpID
            if scrolling && !jump {
                // A snapshot contains the complete corrected text and latest
                // draft. Replaying intermediate drafts would only cause reflow.
                pending = (value, font)
                checkScrollEnd(text)
                return
            }
            if jump {
                // An explicit jump can interrupt momentum scrolling or active selection.
                scrolling = false
                pending = nil
                if text.selectedRange.length > 0 {
                    text.selectedRange = NSRange(location: text.textStorage.length, length: 0)
                }
                if text.isDecelerating { text.setContentOffset(text.contentOffset, animated: false) }
            }
            followsTail = jump || follow
            let changed = value != rendered || currentFont != font
            guard changed || jump else { return }
            if changed {
                let storage = text.textStorage
                let paragraph = NSMutableParagraphStyle()
                paragraph.lineSpacing = 7

                func styled(_ run: StyledRun) -> NSAttributedString {
                    var attrs: [NSAttributedString.Key: Any] = [
                        .font: font,
                        .foregroundColor: run.isDraftLike ? UIColor.secondaryLabel : UIColor.label,
                        .paragraphStyle: paragraph
                    ]
                    if run.isUncertain && !run.isDraftLike && !run.isBreak {
                        attrs[.underlineStyle] = NSUnderlineStyle.single.rawValue
                        attrs[.underlineColor] = UIColor.systemOrange.withAlphaComponent(0.55)
                    }
                    return NSAttributedString(string: run.text, attributes: attrs)
                }

                let keepUTF16: Int
                let insertedRuns: [StyledRun]
                if currentFont == font {
                    let patch = value.textPatch(after: rendered)
                    keepUTF16 = patch.keepUTF16
                    insertedRuns = patch.insertedRuns
                } else {
                    keepUTF16 = 0
                    insertedRuns = value.styledRuns
                }

                let patchAttr = NSMutableAttributedString()
                for run in insertedRuns {
                    patchAttr.append(styled(run))
                }
                let safeKeep = min(keepUTF16, storage.length)
                storage.replaceCharacters(in: NSRange(location: safeKeep, length: storage.length - safeKeep),
                                          with: patchAttr)
                rendered = value
                currentFont = font
            }
            if followsTail { scrollToEnd(text) }
        }

        private func scrollToEnd(_ text: UITextView) {
            guard !scrollScheduled else { return }
            scrollScheduled = true
            DispatchQueue.main.async { [weak self, weak text] in
                guard let self else { return }
                self.scrollScheduled = false
                guard let text, self.followsTail, !self.scrolling, !text.isTracking,
                      !text.isDecelerating, text.selectedRange.length == 0 else { return }
                text.layoutIfNeeded()
                let y = max(-text.adjustedContentInset.top,
                            text.contentSize.height - text.bounds.height + text.adjustedContentInset.bottom)
                if abs(text.contentOffset.y - y) > 0.5 {
                    text.setContentOffset(CGPoint(x: 0, y: y), animated: false)
                }
            }
        }

        func scrollViewWillBeginDragging(_ scrollView: UIScrollView) {
            scrolling = true
            followsTail = false
            following.wrappedValue = false
        }

        func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) {
            if !decelerate { finishScrolling(scrollView) }
        }

        func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) { finishScrolling(scrollView) }

        // An interrupted gesture may never deliver its final delegate callback.
        // Don't let one missing callback suppress every subsequent live draft.
        private func checkScrollEnd(_ text: UITextView) {
            guard !checkingScrollEnd else { return }
            checkingScrollEnd = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self, weak text] in
                guard let self else { return }
                self.checkingScrollEnd = false
                guard let text, self.scrolling, self.pending != nil else { return }
                if text.isTracking || text.isDragging || text.isDecelerating {
                    self.checkScrollEnd(text)
                } else {
                    self.finishScrolling(text)
                }
            }
        }

        func textViewDidChangeSelection(_ textView: UITextView) {
            if textView.selectedRange.length > 0 && followsTail {
                followsTail = false
                following.wrappedValue = false
            }
        }

        func scrollViewShouldScrollToTop(_ scrollView: UIScrollView) -> Bool {
            scrolling = false
            followsTail = false
            following.wrappedValue = false
            if let text = scrollView as? UITextView, let (value, font) = pending {
                pending = nil
                update(text, value: value, font: font, follow: false, jumpID: lastJumpID)
            }
            return true
        }

        private func finishScrolling(_ view: UIScrollView) {
            guard scrolling, let text = view as? UITextView else { return }
            scrolling = false
            // Test against the old bottom, before adding any queued text.
            let atEnd = view.contentOffset.y + view.bounds.height - view.adjustedContentInset.bottom >= view.contentSize.height - 12
            if atEnd { following.wrappedValue = true }
            if let (value, font) = pending {
                pending = nil
                update(text, value: value, font: font, follow: atEnd, jumpID: lastJumpID)
            }
        }
    }
}

struct EditSnapshot: Identifiable {
    let id = UUID()
    let baseDocVersion: Int
    let original: String
    let duringRecording: Bool
}

/// Each sheet owns a single editable snapshot. SwiftUI refreshes from the
/// recording must never assign text back over a cursor or marked composition.
struct TranscriptEditor: UIViewRepresentable {
    @Binding var text: String

    func makeCoordinator() -> Coordinator { Coordinator(text: $text) }

    func makeUIView(context: Context) -> UITextView {
        context.coordinator.makeEditor()
    }

    func updateUIView(_ view: UITextView, context: Context) {
        // The editor is the only writer until the user taps Done.
    }

    @MainActor
    final class Coordinator: NSObject, UITextViewDelegate {
        @Binding private var text: String
        init(text: Binding<String>) { _text = text }

        func makeEditor() -> UITextView {
            let view = makeTranscriptTextView()
            let paragraph = NSMutableParagraphStyle()
            paragraph.lineSpacing = 7
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.preferredFont(forTextStyle: .title3),
                .foregroundColor: UIColor.label,
                .paragraphStyle: paragraph
            ]
            view.attributedText = NSAttributedString(string: text, attributes: attributes)
            view.typingAttributes = attributes
            view.keyboardDismissMode = .interactive
            view.accessibilityLabel = "编辑文稿"
            view.delegate = self
            return view
        }

        func textViewDidChange(_ textView: UITextView) {
            text = textView.text
        }
    }
}

struct EditorSheet: View {
    let snapshot: EditSnapshot
    let commit: (Int, String, String) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var text: String
    @State private var discarding = false

    init(snapshot: EditSnapshot, commit: @escaping (Int, String, String) -> Void) {
        self.snapshot = snapshot
        self.commit = commit
        _text = State(initialValue: snapshot.original)
    }

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading) {
                if snapshot.duringRecording {
                    Text("编辑会自动生成最小差异并同步，新增转录不会覆盖你的修改。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                TranscriptEditor(text: $text)
            }.padding(.horizontal)
            .navigationTitle("编辑文稿")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { if text == snapshot.original { dismiss() } else { discarding = true } }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") {
                        commit(snapshot.baseDocVersion, snapshot.original, text)
                        dismiss()
                    }
                }
            }
            .interactiveDismissDisabled(text != snapshot.original)
            .confirmationDialog("放弃本次修改？", isPresented: $discarding) {
                Button("放弃修改", role: .destructive) { dismiss() }
            }
        }.tint(.classroom)
    }
}
