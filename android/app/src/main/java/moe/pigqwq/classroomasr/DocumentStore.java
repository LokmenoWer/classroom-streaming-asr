package moe.pigqwq.classroomasr;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Pure-Java mirror of the server's versioned DocSegment document plus pending
 * local edits overlay. Enforces atomic acked_edit_ids removal inside the same
 * synchronized state transition that applies doc_patch / doc_snapshot / ready /
 * paused / done messages.
 */
public final class DocumentStore {

    public enum PatchResult {
        APPLIED,
        STALE_IGNORED,
        NEEDS_RESYNC
    }

    public static final class DocSegment {
        public final String id;
        public final String text;
        public final String state;
        public final String kind;
        public final long sampleStart;
        public final long sampleEnd;
        public final int asrVersion;
        public final boolean uncertain;

        public DocSegment(String id, String text, String state, String kind,
                          long sampleStart, long sampleEnd, int asrVersion, boolean uncertain) {
            this.id = id == null ? "" : id;
            this.text = text == null ? "" : text;
            this.state = state == null ? "draft" : state;
            this.kind = kind == null ? "speech" : kind;
            this.sampleStart = sampleStart;
            this.sampleEnd = sampleEnd;
            this.asrVersion = asrVersion;
            this.uncertain = uncertain;
        }

        public boolean isBreak() {
            return "break".equals(kind);
        }

        public boolean isFinalized() {
            return "finalized".equals(state);
        }

        public JSONObject toJson() throws JSONException {
            return new JSONObject()
                    .put("id", id)
                    .put("text", text)
                    .put("state", state)
                    .put("kind", kind)
                    .put("sample_start", sampleStart)
                    .put("sample_end", sampleEnd)
                    .put("asr_version", asrVersion)
                    .put("uncertain", uncertain);
        }

        public static DocSegment fromJson(JSONObject obj) {
            return new DocSegment(
                    obj.optString("id", ""),
                    obj.optString("text", ""),
                    obj.optString("state", "draft"),
                    obj.optString("kind", "speech"),
                    obj.optLong("sample_start", 0L),
                    obj.optLong("sample_end", 0L),
                    obj.optInt("asr_version", 0),
                    obj.optBoolean("uncertain", false)
            );
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof DocSegment)) return false;
            DocSegment that = (DocSegment) o;
            return sampleStart == that.sampleStart
                    && sampleEnd == that.sampleEnd
                    && asrVersion == that.asrVersion
                    && uncertain == that.uncertain
                    && Objects.equals(id, that.id)
                    && Objects.equals(text, that.text)
                    && Objects.equals(state, that.state)
                    && Objects.equals(kind, that.kind);
        }

        @Override
        public int hashCode() {
            return Objects.hash(id, text, state, kind, sampleStart, sampleEnd, asrVersion, uncertain);
        }
    }

    public static final class PendingEdit {
        public final String editId;
        public final int baseVersion;
        public final List<DiffEngine.EditOp> ops;

        public PendingEdit(String editId, int baseVersion, List<DiffEngine.EditOp> ops) {
            this.editId = editId;
            this.baseVersion = baseVersion;
            this.ops = Collections.unmodifiableList(new ArrayList<>(ops));
        }

        public String toJson(String lectureId) throws JSONException {
            return ProtocolCodec.encodeEdit(lectureId, editId, baseVersion, ops);
        }
    }

    private final List<DocSegment> segments = new ArrayList<>();
    private List<DocSegment> cachedSegments;
    private final LinkedHashMap<String, PendingEdit> pendingEdits = new LinkedHashMap<>();
    private List<PendingEdit> cachedPendingEdits;
    private final Set<String> deferredEditIds = new LinkedHashSet<>();
    private final Set<String> appliedEditIds = new LinkedHashSet<>();

    private int docVersion;
    private long ackedAudioSamples;
    private long recognizedSamples;
    private boolean needsResync;
    private final Set<String> conflictedEditIds = new LinkedHashSet<>();
    private String cachedBaseText = "";
    private String cachedDisplayedText = "";

    public synchronized void reset() {
        segments.clear();
        cachedSegments = null;
        pendingEdits.clear();
        cachedPendingEdits = null;
        deferredEditIds.clear();
        appliedEditIds.clear();
        docVersion = 0;
        ackedAudioSamples = 0;
        recognizedSamples = 0;
        needsResync = false;
        conflictedEditIds.clear();
        cachedBaseText = "";
        cachedDisplayedText = "";
    }

    synchronized boolean refreshSaved(int version, List<DocSegment> saved) {
        if (version <= docVersion || !pendingEdits.isEmpty()) return false;
        segments.clear();
        segments.addAll(saved);
        cachedSegments = null;
        docVersion = version;
        cachedDisplayedText = cachedBaseText = joinSegmentsLocked();
        return true;
    }

    public synchronized PendingEdit enqueueLocalEdit(String editId, String newDisplayedText) {
        return enqueueLocalEdit(editId, docVersion, cachedDisplayedText, newDisplayedText);
    }

    /**
     * Computes a minimal EditOp against an explicit pre-composition/pre-edit
     * screen snapshot (baseVersion, baseText) and overlays it onto the latest
     * confirmed server text so concurrent server expansion is never deleted.
     */
    public synchronized PendingEdit enqueueLocalEdit(String editId, int baseVersion,
                                                     String baseText, String editedText) {
        String safeBase = baseText == null ? "" : baseText;
        String safeNew = editedText == null ? "" : editedText;
        List<DiffEngine.EditOp> ops = DiffEngine.diff(safeBase, safeNew);
        if (ops.isEmpty()) {
            return null;
        }
        PendingEdit edit = new PendingEdit(editId, baseVersion, ops);
        if (!enqueueEditLocked(edit)) {
            return null;
        }
        if (cachedDisplayedText.equals(safeBase)) {
            cachedDisplayedText = safeNew;
        } else {
            // Only the latest edit needs to be mapped onto the already-overlaid text.
            overlayEditLocked(edit);
        }
        return edit;
    }

    public synchronized void enqueueEdit(PendingEdit edit) {
        if (edit == null || edit.ops.isEmpty()) {
            return;
        }
        if (enqueueEditLocked(edit)) {
            overlayEditLocked(edit);
        }
    }

    private boolean enqueueEditLocked(PendingEdit edit) {
        if (appliedEditIds.contains(edit.editId) || pendingEdits.containsKey(edit.editId)) {
            return false;
        }
        pendingEdits.put(edit.editId, edit);
        cachedPendingEdits = null;
        return true;
    }

    /**
     * Atomically applies a `ready` message (snapshot + applied_edit_ids + audio watermarks).
     */
    public synchronized void applyReady(ProtocolCodec.ServerMessage msg) {
        applySnapshot(msg);
    }

    /**
     * Atomically applies a full snapshot (`doc_snapshot`, `paused`, `done`).
     */
    public synchronized void applySnapshot(ProtocolCodec.ServerMessage msg) {
        updateWatermarksLocked(msg.ackedAudioSamples, msg.recognizedSamples);
        boolean changed = msg.hasSnapshot && msg.docVersion >= docVersion;
        if (changed) {
            segments.clear();
            segments.addAll(msg.segments);
            cachedSegments = null;
            docVersion = msg.docVersion;
            needsResync = false;
            cachedBaseText = segments.isEmpty() ? msg.transcript : joinSegmentsLocked();
        } else if (msg.docVersion > docVersion) {
            needsResync = true;
        }
        boolean removed = removeAckedEditsLocked(msg.ackedEditIds);
        removed |= removeAckedEditsLocked(msg.appliedEditIds);
        if (changed || removed) {
            recomputeDisplayedTextLocked();
        }
    }

    /**
     * Atomically applies an incremental `doc_patch` with version-gap detection
     * and atomic removal of `acked_edit_ids`.
     */
    public synchronized PatchResult applyPatch(ProtocolCodec.ServerMessage msg) {
        updateWatermarksLocked(msg.ackedAudioSamples, msg.recognizedSamples);

        if (msg.baseVersion > docVersion) {
            needsResync = true;
            return PatchResult.NEEDS_RESYNC;
        }
        if (msg.docVersion <= docVersion) {
            // Stale or duplicate patch; still process any acked edit IDs safely.
            boolean removed = removeAckedEditsLocked(msg.ackedEditIds);
            if (removed) {
                recomputeDisplayedTextLocked();
            }
            return PatchResult.STALE_IGNORED;
        }
        if (msg.baseVersion < docVersion) {
            // Partial overlap with an unseen intermediate version; request full snapshot.
            needsResync = true;
            return PatchResult.NEEDS_RESYNC;
        }

        int from = msg.replaceFromIndex;
        int deleteCount = msg.replaceDeleteCount;
        if (from < 0 || deleteCount < 0 || from > segments.size() || deleteCount > segments.size() - from
                || (segments.isEmpty() && !cachedBaseText.isEmpty())) {
            needsResync = true;
            return PatchResult.NEEDS_RESYNC;
        }

        boolean textChanged = deleteCount != msg.segments.size();
        for (int i = 0; !textChanged && i < deleteCount; i++) {
            textChanged = !segments.get(from + i).text.equals(msg.segments.get(i).text);
        }
        if (deleteCount > 0) {
            segments.subList(from, from + deleteCount).clear();
        }
        if (!msg.segments.isEmpty()) {
            segments.addAll(from, msg.segments);
        }
        cachedSegments = null;
        docVersion = msg.docVersion;
        needsResync = false;
        boolean removed = removeAckedEditsLocked(msg.ackedEditIds);
        if (textChanged) {
            cachedBaseText = joinSegmentsLocked();
        }
        if (textChanged || removed) {
            recomputeDisplayedTextLocked();
        }
        return PatchResult.APPLIED;
    }

    /**
     * Handles `edit_ack`.
     * - "applied" / "duplicate": terminal, remove from pendingEdits and deferredEditIds.
     * - "conflict_kept_user" / "conflict": terminal, remove from pendingEdits and
     *   deferredEditIds, and record conflict state so the UI can warn the user.
     * - "deferred": keep in pendingEdits and record in deferredEditIds so normal
     *   save does not deadlock forever waiting for it.
     * - "persist_failed": keep in pendingEdits (remove from deferredEditIds) so it retries.
     */
    public synchronized void applyEditAck(ProtocolCodec.ServerMessage msg) {
        if (msg.editId == null || msg.editId.isEmpty()) {
            return;
        }
        String status = msg.status;
        boolean conflict = "conflict_kept_user".equals(status) || "conflict".equals(status);
        if (conflict || "applied".equals(status) || "duplicate".equals(status)) {
            if (conflict) {
                // A doc_patch may acknowledge this ID before the conflict status arrives.
                conflictedEditIds.add(msg.editId);
            }
            if (removeSingleAckedEditLocked(msg.editId)) {
                recomputeDisplayedTextLocked();
            }
        } else if ("deferred".equals(status)) {
            if (pendingEdits.containsKey(msg.editId)) {
                deferredEditIds.add(msg.editId);
            }
        } else if ("persist_failed".equals(status)) {
            deferredEditIds.remove(msg.editId);
        }
    }

    public synchronized void updateAudioProgress(long ackedSamples, long recognizedSamples) {
        updateWatermarksLocked(ackedSamples, recognizedSamples);
    }

    public synchronized int getDocVersion() {
        return docVersion;
    }

    public synchronized long getAckedAudioSamples() {
        return ackedAudioSamples;
    }

    public synchronized long getRecognizedSamples() {
        return recognizedSamples;
    }

    public synchronized boolean needsResync() {
        return needsResync;
    }

    public synchronized String getBaseText() {
        return cachedBaseText;
    }

    public synchronized String getDisplayedText() {
        return cachedDisplayedText;
    }

    public synchronized List<DocSegment> getSegments() {
        // Audio/progress snapshots share the immutable list until a document mutation.
        if (cachedSegments == null) {
            cachedSegments = Collections.unmodifiableList(new ArrayList<>(segments));
        }
        return cachedSegments;
    }

    public synchronized List<PendingEdit> getPendingEdits() {
        if (pendingEdits.isEmpty()) {
            return Collections.emptyList();
        }
        if (cachedPendingEdits == null) {
            cachedPendingEdits = Collections.unmodifiableList(new ArrayList<>(pendingEdits.values()));
        }
        return cachedPendingEdits;
    }

    public synchronized int getPendingEditCount() {
        return pendingEdits.size();
    }

    public synchronized boolean hasPendingEdits() {
        return !pendingEdits.isEmpty();
    }

    public synchronized boolean areAllPendingEditsDeferred() {
        // Only pending edits can enter deferredEditIds; every removal updates both.
        return !pendingEdits.isEmpty() && deferredEditIds.size() == pendingEdits.size();
    }

    public synchronized boolean hasEditConflict() {
        return !conflictedEditIds.isEmpty();
    }

    public synchronized int getEditConflictCount() {
        return conflictedEditIds.size();
    }

    public synchronized Set<String> getDeferredEditIds() {
        return Collections.unmodifiableSet(new LinkedHashSet<>(deferredEditIds));
    }

    public synchronized boolean isEditApplied(String editId) {
        return appliedEditIds.contains(editId);
    }

    private void updateWatermarksLocked(long acked, long recognized) {
        if (acked >= 0 && acked > ackedAudioSamples) {
            ackedAudioSamples = acked;
        }
        if (recognized >= 0 && recognized > recognizedSamples) {
            recognizedSamples = recognized;
        }
    }

    private boolean removeAckedEditsLocked(List<String> editIds) {
        if (editIds == null || editIds.isEmpty()) {
            return false;
        }
        boolean removedAny = false;
        for (String id : editIds) {
            if (removeSingleAckedEditLocked(id)) {
                removedAny = true;
            }
        }
        return removedAny;
    }

    private boolean removeSingleAckedEditLocked(String editId) {
        if (editId == null || editId.isEmpty()) {
            return false;
        }
        appliedEditIds.add(editId);
        deferredEditIds.remove(editId);
        if (pendingEdits.remove(editId) == null) {
            return false;
        }
        cachedPendingEdits = null;
        return true;
    }

    private String joinSegmentsLocked() {
        StringBuilder sb = new StringBuilder(cachedBaseText.length() + 64);
        for (DocSegment seg : segments) {
            sb.append(seg.text);
        }
        return sb.toString();
    }

    private void recomputeDisplayedTextLocked() {
        cachedDisplayedText = cachedBaseText;
        for (PendingEdit edit : pendingEdits.values()) {
            overlayEditLocked(edit);
        }
    }

    private void overlayEditLocked(PendingEdit edit) {
        for (DiffEngine.EditOp op : edit.ops) {
            cachedDisplayedText = overlayOp(cachedDisplayedText, op);
        }
    }

    /**
     * Resolve an edit against the latest ASR text. An insertion always matches
     * an empty slice, so a raw offset alone cannot identify its new position.
     */
    private static String overlayOp(String current, DiffEngine.EditOp op) {
        boolean hasLeft = !op.leftContext.isEmpty();
        boolean hasRight = !op.rightContext.isEmpty();
        boolean insertion = op.oldText.isEmpty();
        int start = -1;
        if (op.start >= 0 && op.end >= op.start && op.end <= DiffEngine.codePointLength(current)) {
            start = current.offsetByCodePoints(0, op.start);
            int end = current.offsetByCodePoints(start, op.end - op.start);
            boolean leftMatches = current.startsWith(op.leftContext, start - op.leftContext.length());
            boolean rightMatches = current.startsWith(op.rightContext, end);
            boolean oldMatches = end - start == op.oldText.length() && current.startsWith(op.oldText, start);
            if (leftMatches && rightMatches) {
                if (insertion && current.startsWith(op.newText + op.rightContext, start)) {
                    return current;
                }
                // During IME composition ASR may revise the very same character.
                // Both adjacent anchors must still bracket that single character.
                boolean anchoredCharacter = hasLeft && hasRight && op.end - op.start == 1
                        && DiffEngine.codePointLength(op.oldText) == 1;
                if (oldMatches || anchoredCharacter) {
                    return current.substring(0, start) + op.newText + current.substring(end);
                }
            }
        }

        if (insertion && uniqueIndexOf(current, op.leftContext + op.newText + op.rightContext) >= 0) {
            return current;
        }

        int pos = uniqueIndexOf(current, op.leftContext + op.oldText + op.rightContext);
        if (pos >= 0) {
            pos += op.leftContext.length();
        } else if (hasLeft && hasRight) {
            // One anchor can change with ASR. Refuse an ambiguous relocation
            // or a bare old word that occurs in a completely different sentence.
            int left = uniqueIndexOf(current, op.leftContext + op.oldText);
            int right = uniqueIndexOf(current, op.oldText + op.rightContext);
            if (left >= 0 && right >= 0) {
                return current;
            }
            if (insertion && right >= 0 && current.startsWith(op.newText, right - op.newText.length())) {
                return current;
            }
            pos = left >= 0 ? left + op.leftContext.length() : right;
            if (!insertion && pos != start) {
                return current;
            }
        }
        if (pos < 0 || (insertion && current.startsWith(op.newText, pos))) {
            return current;
        }
        return current.substring(0, pos) + op.newText + current.substring(pos + op.oldText.length());
    }

    private static int uniqueIndexOf(String haystack, String needle) {
        if (needle == null || needle.isEmpty()) {
            return -1;
        }
        int first = haystack.indexOf(needle);
        if (first < 0) {
            return -1;
        }
        int second = haystack.indexOf(needle, first + 1);
        return second < 0 ? first : -1;
    }
}
