package moe.pigqwq.classroomasr;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Pure-Java Unicode code-point diff engine producing minimal EditOps with
 * +-16 code points of left/right context for Protocol v2 anchor merging.
 */
public final class DiffEngine {
    public static final int CONTEXT_CODE_POINTS = 16;

    public static final class EditOp {
        public final int start;
        public final int end;
        public final String oldText;
        public final String newText;
        public final String leftContext;
        public final String rightContext;

        public EditOp(int start, int end, String oldText, String newText,
                      String leftContext, String rightContext) {
            this.start = start;
            this.end = end;
            this.oldText = oldText == null ? "" : oldText;
            this.newText = newText == null ? "" : newText;
            this.leftContext = leftContext == null ? "" : leftContext;
            this.rightContext = rightContext == null ? "" : rightContext;
        }

        public JSONObject toJson() throws JSONException {
            return new JSONObject()
                    .put("start", start)
                    .put("end", end)
                    .put("old_text", oldText)
                    .put("new_text", newText)
                    .put("left_context", leftContext)
                    .put("right_context", rightContext);
        }

        public static EditOp fromJson(JSONObject obj) {
            return new EditOp(
                    obj.optInt("start", 0),
                    obj.optInt("end", 0),
                    obj.optString("old_text", ""),
                    obj.optString("new_text", ""),
                    obj.optString("left_context", ""),
                    obj.optString("right_context", "")
            );
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof EditOp)) return false;
            EditOp that = (EditOp) o;
            return start == that.start
                    && end == that.end
                    && Objects.equals(oldText, that.oldText)
                    && Objects.equals(newText, that.newText)
                    && Objects.equals(leftContext, that.leftContext)
                    && Objects.equals(rightContext, that.rightContext);
        }

        @Override
        public int hashCode() {
            return Objects.hash(start, end, oldText, newText, leftContext, rightContext);
        }

        @Override
        public String toString() {
            return "EditOp{[" + start + "," + end + ") '" + oldText + "' -> '" + newText
                    + "' ctx='" + leftContext + "|" + rightContext + "'}";
        }
    }

    private DiffEngine() {
    }

    public static int[] toCodePoints(String s) {
        if (s == null || s.isEmpty()) {
            return new int[0];
        }
        return s.codePoints().toArray();
    }

    public static int codePointLength(String s) {
        if (s == null || s.isEmpty()) {
            return 0;
        }
        return s.codePointCount(0, s.length());
    }

    public static String sliceCodePoints(int[] cps, int start, int end) {
        if (start >= end || cps.length == 0) {
            return "";
        }
        int safeStart = Math.max(0, Math.min(start, cps.length));
        int safeEnd = Math.max(safeStart, Math.min(end, cps.length));
        return new String(cps, safeStart, safeEnd - safeStart);
    }

    public static int utf16OffsetFromCodePoints(String s, int cpIndex) {
        if (s == null || s.isEmpty() || cpIndex <= 0) {
            return 0;
        }
        int maxCp = s.codePointCount(0, s.length());
        int clamped = Math.min(cpIndex, maxCp);
        return s.offsetByCodePoints(0, clamped);
    }

    public static int codePointOffsetFromUtf16(String s, int utf16Index) {
        if (s == null || s.isEmpty() || utf16Index <= 0) {
            return 0;
        }
        int clamped = Math.min(utf16Index, s.length());
        return s.codePointCount(0, clamped);
    }

    /** The UI replaces a UTF-16 span, while the wire format uses code points. */
    static final class TextChange {
        final int startUtf16;
        final int oldEndUtf16;
        final int newEndUtf16;
        final int prefixCodePoints;
        final int suffixCodePoints;

        TextChange(int startUtf16, int oldEndUtf16, int newEndUtf16,
                   int prefixCodePoints, int suffixCodePoints) {
            this.startUtf16 = startUtf16;
            this.oldEndUtf16 = oldEndUtf16;
            this.newEndUtf16 = newEndUtf16;
            this.prefixCodePoints = prefixCodePoints;
            this.suffixCodePoints = suffixCodePoints;
        }
    }

    /** Scan shared text in place so a small edit never allocates two full code-point arrays. */
    static TextChange changedSpan(String before, String after) {
        int start = 0;
        int prefix = 0;
        int oldEnd = before.length();
        int newEnd = after.length();
        while (start < oldEnd && start < newEnd) {
            int cp = before.codePointAt(start);
            if (cp != after.codePointAt(start)) break;
            start += Character.charCount(cp);
            prefix++;
        }
        int suffix = 0;
        while (oldEnd > start && newEnd > start) {
            int cp = before.codePointBefore(oldEnd);
            if (cp != after.codePointBefore(newEnd)) break;
            int width = Character.charCount(cp);
            oldEnd -= width;
            newEnd -= width;
            suffix++;
        }
        return new TextChange(start, oldEnd, newEnd, prefix, suffix);
    }

    /** Compute a single minimal changed span in zero-based Unicode code points. */
    public static List<EditOp> diff(String before, String after) {
        String safeBefore = before == null ? "" : before;
        String safeAfter = after == null ? "" : after;
        if (safeBefore.equals(safeAfter)) {
            return Collections.emptyList();
        }

        TextChange change = changedSpan(safeBefore, safeAfter);
        int start = change.startUtf16;
        int end = change.oldEndUtf16;
        int left = safeBefore.offsetByCodePoints(start, -Math.min(CONTEXT_CODE_POINTS, change.prefixCodePoints));
        int right = safeBefore.offsetByCodePoints(end, Math.min(CONTEXT_CODE_POINTS, change.suffixCodePoints));
        return Collections.singletonList(new EditOp(
                change.prefixCodePoints,
                change.prefixCodePoints + safeBefore.codePointCount(start, end),
                safeBefore.substring(start, end), safeAfter.substring(start, change.newEndUtf16),
                safeBefore.substring(left, start), safeBefore.substring(end, right)));
    }

    /** Applies a list of EditOps sequentially to a base string (best effort). */
    public static String applyOpsExact(String base, List<EditOp> ops) {
        String current = base == null ? "" : base;
        for (EditOp op : ops) {
            if (op.start < 0 || op.end < op.start || op.end > codePointLength(current)
                    || op.end - op.start != codePointLength(op.oldText)) {
                continue;
            }
            int start = current.offsetByCodePoints(0, op.start);
            if (current.startsWith(op.oldText, start)) {
                current = current.substring(0, start) + op.newText
                        + current.substring(start + op.oldText.length());
            }
        }
        return current;
    }
}
