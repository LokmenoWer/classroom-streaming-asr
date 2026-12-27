package moe.pigqwq.classroomasr;

import org.junit.Test;

import java.util.List;
import java.util.Random;

import static org.junit.Assert.*;

public class DiffEngineTest {

    @Test
    public void identicalStringsProduceNoOps() {
        assertTrue(DiffEngine.diff("你好世界", "你好世界").isEmpty());
        assertTrue(DiffEngine.diff("", "").isEmpty());
    }

    @Test
    public void emojiSurrogatePairUsesCodePointIndices() {
        // 😀 is 1 Unicode code point (2 UTF-16 chars).
        String before = "😀😀求倒数";
        String after = "😀😀求导数";

        List<DiffEngine.EditOp> ops = DiffEngine.diff(before, after);
        assertEquals(1, ops.size());
        DiffEngine.EditOp op = ops.get(0);
        // Code point indices: 0=😀, 1=😀, 2=求, 3=倒, 4=数
        assertEquals(3, op.start);
        assertEquals(4, op.end);
        assertEquals("倒", op.oldText);
        assertEquals("导", op.newText);
        assertEquals("😀😀求", op.leftContext);
        assertEquals("数", op.rightContext);
        assertEquals(after, DiffEngine.applyOpsExact(before, ops));
    }

    @Test
    public void cjkExtensionBSurrogatePairUsesCodePointIndices() {
        // 𠮷 (U+20BB7) is 1 code point, 2 UTF-16 chars.
        String before = "𠮷野家倒数";
        String after = "𠮷野家导数";

        List<DiffEngine.EditOp> ops = DiffEngine.diff(before, after);
        assertEquals(1, ops.size());
        DiffEngine.EditOp op = ops.get(0);
        assertEquals(3, op.start);
        assertEquals(4, op.end);
        assertEquals("倒", op.oldText);
        assertEquals("导", op.newText);
        assertEquals("𠮷野家", op.leftContext);
        assertEquals("数", op.rightContext);
        assertEquals(after, DiffEngine.applyOpsExact(before, ops));
    }

    @Test
    public void contextIsClampedTo16CodePoints() {
        String left = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸"; // 20 code points
        String right = "子丑寅卯辰巳午未申酉戌亥天干地支金木水火"; // 20 code points
        String before = left + "倒数" + right;
        String after = left + "导数" + right;

        List<DiffEngine.EditOp> ops = DiffEngine.diff(before, after);
        assertEquals(1, ops.size());
        DiffEngine.EditOp op = ops.get(0);
        assertEquals(16, DiffEngine.codePointLength(op.leftContext));
        assertEquals(16, DiffEngine.codePointLength(op.rightContext));
        assertEquals("倒", op.oldText);
        assertEquals("导", op.newText);
        assertTrue(left.endsWith(op.leftContext));
        assertTrue(("数" + right).startsWith(op.rightContext));
        assertEquals(after, DiffEngine.applyOpsExact(before, ops));
    }

    @Test
    public void insertionAndDeletionRoundTrip() {
        String base = "我们来看这个函数";
        String inserted = "我们先来看这个函数。";
        List<DiffEngine.EditOp> insOps = DiffEngine.diff(base, inserted);
        assertEquals(inserted, DiffEngine.applyOpsExact(base, insOps));

        String deleted = "我们看这个函数";
        List<DiffEngine.EditOp> delOps = DiffEngine.diff(base, deleted);
        assertEquals(1, delOps.size());
        assertEquals("来", delOps.get(0).oldText);
        assertEquals("", delOps.get(0).newText);
        assertEquals(deleted, DiffEngine.applyOpsExact(base, delOps));
    }

    @Test
    public void utf16AndCodePointConversionMatch() {
        String s = "A😀B𠮷C";
        assertEquals(0, DiffEngine.utf16OffsetFromCodePoints(s, 0));
        assertEquals(1, DiffEngine.utf16OffsetFromCodePoints(s, 1));
        assertEquals(3, DiffEngine.utf16OffsetFromCodePoints(s, 2)); // after 😀
        assertEquals(4, DiffEngine.utf16OffsetFromCodePoints(s, 3));
        assertEquals(6, DiffEngine.utf16OffsetFromCodePoints(s, 4)); // after 𠮷
        assertEquals(7, DiffEngine.utf16OffsetFromCodePoints(s, 5));

        assertEquals(2, DiffEngine.codePointOffsetFromUtf16(s, 3));
        assertEquals(4, DiffEngine.codePointOffsetFromUtf16(s, 6));
    }

    @Test
    public void uiAndWireEditsRoundTripRandomUnicodeWithWholeSurrogatePairs() {
        Random random = new Random(20261227);
        int[] alphabet = "甲乙导数\n。5😀😃𠮷".codePoints().toArray();
        for (int n = 0; n < 500; n++) {
            int[] points = random.ints(80, 0, alphabet.length).map(i -> alphabet[i]).toArray();
            int start = random.nextInt(points.length + 1);
            int end = start + random.nextInt(points.length - start + 1);
            String insert = n % 3 == 0 ? "" : "😀𠮷";
            String before = new String(points, 0, points.length);
            String after = new String(points, 0, start) + insert
                    + new String(points, end, points.length - end);
            DiffEngine.TextChange span = DiffEngine.changedSpan(before, after);
            assertEquals(after, before.substring(0, span.startUtf16)
                    + after.substring(span.startUtf16, span.newEndUtf16)
                    + before.substring(span.oldEndUtf16));
            List<DiffEngine.EditOp> ops = DiffEngine.diff(before, after);
            assertEquals(after, DiffEngine.applyOpsExact(before, ops));
            if (!ops.isEmpty()) {
                DiffEngine.EditOp op = ops.get(0);
                assertEquals(span.startUtf16, before.offsetByCodePoints(0, op.start));
                assertEquals(span.oldEndUtf16, before.offsetByCodePoints(0, op.end));
                assertEquals(DiffEngine.sliceCodePoints(points, op.start - 16, op.start), op.leftContext);
                assertEquals(DiffEngine.sliceCodePoints(points, op.end, op.end + 16), op.rightContext);
            }
        }
    }
}
