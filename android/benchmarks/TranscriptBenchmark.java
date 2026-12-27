package moe.pigqwq.classroomasr;

import com.sun.management.ThreadMXBean;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.function.Supplier;

/**
 * JVM microbenchmark for the pure-Java parts of the client. Measures allocations
 * on the calling thread, excluding warmup and fixture construction. These are not
 * Android device timings or speech recognition metrics.
 */
public final class TranscriptBenchmark {
    private static final ThreadMXBean COUNTERS = (ThreadMXBean) ManagementFactory.getThreadMXBean();
    private static volatile Object result;

    private static void measure(String label, int iterations, Supplier<?> operation) {
        for (int i = 0; i < iterations; i++) result = operation.get();
        long[] nanos = new long[7];
        long[] bytes = new long[7];
        for (int round = 0; round < nanos.length; round++) {
            long used = COUNTERS.getCurrentThreadAllocatedBytes();
            long start = System.nanoTime();
            for (int i = 0; i < iterations; i++) result = operation.get();
            nanos[round] = (System.nanoTime() - start) / iterations;
            bytes[round] = (COUNTERS.getCurrentThreadAllocatedBytes() - used) / iterations;
        }
        Arrays.sort(nanos);
        Arrays.sort(bytes);
        System.out.printf("%s median: %,d ns/op, %,d bytes/op%n", label,
                nanos[nanos.length / 2], bytes[bytes.length / 2]);
    }

    public static void main(String[] args) throws Exception {
        if (!COUNTERS.isThreadAllocatedMemoryEnabled()) {
            throw new IllegalStateException("Thread allocation tracking is required");
        }
        String phrase = "我们来看这个函数的图像，";
        String before = phrase.repeat(2000) + "倒数";
        String after = phrase.repeat(2000) + "导数";
        measure("diff (" + before.length() + " characters)", 2000, () -> DiffEngine.diff(before, after));

        JSONArray segments = new JSONArray();
        for (int i = 0; i < 2000; i++) {
            segments.put(new JSONObject().put("id", "s" + i).put("text", phrase));
        }
        DocumentStore store = new DocumentStore();
        store.applySnapshot(ProtocolCodec.decodeServerMessage(new JSONObject()
                .put("type", "doc_snapshot").put("segments", segments).put("doc_version", 1).toString()));
        measure("getSegments (2000 segments)", 50000, store::getSegments);

        int mib = 1 << 20;
        try (AudioBacklog backlog = new AudioBacklog(new File(System.getProperty("java.io.tmpdir")))) {
            backlog.append(new byte[32 * mib + AudioBacklog.DEFAULT_MAX_RAM_BYTES]);
            long start = System.nanoTime();
            long rewritten = 0;
            for (int i = 1; i <= 32; i++) {
                long previous = backlog.getSpillFileLength();
                backlog.ackUpTo(i * mib / AudioBacklog.BYTES_PER_SAMPLE);
                long current = backlog.getSpillFileLength();
                if (previous > current) rewritten += current;
            }
            System.out.printf("32 MiB backlog, ack every MiB: %,d ms, %,d bytes rewritten%n",
                    (System.nanoTime() - start) / 1_000_000, rewritten);
        }
    }
}
