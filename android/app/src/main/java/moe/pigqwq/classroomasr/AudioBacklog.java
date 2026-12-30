package moe.pigqwq.classroomasr;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.Arrays;
import java.util.Locale;

/**
 * Thread-safe, file-backed PCM16 mono 16kHz FIFO backlog.
 * Keeps up to maxRamBytes in memory and spills older audio to a temp file
 * under spillDir. Audio is removed ONLY when ackUpTo(ackedSamples) is called.
 */
public final class AudioBacklog implements Closeable {
    public static final int SAMPLE_RATE = 16000;
    public static final int BYTES_PER_SAMPLE = 2;
    public static final int BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_SAMPLE; // 32000
    public static final int DEFAULT_MAX_RAM_BYTES = 8 * BYTES_PER_SECOND; // 8s
    public static final int MAX_CHUNK_BYTES = 32000; // 1s
    public static final long DEFAULT_COMPACT_THRESHOLD_BYTES = 1024L * 1024L; // 1 MiB

    public static final class StorageFullException extends IOException {
        public StorageFullException(String message, Throwable cause) {
            super(message, cause);
        }

        public StorageFullException(String message) {
            super(message);
        }
    }

    public static final class Chunk {
        public final long startSample;
        public final byte[] data;

        public Chunk(long startSample, byte[] data) {
            this.startSample = startSample;
            this.data = data;
        }

        public int sampleCount() {
            return data.length / BYTES_PER_SAMPLE;
        }

        public long endSample() {
            return startSample + sampleCount();
        }
    }

    private final File spillDir;
    private final int maxRamBytes;
    private final long compactThresholdBytes;

    // Logical FIFO order: spillFile[fileReadOffset .. fileLength) + ram[ramStart .. ramEnd)
    private byte[] ram;
    private int ramStart;
    private int ramEnd;

    private File spillFile;
    private RandomAccessFile spillRaf;
    private long fileReadOffset;
    private long fileLength;

    private long baseSampleOffset;
    private long totalCapturedSamples;

    public AudioBacklog(File spillDir) {
        this(spillDir, DEFAULT_MAX_RAM_BYTES, DEFAULT_COMPACT_THRESHOLD_BYTES);
    }

    public AudioBacklog(File spillDir, int maxRamBytes, long compactThresholdBytes) {
        if (maxRamBytes < BYTES_PER_SAMPLE) {
            throw new IllegalArgumentException("maxRamBytes must be >= 2");
        }
        if ((maxRamBytes & 1) != 0) {
            maxRamBytes -= 1;
        }
        this.spillDir = spillDir;
        this.maxRamBytes = maxRamBytes;
        this.compactThresholdBytes = Math.max(BYTES_PER_SAMPLE, compactThresholdBytes);
        this.ram = new byte[Math.min(maxRamBytes, 64 * 1024)];
    }

    public synchronized void append(byte[] pcm) throws IOException {
        if (pcm == null) {
            return;
        }
        append(pcm, 0, pcm.length);
    }

    public synchronized void append(byte[] pcm, int offset, int length) throws IOException {
        if (length == 0) {
            return;
        }
        if (pcm == null || offset < 0 || length < 0 || offset > pcm.length - length) {
            throw new IllegalArgumentException("Invalid PCM slice");
        }
        if ((length & 1) != 0) {
            throw new IllegalArgumentException("PCM16 byte length must be even");
        }

        int currentRam = ramSize();
        int freeBytes = maxRamBytes - currentRam;
        if (length <= freeBytes) {
            ensureRamCapacity(length);
            System.arraycopy(pcm, offset, ram, ramEnd, length);
            ramEnd += length;
            totalCapturedSamples += length / BYTES_PER_SAMPLE;
            return;
        }

        // Need to spill oldest bytes so RAM holds at most maxRamBytes.
        int overflow = length - freeBytes;
        int spillFromRam = Math.min(overflow, currentRam);
        int spillFromInput = overflow - spillFromRam;

        writeToSpill(ram, ramStart, spillFromRam, pcm, offset, spillFromInput);

        // Advance RAM and append remaining input tail.
        ramStart += spillFromRam;
        if (ramStart == ramEnd) {
            ramStart = 0;
            ramEnd = 0;
        }
        int inputRemaining = length - spillFromInput;
        if (inputRemaining > 0) {
            ensureRamCapacity(inputRemaining);
            System.arraycopy(pcm, offset + spillFromInput, ram, ramEnd, inputRemaining);
            ramEnd += inputRemaining;
        }
        totalCapturedSamples += length / BYTES_PER_SAMPLE;
    }

    private void writeToSpill(byte[] first, int firstOff, int firstLen,
                              byte[] second, int secondOff, int secondLen) throws IOException {
        int totalWrite = firstLen + secondLen;
        if (totalWrite == 0) {
            return;
        }
        ensureSpillFile(totalWrite);
        long prevLength = fileLength;
        try {
            spillRaf.seek(fileLength);
            if (firstLen > 0) {
                spillRaf.write(first, firstOff, firstLen);
            }
            if (secondLen > 0) {
                spillRaf.write(second, secondOff, secondLen);
            }
            fileLength += totalWrite;
        } catch (IOException e) {
            // Roll back partial write so FIFO state stays consistent.
            try {
                spillRaf.setLength(prevLength);
            } catch (IOException ignored) {
            }
            if (isDiskFull(e)) {
                throw new StorageFullException("存储空间不足，无法缓存更多音频", e);
            }
            throw e;
        }
    }

    private void ensureSpillFile(int bytesNeeded) throws IOException {
        if (spillDir == null) {
            throw new StorageFullException("未配置音频缓存目录");
        }
        if (!spillDir.exists() && !spillDir.mkdirs()) {
            throw new StorageFullException("无法创建音频缓存目录: " + spillDir);
        }
        long usable = spillDir.getUsableSpace();
        if (usable > 0 && usable < bytesNeeded + 4096L) {
            throw new StorageFullException("存储空间不足，剩余 " + usable + " 字节");
        }
        if (spillRaf == null) {
            spillFile = File.createTempFile("asr_backlog_", ".pcm", spillDir);
            try {
                spillRaf = new RandomAccessFile(spillFile, "rw");
                fileReadOffset = 0;
                fileLength = 0;
            } catch (IOException e) {
                //noinspection ResultOfMethodCallIgnored
                spillFile.delete();
                spillFile = null;
                if (isDiskFull(e)) {
                    throw new StorageFullException("存储空间不足，无法创建音频缓存文件", e);
                }
                throw e;
            }
        }
    }

    public synchronized Chunk peekChunk(int maxBytes, long fromSample) throws IOException {
        int clampedMax = Math.max(BYTES_PER_SAMPLE, Math.min(maxBytes, MAX_CHUNK_BYTES));
        clampedMax &= ~1;

        long effectiveStart = Math.max(fromSample, baseSampleOffset);
        if (effectiveStart >= totalCapturedSamples) {
            return null;
        }
        long availableBytes = (totalCapturedSamples - effectiveStart) * BYTES_PER_SAMPLE;
        int toRead = (int) Math.min(clampedMax, availableBytes);
        toRead &= ~1;
        if (toRead <= 0) {
            return null;
        }

        byte[] out = new byte[toRead];
        long logicalByteOffset = (effectiveStart - baseSampleOffset) * BYTES_PER_SAMPLE;
        int written = 0;

        long fileAvailable = fileLength - fileReadOffset;
        if (logicalByteOffset < fileAvailable && spillRaf != null) {
            long filePos = fileReadOffset + logicalByteOffset;
            int fromFile = (int) Math.min(toRead, fileAvailable - logicalByteOffset);
            spillRaf.seek(filePos);
            spillRaf.readFully(out, 0, fromFile);
            written += fromFile;
            logicalByteOffset = 0;
        } else {
            logicalByteOffset -= fileAvailable;
        }

        int remaining = toRead - written;
        if (remaining > 0) {
            int ramPos = ramStart + (int) logicalByteOffset;
            System.arraycopy(ram, ramPos, out, written, remaining);
        }

        return new Chunk(effectiveStart, out);
    }

    public synchronized void ackUpTo(long ackedSamples) {
        if (ackedSamples <= baseSampleOffset) {
            return;
        }
        long target = Math.min(ackedSamples, totalCapturedSamples);
        long bytesToDrop = (target - baseSampleOffset) * BYTES_PER_SAMPLE;

        long fileAvailable = fileLength - fileReadOffset;
        if (fileAvailable > 0) {
            long dropFromFile = Math.min(bytesToDrop, fileAvailable);
            fileReadOffset += dropFromFile;
            bytesToDrop -= dropFromFile;
            if (fileReadOffset >= fileLength) {
                deleteSpillFile();
            } else if (fileReadOffset >= compactThresholdBytes
                    && fileReadOffset >= fileLength - fileReadOffset) {
                // Never copy more bytes than this compaction reclaims. Rewriting
                // the whole tail every MiB makes long offline uploads quadratic.
                compactSpillFileBestEffort();
            }
        }

        if (bytesToDrop > 0) {
            int dropFromRam = (int) Math.min(bytesToDrop, ramSize());
            ramStart += dropFromRam;
            if (ramStart >= ramEnd) {
                ramStart = 0;
                ramEnd = 0;
            }
        }

        baseSampleOffset = target;
    }

    public synchronized void reset(long startSample) {
        deleteSpillFile();
        ramStart = 0;
        ramEnd = 0;
        baseSampleOffset = Math.max(0, startSample);
        totalCapturedSamples = baseSampleOffset;
    }

    public synchronized void clear() {
        reset(0);
    }

    public synchronized long getBaseSampleOffset() {
        return baseSampleOffset;
    }

    public synchronized long getTotalCapturedSamples() {
        return totalCapturedSamples;
    }

    public synchronized long getQueuedSamples() {
        return totalCapturedSamples - baseSampleOffset;
    }

    public synchronized long getQueuedBytes() {
        return getQueuedSamples() * BYTES_PER_SAMPLE;
    }

    public synchronized double getQueuedSeconds() {
        return getQueuedSamples() / (double) SAMPLE_RATE;
    }

    public synchronized int getRamBytes() {
        return ramSize();
    }

    public synchronized long getSpilledBytes() {
        return Math.max(0, fileLength - fileReadOffset);
    }

    public synchronized long getSpillFileLength() {
        return fileLength;
    }

    public synchronized boolean isSpilledToDisk() {
        return spillRaf != null && (fileLength - fileReadOffset) > 0;
    }

    @Override
    public synchronized void close() {
        clear();
    }

    private int ramSize() {
        return ramEnd - ramStart;
    }

    private void ensureRamCapacity(int additionalBytes) {
        int size = ramSize();
        if (ramEnd + additionalBytes <= ram.length) {
            return;
        }
        if (size + additionalBytes <= ram.length) {
            System.arraycopy(ram, ramStart, ram, 0, size);
            ramStart = 0;
            ramEnd = size;
            return;
        }
        int newCap = Math.min(maxRamBytes, Math.max(size + additionalBytes, ram.length * 2));
        if (newCap < size + additionalBytes) {
            newCap = size + additionalBytes;
        }
        byte[] grown = new byte[newCap];
        System.arraycopy(ram, ramStart, grown, 0, size);
        ram = grown;
        ramStart = 0;
        ramEnd = size;
    }

    private void compactSpillFileBestEffort() {
        if (spillRaf == null || spillFile == null || fileReadOffset <= 0) {
            return;
        }
        long remaining = fileLength - fileReadOffset;
        if (remaining <= 0) {
            deleteSpillFile();
            return;
        }
        File temp = null;
        RandomAccessFile replacement = null;
        try {
            long usable = spillDir.getUsableSpace();
            if (usable > 0 && usable < remaining + 4096L) {
                return; // Best-effort only; never lose audio when disk is tight.
            }
            temp = File.createTempFile("asr_backlog_compact_", ".pcm", spillDir);
            replacement = new RandomAccessFile(temp, "rw");
            spillRaf.seek(fileReadOffset);
            byte[] buf = new byte[64 * 1024];
            long left = remaining;
            while (left > 0) {
                int count = (int) Math.min(buf.length, left);
                spillRaf.readFully(buf, 0, count);
                replacement.write(buf, 0, count);
                left -= count;
            }

            // Swap only after a complete copy. No rename/reopen or truncation
            // of the only good copy is needed for private temporary files.
            deleteSpillFile();
            spillFile = temp;
            spillRaf = replacement;
            fileReadOffset = 0;
            fileLength = remaining;
        } catch (IOException ignored) {
            closeQuietly(replacement);
            if (temp != null) {
                //noinspection ResultOfMethodCallIgnored
                temp.delete();
            }
        }
    }

    private static void closeQuietly(RandomAccessFile file) {
        if (file != null) {
            try {
                file.close();
            } catch (IOException ignored) {
            }
        }
    }

    private void deleteSpillFile() {
        closeQuietly(spillRaf);
        spillRaf = null;
        if (spillFile != null) {
            //noinspection ResultOfMethodCallIgnored
            spillFile.delete();
            spillFile = null;
        }
        fileReadOffset = 0;
        fileLength = 0;
    }

    private static boolean isDiskFull(IOException e) {
        String msg = e.getMessage();
        if (msg == null) {
            return false;
        }
        String lower = msg.toLowerCase(Locale.ROOT);
        return lower.contains("no space left")
                || lower.contains("enospc")
                || lower.contains("disk full")
                || lower.contains("not enough space");
    }

    /** Utility helper for tests to verify exact retained bytes. */
    synchronized byte[] snapshotAllForTest() throws IOException {
        int total = (int) getQueuedBytes();
        byte[] out = new byte[total];
        int pos = 0;
        while (pos < total) {
            Chunk c = peekChunk(MAX_CHUNK_BYTES, baseSampleOffset + pos / BYTES_PER_SAMPLE);
            if (c == null) {
                break;
            }
            System.arraycopy(c.data, 0, out, pos, c.data.length);
            pos += c.data.length;
        }
        return Arrays.copyOf(out, pos);
    }
}
