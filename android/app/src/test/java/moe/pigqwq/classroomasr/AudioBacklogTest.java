package moe.pigqwq.classroomasr;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.util.Arrays;

import static org.junit.Assert.*;

public class AudioBacklogTest {
    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    private static byte[] patternPcm(int startSample, int sampleCount) {
        byte[] out = new byte[sampleCount * 2];
        for (int i = 0; i < sampleCount; i++) {
            short v = (short) ((startSample + i) & 0x7FFF);
            out[i * 2] = (byte) (v & 0xFF);
            out[i * 2 + 1] = (byte) ((v >>> 8) & 0xFF);
        }
        return out;
    }

    @Test
    public void ramAppendPeekAndAckOnlyOnServerAck() throws IOException {
        File dir = tmp.newFolder("backlog_ram");
        try (AudioBacklog backlog = new AudioBacklog(dir, 16000, 32000)) {
            byte[] p1 = patternPcm(0, 1000);
            byte[] p2 = patternPcm(1000, 1500);
            backlog.append(p1);
            backlog.append(p2);

            assertEquals(0L, backlog.getBaseSampleOffset());
            assertEquals(2500L, backlog.getTotalCapturedSamples());
            assertEquals(2500L, backlog.getQueuedSamples());
            assertFalse(backlog.isSpilledToDisk());

            // Peeking must NOT consume audio.
            AudioBacklog.Chunk c1 = backlog.peekChunk(2000, 0);
            assertNotNull(c1);
            assertEquals(0L, c1.startSample);
            assertEquals(1000, c1.sampleCount());
            assertArrayEquals(p1, c1.data);
            assertEquals(2500L, backlog.getQueuedSamples());

            // Partial ack consumes only up to ackedSamples.
            backlog.ackUpTo(1200);
            assertEquals(1200L, backlog.getBaseSampleOffset());
            assertEquals(1300L, backlog.getQueuedSamples());

            AudioBacklog.Chunk c2 = backlog.peekChunk(32000, 0);
            assertNotNull(c2);
            assertEquals(1200L, c2.startSample);
            assertArrayEquals(patternPcm(1200, 1300), c2.data);

            // Full ack clears queued bytes.
            backlog.ackUpTo(2500);
            assertEquals(0L, backlog.getQueuedSamples());
            assertNull(backlog.peekChunk(32000, 2500));
        }
    }

    @Test
    public void spillsToDiskAndCompactsWithoutDataLoss() throws IOException {
        File dir = tmp.newFolder("backlog_spill");
        // Tiny RAM (4000 bytes = 2000 samples) and compact threshold (2000 bytes)
        try (AudioBacklog backlog = new AudioBacklog(dir, 4000, 2000)) {
            ByteArrayOutputStream expected = new ByteArrayOutputStream();
            int totalSamples = 0;
            for (int i = 0; i < 10; i++) {
                byte[] chunk = patternPcm(totalSamples, 800); // 1600 bytes each -> 16000 total
                backlog.append(chunk);
                expected.write(chunk);
                totalSamples += 800;
            }
            assertTrue(backlog.isSpilledToDisk());
            assertEquals(totalSamples, backlog.getTotalCapturedSamples());
            assertTrue(backlog.getRamBytes() <= 4000);
            assertArrayEquals(expected.toByteArray(), backlog.snapshotAllForTest());

            // Partial ack spanning past compact threshold should compact spill file cleanly.
            backlog.ackUpTo(3000);
            assertEquals(3000L, backlog.getBaseSampleOffset());
            assertEquals(5000L, backlog.getQueuedSamples());
            assertArrayEquals(patternPcm(3000, 5000), backlog.snapshotAllForTest());

            // Read chunk crossing spill-file -> RAM boundary.
            AudioBacklog.Chunk mid = backlog.peekChunk(32000, 3000);
            assertNotNull(mid);
            assertArrayEquals(patternPcm(3000, 5000), mid.data);

            // Full ack deletes temp spill file.
            backlog.ackUpTo(totalSamples);
            assertFalse(backlog.isSpilledToDisk());
            assertEquals(0L, backlog.getQueuedBytes());
            File[] remaining = dir.listFiles();
            assertTrue(remaining == null || remaining.length == 0);
        }
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsOddPcmByteLength() throws IOException {
        try (AudioBacklog backlog = new AudioBacklog(tmp.newFolder("backlog_odd"))) {
            backlog.append(new byte[]{1, 2, 3});
        }
    }

    @Test
    public void longOfflineUploadRewritesAtMostOneBacklogAndPreservesEverySample() throws IOException {
        File dir = tmp.newFolder("long_upload");
        int stepBytes = 2048;
        int ramBytes = 1024;
        int spillBytes = 32 * stepBytes;
        try (AudioBacklog backlog = new AudioBacklog(dir, ramBytes, stepBytes)) {
            int samples = (spillBytes + ramBytes) / 2;
            backlog.append(patternPcm(0, samples));
            long rewritten = 0;
            for (int ack = stepBytes / 2; ack <= spillBytes / 2; ack += stepBytes / 2) {
                long oldSize = backlog.getSpillFileLength();
                backlog.ackUpTo(ack);
                long size = backlog.getSpillFileLength();
                if (size < oldSize) {
                    rewritten += size;
                }
                assertArrayEquals(patternPcm(ack, samples - ack), backlog.snapshotAllForTest());
            }
            assertTrue("Should reclaim space before the very last ack", rewritten > 0);
            assertTrue("Repeated compaction copied " + rewritten + " bytes", rewritten <= spillBytes);
            assertEquals(0, dir.listFiles().length);
        }
    }

    @Test
    public void appendAfterCompactionRetainsPcmAcrossBothStorageTiers() throws IOException {
        try (AudioBacklog backlog = new AudioBacklog(tmp.newFolder("append_again"), 64, 128)) {
            backlog.append(patternPcm(0, 288));
            backlog.ackUpTo(128);
            assertEquals(256, backlog.getSpillFileLength());
            backlog.append(patternPcm(288, 190));
            assertArrayEquals(patternPcm(128, 350), backlog.snapshotAllForTest());
        }
    }

    @Test(expected = AudioBacklog.StorageFullException.class)
    public void nullSpillDirThrowsStorageFullOnOverflow() throws IOException {
        try (AudioBacklog backlog = new AudioBacklog(null, 1000, 1000)) {
            backlog.append(patternPcm(0, 600)); // 1200 bytes > 1000 RAM
        }
    }

    @Test
    public void peekChunkClampsToMax32000Bytes() throws IOException {
        File dir = tmp.newFolder("backlog_clamp");
        try (AudioBacklog backlog = new AudioBacklog(dir, 128000, 64000)) {
            byte[] big = patternPcm(0, 20000); // 40000 bytes
            backlog.append(big);
            AudioBacklog.Chunk chunk = backlog.peekChunk(50000, 0);
            assertNotNull(chunk);
            assertEquals(AudioBacklog.MAX_CHUNK_BYTES, chunk.data.length);
            assertArrayEquals(Arrays.copyOf(big, AudioBacklog.MAX_CHUNK_BYTES), chunk.data);
        }
    }
}
