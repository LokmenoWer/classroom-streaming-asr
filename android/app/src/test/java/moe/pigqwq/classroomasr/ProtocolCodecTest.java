package moe.pigqwq.classroomasr;

import org.json.JSONException;
import org.json.JSONObject;
import org.junit.Test;

import java.nio.charset.StandardCharsets;
import java.util.List;

import static org.junit.Assert.*;

public class ProtocolCodecTest {

    @Test
    public void audioFrameRoundTripWithLargeSampleOffset() {
        long startSample = 0x1_0000_2345L; // > 32 bits to verify uint64 LE
        byte[] pcm = new byte[]{0x01, 0x02, (byte) 0xFF, 0x7F, 0x00, (byte) 0x80};
        byte[] frame = ProtocolCodec.encodeAudioFrame(startSample, pcm);

        assertEquals(ProtocolCodec.ASR2_HEADER_BYTES + pcm.length, frame.length);
        assertEquals("ASR2", new String(frame, 0, 4, StandardCharsets.US_ASCII));
        // Little-endian LSB first
        assertEquals((byte) 0x45, frame[4]);
        assertEquals((byte) 0x23, frame[5]);
        assertEquals((byte) 0x00, frame[6]);
        assertEquals((byte) 0x00, frame[7]);
        assertEquals((byte) 0x01, frame[8]);

        ProtocolCodec.AudioFrame decoded = ProtocolCodec.decodeAudioFrame(frame);
        assertEquals(startSample, decoded.startSample);
        assertArrayEquals(pcm, decoded.pcm);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsOddAudioPayload() {
        ProtocolCodec.encodeAudioFrame(0, new byte[]{1, 2, 3});
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsChunkLargerThan32000Bytes() {
        ProtocolCodec.encodeAudioFrame(0, new byte[32002]);
    }

    @Test
    public void rejectsOverflowingAudioSlicesAndOversizeFrames() {
        assertThrows(IllegalArgumentException.class,
                () -> ProtocolCodec.encodeAudioFrame(0, new byte[4], Integer.MAX_VALUE, 2));
        byte[] frame = java.util.Arrays.copyOf(ProtocolCodec.encodeAudioFrame(0, new byte[0]),
                ProtocolCodec.ASR2_HEADER_BYTES + ProtocolCodec.MAX_AUDIO_CHUNK_BYTES + 2);
        assertThrows(IllegalArgumentException.class, () -> ProtocolCodec.decodeAudioFrame(frame));
    }

    @Test(expected = JSONException.class)
    public void badSegmentIsNotSilentlyDroppedFromIndexedPatch() throws JSONException {
        ProtocolCodec.decodeServerMessage(new JSONObject().put("type", "doc_patch")
                .put("segments", new org.json.JSONArray().put("invalid").put(new JSONObject())).toString());
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsBadMagic() {
        byte[] bad = new byte[]{'A', 'S', 'R', '1', 0, 0, 0, 0, 0, 0, 0, 0};
        ProtocolCodec.decodeAudioFrame(bad);
    }

    @Test
    public void clientJsonEncodersMatchProtocolV2() throws JSONException {
        JSONObject start = new JSONObject(ProtocolCodec.encodeStart("lec_1", 3, 48000, true));
        assertEquals("start", start.getString("type"));
        assertEquals(2, start.getInt("protocol_version"));
        assertEquals("lec_1", start.getString("lecture_id"));
        assertEquals(16000, start.getInt("sample_rate"));
        assertEquals(1, start.getInt("channels"));
        assertEquals("pcm16", start.getString("encoding"));
        assertTrue(start.getBoolean("compact_text"));
        assertTrue(start.getBoolean("report_progress"));
        assertEquals(3, start.getInt("last_doc_version"));
        assertEquals(48000, start.getLong("client_audio_samples"));
        assertTrue(start.getBoolean("sync_only"));

        List<DiffEngine.EditOp> ops = DiffEngine.diff("😀倒数", "😀导数");
        JSONObject edit = new JSONObject(ProtocolCodec.encodeEdit("lec_1", "e1", 3, ops));
        assertEquals("edit", edit.getString("type"));
        assertEquals("e1", edit.getString("edit_id"));
        assertEquals(3, edit.getInt("base_version"));
        JSONObject op0 = edit.getJSONArray("ops").getJSONObject(0);
        assertEquals(1, op0.getInt("start"));
        assertEquals(2, op0.getInt("end"));
        assertEquals("倒", op0.getString("old_text"));
        assertEquals("导", op0.getString("new_text"));

        JSONObject pause = new JSONObject(ProtocolCodec.encodePause("lec_1", "ev1", 16000, "manual", true));
        assertEquals("pause", pause.getString("type"));
        assertTrue(pause.getBoolean("replay"));

        JSONObject resume = new JSONObject(ProtocolCodec.encodeResume("lec_1", "ev2", 16000, false));
        assertEquals("resume", resume.getString("type"));
        assertFalse(resume.getBoolean("replay"));

        JSONObject gap = new JSONObject(ProtocolCodec.encodeAudioGap("lec_1", "g1", 32000, 500, "mic_error"));
        assertEquals("audio_gap", gap.getString("type"));
        assertEquals(500, gap.getLong("duration_ms"));

        JSONObject sync = new JSONObject(ProtocolCodec.encodeSyncRequest("lec_1", 7));
        assertEquals("sync_request", sync.getString("type"));
        assertEquals(7, sync.getInt("last_doc_version"));

        JSONObject save = new JSONObject(ProtocolCodec.encodeSave("lec_1", 96000));
        assertEquals("save", save.getString("type"));
        assertEquals(96000, save.getLong("final_audio_samples"));
        assertFalse(save.getBoolean("force"));

        JSONObject forceSave = new JSONObject(ProtocolCodec.encodeSave("lec_1", 96000, true));
        assertEquals("save", forceSave.getString("type"));
        assertEquals(96000, forceSave.getLong("final_audio_samples"));
        assertTrue(forceSave.getBoolean("force"));
    }

    @Test
    public void decodeIncompleteDoneMessage() throws JSONException {
        String raw = new JSONObject()
                .put("type", "done")
                .put("protocol_version", 2)
                .put("lecture_id", "lec_1")
                .put("recording", false)
                .put("doc_version", 9)
                .put("acked_audio_samples", 64000)
                .put("recognized_samples", 64000)
                .put("acked_edit_ids", new org.json.JSONArray().put("e1"))
                .put("segments", new org.json.JSONArray())
                .put("transcript", "test")
                .put("saved", true)
                .put("complete", false)
                .put("issues", new org.json.JSONArray().put("failed_segments:1"))
                .put("gaps", new org.json.JSONArray().put(new JSONObject().put("duration_ms", 400)))
                .put("failed_segments", new org.json.JSONArray().put("seg_0003"))
                .toString();

        ProtocolCodec.ServerMessage msg = ProtocolCodec.decodeServerMessage(raw);
        assertEquals("done", msg.type);
        assertTrue(msg.hasSavedField);
        assertTrue(msg.saved);
        assertFalse(msg.complete);
        assertEquals(1, msg.issues.size());
        assertEquals(1, msg.gaps.size());
        assertEquals(1, msg.failedSegments.size());
        assertEquals("seg_0003", msg.failedSegments.get(0));
    }

    @Test
    public void decodeDoneSavedDefaultsWhenAbsent() throws JSONException {
        // Explicit saved=false
        String explicitFalse = new JSONObject()
                .put("type", "done").put("lecture_id", "lec_1")
                .put("saved", false).put("complete", false)
                .put("issues", new org.json.JSONArray().put("missing_audio:16000<32000"))
                .toString();
        ProtocolCodec.ServerMessage m1 = ProtocolCodec.decodeServerMessage(explicitFalse);
        assertTrue(m1.hasSavedField);
        assertFalse(m1.saved);
        assertFalse(m1.complete);

        // Absent saved with missing_audio issue -> defaults false
        String absentWithMissing = new JSONObject()
                .put("type", "done").put("lecture_id", "lec_1")
                .put("complete", false)
                .put("issues", new org.json.JSONArray().put("missing_audio:0<16000"))
                .toString();
        ProtocolCodec.ServerMessage m2 = ProtocolCodec.decodeServerMessage(absentWithMissing);
        assertFalse(m2.hasSavedField);
        assertFalse(m2.saved);

        // Absent saved without missing_audio issue -> defaults true
        String absentWithoutMissing = new JSONObject()
                .put("type", "done").put("lecture_id", "lec_1")
                .put("complete", false)
                .put("issues", new org.json.JSONArray().put("failed_segments:1"))
                .toString();
        ProtocolCodec.ServerMessage m3 = ProtocolCodec.decodeServerMessage(absentWithoutMissing);
        assertFalse(m3.hasSavedField);
        assertTrue(m3.saved);
    }
}
