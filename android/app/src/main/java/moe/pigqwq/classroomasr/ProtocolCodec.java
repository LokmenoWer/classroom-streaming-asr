package moe.pigqwq.classroomasr;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Protocol v2 wire codec for JSON control messages and 12-byte ASR2 binary audio frames.
 * Pure Java (org.json only) so it runs identically on Android and standard JVM.
 */
public final class ProtocolCodec {
    public static final int PROTOCOL_VERSION = 2;
    public static final byte[] ASR2_MAGIC = new byte[]{'A', 'S', 'R', '2'};
    public static final int ASR2_HEADER_BYTES = 12;
    public static final int SAMPLE_RATE = 16000;
    public static final int CHANNELS = 1;
    public static final String ENCODING = "pcm16";
    public static final int MAX_AUDIO_CHUNK_BYTES = 32000;

    public static final class AudioFrame {
        public final long startSample;
        public final byte[] pcm;

        public AudioFrame(long startSample, byte[] pcm) {
            this.startSample = startSample;
            this.pcm = pcm;
        }
    }

    public static final class ServerMessage {
        public final String type;
        public final int protocolVersion;
        public final String lectureId;
        public final JSONObject raw;

        // ready
        public final boolean recording;
        public final String state;
        public final String eventId;
        public final String eventType;
        public final String status;
        public final String editId;
        public final String code;
        public final String message;

        // document / sync fields
        public final boolean hasSnapshot;
        public final int baseVersion;
        public final int docVersion;
        public final long ackedAudioSamples;
        public final long recognizedSamples;
        public final long processedSamples;
        public final int replaceFromIndex;
        public final int replaceDeleteCount;
        public final List<DocumentStore.DocSegment> segments;
        public final String transcript;
        public final List<String> ackedEditIds;
        public final List<String> appliedEditIds;
        public final List<String> completedEventIds;

        // done fields
        public final boolean saved;
        public final boolean hasSavedField;
        public final boolean complete;
        public final List<String> issues;
        public final List<JSONObject> gaps;
        public final List<String> failedSegments;

        ServerMessage(String type, int protocolVersion, String lectureId, JSONObject raw,
                      boolean recording, String state, String eventId, String eventType,
                      String status, String editId, String code, String message,
                      boolean hasSnapshot, int baseVersion, int docVersion,
                      long ackedAudioSamples, long recognizedSamples, long processedSamples,
                      int replaceFromIndex, int replaceDeleteCount,
                      List<DocumentStore.DocSegment> segments, String transcript,
                      List<String> ackedEditIds, List<String> appliedEditIds,
                      List<String> completedEventIds,
                      boolean saved, boolean hasSavedField,
                      boolean complete, List<String> issues,
                      List<JSONObject> gaps, List<String> failedSegments) {
            this.type = type;
            this.protocolVersion = protocolVersion;
            this.lectureId = lectureId;
            this.raw = raw;
            this.recording = recording;
            this.state = state;
            this.eventId = eventId;
            this.eventType = eventType;
            this.status = status;
            this.editId = editId;
            this.code = code;
            this.message = message;
            this.hasSnapshot = hasSnapshot;
            this.baseVersion = baseVersion;
            this.docVersion = docVersion;
            this.ackedAudioSamples = ackedAudioSamples;
            this.recognizedSamples = recognizedSamples;
            this.processedSamples = processedSamples;
            this.replaceFromIndex = replaceFromIndex;
            this.replaceDeleteCount = replaceDeleteCount;
            this.segments = segments;
            this.transcript = transcript;
            this.ackedEditIds = ackedEditIds;
            this.appliedEditIds = appliedEditIds;
            this.completedEventIds = completedEventIds;
            this.saved = saved;
            this.hasSavedField = hasSavedField;
            this.complete = complete;
            this.issues = issues;
            this.gaps = gaps;
            this.failedSegments = failedSegments;
        }
    }

    private ProtocolCodec() {
    }

    public static byte[] encodeAudioFrame(long startSample, byte[] pcm) {
        return encodeAudioFrame(startSample, pcm, 0, pcm == null ? 0 : pcm.length);
    }

    public static byte[] encodeAudioFrame(long startSample, byte[] pcm, int offset, int length) {
        if (startSample < 0) {
            throw new IllegalArgumentException("startSample must be >= 0");
        }
        if (pcm == null || offset < 0 || length < 0 || offset > pcm.length - length) {
            throw new IllegalArgumentException("Invalid PCM payload bounds");
        }
        if ((length & 1) != 0) {
            throw new IllegalArgumentException("PCM16 payload length must be even");
        }
        if (length > MAX_AUDIO_CHUNK_BYTES) {
            throw new IllegalArgumentException("Audio chunk exceeds max 32000 bytes: " + length);
        }
        byte[] frame = new byte[ASR2_HEADER_BYTES + length];
        frame[0] = ASR2_MAGIC[0];
        frame[1] = ASR2_MAGIC[1];
        frame[2] = ASR2_MAGIC[2];
        frame[3] = ASR2_MAGIC[3];
        long value = startSample;
        for (int i = 0; i < 8; i++) {
            frame[4 + i] = (byte) (value & 0xFFL);
            value >>>= 8;
        }
        if (length > 0) {
            System.arraycopy(pcm, offset, frame, ASR2_HEADER_BYTES, length);
        }
        return frame;
    }

    public static AudioFrame decodeAudioFrame(byte[] frame) {
        if (frame == null || frame.length < ASR2_HEADER_BYTES) {
            throw new IllegalArgumentException("ASR2 frame too short");
        }
        if (frame[0] != ASR2_MAGIC[0] || frame[1] != ASR2_MAGIC[1]
                || frame[2] != ASR2_MAGIC[2] || frame[3] != ASR2_MAGIC[3]) {
            throw new IllegalArgumentException("Invalid ASR2 magic header");
        }
        int payloadLen = frame.length - ASR2_HEADER_BYTES;
        if (payloadLen > MAX_AUDIO_CHUNK_BYTES) {
            throw new IllegalArgumentException("Audio chunk exceeds max 32000 bytes: " + payloadLen);
        }
        if ((payloadLen & 1) != 0) {
            throw new IllegalArgumentException("ASR2 payload length must be even");
        }
        long startSample = 0;
        for (int i = 7; i >= 0; i--) {
            startSample = (startSample << 8) | (frame[4 + i] & 0xFFL);
        }
        byte[] pcm = new byte[payloadLen];
        if (payloadLen > 0) {
            System.arraycopy(frame, ASR2_HEADER_BYTES, pcm, 0, payloadLen);
        }
        return new AudioFrame(startSample, pcm);
    }

    public static String encodeStart(String lectureId, int lastDocVersion,
                                     long clientAudioSamples, boolean syncOnly) throws JSONException {
        return new JSONObject()
                .put("type", "start")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("sample_rate", SAMPLE_RATE)
                .put("channels", CHANNELS)
                .put("encoding", ENCODING)
                .put("compact_text", true)
                .put("report_progress", true)
                .put("last_doc_version", lastDocVersion)
                .put("client_audio_samples", clientAudioSamples)
                .put("sync_only", syncOnly)
                .toString();
    }

    public static String encodeEdit(String lectureId, String editId, int baseVersion,
                                    List<DiffEngine.EditOp> ops) throws JSONException {
        JSONArray opsArr = new JSONArray();
        for (DiffEngine.EditOp op : ops) {
            opsArr.put(op.toJson());
        }
        return new JSONObject()
                .put("type", "edit")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("edit_id", editId)
                .put("base_version", baseVersion)
                .put("ops", opsArr)
                .toString();
    }

    public static String encodePause(String lectureId, String eventId, long sampleOffset,
                                     String reason, boolean replay) throws JSONException {
        return new JSONObject()
                .put("type", "pause")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("event_id", eventId)
                .put("sample_offset", sampleOffset)
                .put("reason", reason == null ? "manual" : reason)
                .put("replay", replay)
                .toString();
    }

    public static String encodeResume(String lectureId, String eventId, long sampleOffset,
                                      boolean replay) throws JSONException {
        return new JSONObject()
                .put("type", "resume")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("event_id", eventId)
                .put("sample_offset", sampleOffset)
                .put("replay", replay)
                .toString();
    }

    public static String encodeAudioGap(String lectureId, String eventId, long sampleOffset,
                                        long durationMs, String reason) throws JSONException {
        return new JSONObject()
                .put("type", "audio_gap")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("event_id", eventId)
                .put("sample_offset", sampleOffset)
                .put("duration_ms", durationMs)
                .put("reason", reason == null ? "interrupted" : reason)
                .toString();
    }

    public static String encodeSyncRequest(String lectureId, int lastDocVersion) throws JSONException {
        return new JSONObject()
                .put("type", "sync_request")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("last_doc_version", lastDocVersion)
                .toString();
    }

    public static String encodeSave(String lectureId, long finalAudioSamples) throws JSONException {
        return encodeSave(lectureId, finalAudioSamples, false);
    }

    public static String encodeSave(String lectureId, long finalAudioSamples, boolean force) throws JSONException {
        return new JSONObject()
                .put("type", "save")
                .put("protocol_version", PROTOCOL_VERSION)
                .put("lecture_id", lectureId)
                .put("final_audio_samples", finalAudioSamples)
                .put("force", force)
                .toString();
    }

    public static boolean hasMissingAudioIssue(List<String> issues) {
        if (issues == null || issues.isEmpty()) {
            return false;
        }
        for (String issue : issues) {
            if (issue != null && issue.startsWith("missing_audio:")) {
                return true;
            }
        }
        return false;
    }

    public static ServerMessage decodeServerMessage(String json) throws JSONException {
        JSONObject obj = new JSONObject(json);
        String type = obj.getString("type");
        int protocolVersion = obj.optInt("protocol_version", 0);
        String lectureId = obj.optString("lecture_id", "");

        boolean recording = obj.optBoolean("recording", false);
        String state = obj.optString("state", "");
        String eventId = obj.optString("event_id", "");
        String eventType = obj.optString("event_type", "");
        String status = obj.optString("status", "");
        String editId = obj.optString("edit_id", "");
        String code = obj.optString("code", "");
        String message = obj.optString("message", "");

        int baseVersion = obj.optInt("base_version", 0);
        int docVersion = obj.optInt("doc_version", 0);
        long ackedAudioSamples = obj.optLong("acked_audio_samples", -1L);
        long recognizedSamples = obj.optLong("recognized_samples", -1L);
        long processedSamples = obj.optLong("processed_samples", -1L);
        int replaceFromIndex = obj.optInt("replace_from_index", 0);
        int replaceDeleteCount = obj.optInt("replace_delete_count", 0);

        JSONObject payload = "ready".equals(type) && !obj.isNull("snapshot")
                ? obj.getJSONObject("snapshot") : obj;
        docVersion = payload.optInt("doc_version", docVersion);
        boolean hasSegments = !payload.isNull("segments");
        List<DocumentStore.DocSegment> segments = hasSegments
                ? parseSegments(payload.getJSONArray("segments")) : Collections.emptyList();
        String transcript = payload.optString("transcript", obj.optString("transcript", ""));
        boolean hasSnapshot = ("ready".equals(type) || "doc_snapshot".equals(type)
                || "paused".equals(type) || "done".equals(type))
                && (hasSegments || !payload.isNull("transcript"));

        List<String> ackedEditIds = parseStringList(obj.optJSONArray("acked_edit_ids"));
        List<String> appliedEditIds = parseStringList(obj.optJSONArray("applied_edit_ids"));
        List<String> completedEventIds = parseStringList(obj.optJSONArray("completed_event_ids"));

        boolean complete = obj.optBoolean("complete", true);
        List<String> issues = parseIssueList(obj.optJSONArray("issues"));
        boolean hasSavedField = obj.has("saved") && !obj.isNull("saved");
        boolean saved = hasSavedField ? obj.optBoolean("saved", true) : !hasMissingAudioIssue(issues);
        List<JSONObject> gaps = parseObjectList(obj.optJSONArray("gaps"));
        List<String> failedSegments = parseStringList(obj.optJSONArray("failed_segments"));

        return new ServerMessage(
                type, protocolVersion, lectureId, obj,
                recording, state, eventId, eventType,
                status, editId, code, message,
                hasSnapshot, baseVersion, docVersion,
                ackedAudioSamples, recognizedSamples, processedSamples,
                replaceFromIndex, replaceDeleteCount,
                segments, transcript,
                ackedEditIds, appliedEditIds, completedEventIds,
                saved, hasSavedField,
                complete, issues, gaps, failedSegments
        );
    }

    private static List<DocumentStore.DocSegment> parseSegments(JSONArray arr) throws JSONException {
        if (arr == null || arr.length() == 0) {
            return Collections.emptyList();
        }
        List<DocumentStore.DocSegment> list = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            // Dropping an invalid entry would shift every subsequent patch index.
            list.add(DocumentStore.DocSegment.fromJson(arr.getJSONObject(i)));
        }
        return list;
    }

    private static List<String> parseStringList(JSONArray arr) {
        if (arr == null || arr.length() == 0) {
            return Collections.emptyList();
        }
        List<String> list = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            list.add(arr.optString(i, ""));
        }
        return list;
    }

    private static List<String> parseIssueList(JSONArray arr) {
        if (arr == null || arr.length() == 0) {
            return Collections.emptyList();
        }
        List<String> list = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            Object item = arr.opt(i);
            if (item instanceof JSONObject) {
                JSONObject obj = (JSONObject) item;
                String msg = obj.optString("message", obj.optString("code", obj.toString()));
                list.add(msg);
            } else if (item != null) {
                list.add(item.toString());
            }
        }
        return list;
    }

    private static List<JSONObject> parseObjectList(JSONArray arr) {
        if (arr == null || arr.length() == 0) {
            return Collections.emptyList();
        }
        List<JSONObject> list = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            JSONObject obj = arr.optJSONObject(i);
            if (obj != null) {
                list.add(obj);
            }
        }
        return list;
    }
}
