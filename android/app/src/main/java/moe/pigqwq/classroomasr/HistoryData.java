package moe.pigqwq.classroomasr;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/** Shared, bounded library format for server responses and local text receipts. */
final class HistoryData {
    static final int RATE = 16_000;
    static final long MAX_WAV = (0xffffffffL - 36) / 2;
    static final int MAX_MESSAGE = 8 * 1024 * 1024;
    static final String[] FILTERS = {"all", "starred", "incomplete", "local", "unfinished", "trash"};

    private HistoryData() {}

    static final class Item {
        final String id, revision, title, state, preview;
        final long when, duration, audio;
        final int characters, version;
        final boolean starred, trashed, incomplete, unfinished, organize, edit;

        Item(JSONObject o) throws JSONException {
            id = o.getString("lecture_id");
            revision = o.getString("revision");
            title = o.getString("title");
            state = o.getString("state");
            preview = o.getString("preview");
            when = o.getLong("recorded_at_ms");
            duration = o.getLong("duration_samples");
            audio = o.getLong("audio_samples");
            characters = o.getInt("char_count");
            version = o.getInt("doc_version");
            starred = o.getBoolean("starred");
            trashed = o.getBoolean("trashed");
            incomplete = !o.isNull("complete") && !o.getBoolean("complete");
            unfinished = "recording".equals(state) || "paused".equals(state);
            organize = o.getBoolean("can_organize") && !unfinished;
            edit = o.getBoolean("can_edit") && "saved".equals(state) && !trashed;
            require(id.matches("[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}") && !id.contains("..")
                    && !revision.isEmpty() && revision.length() <= 128
                    && !title.isEmpty() && title.length() <= 160 && preview.length() <= 400
                    && (unfinished || "saved".equals(state) || "legacy".equals(state))
                    && when >= 0 && when <= 253402300799000L
                    && duration >= audio && duration <= (1L << 40) && audio >= 0 && audio <= MAX_WAV
                    && characters >= 0 && version >= 0);
        }

        String date() {
            return Instant.ofEpochMilli(when).atZone(ZoneId.systemDefault())
                    .format(DateTimeFormatter.ofPattern("yyyy年M月d日 HH:mm", Locale.CHINA));
        }

        String status() {
            if (trashed) return "回收站";
            if (unfinished) return "未结束";
            if (incomplete) return "待核对";
            if ("legacy".equals(state)) return "早期录音";
            return characters + " 字";
        }

        String info() { return date() + "  ·  " + clock(duration) + "  ·  " + status(); }
    }

    static final class Part {
        final String id, text;
        final long start, end;
        final boolean failed, edited, speech;

        Part(JSONObject o) throws JSONException {
            id = o.getString("id");
            text = o.getString("text");
            start = o.getLong("sample_start");
            end = o.getLong("sample_end");
            failed = o.getBoolean("failed");
            edited = o.getBoolean("edited");
            String kind = o.getString("kind");
            speech = "speech".equals(kind);
            require(!id.isEmpty() && id.length() <= 128 && start >= 0 && end >= start
                    && end <= (1L << 40) && (speech || "break".equals(kind)));
        }

        boolean visible() { return speech && (failed || edited || !text.isEmpty()); }
    }

    static final class Page {
        final List<Item> rows = new ArrayList<>();
        final int total, skipped;
        final String cursor;

        Page(JSONObject o, int limit) throws JSONException {
            total = o.getInt("total");
            skipped = o.getInt("skipped");
            cursor = o.getString("next_cursor");
            JSONArray items = o.getJSONArray("items");
            require(skipped >= 0 && total >= items.length() && items.length() <= limit && cursor.length() <= 200);
            Set<String> ids = new HashSet<>();
            for (int i = 0; i < items.length(); i++) {
                Item item = new Item(items.getJSONObject(i));
                require(ids.add(item.id));
                rows.add(item);
            }
        }

        Page(List<Item> local, int damaged) {
            rows.addAll(local);
            total = rows.size();
            cursor = "";
            skipped = damaged;
        }
    }

    static final class Detail {
        final Item item;
        final List<Part> parts = new ArrayList<>();
        final String text, note, warning;
        final JSONObject source;

        Detail(JSONObject o, String expected) throws JSONException {
            source = o;
            item = new Item(o.getJSONObject("item"));
            require(expected == null || expected.equals(item.id));
            note = o.getString("note");
            require(note.length() <= 8000);
            JSONArray segments = o.getJSONArray("segments");
            Set<String> ids = new HashSet<>();
            StringBuilder all = new StringBuilder();
            for (int i = 0; i < segments.length(); i++) {
                Part part = new Part(segments.getJSONObject(i));
                require(ids.add(part.id));
                parts.add(part);
                all.append(part.text);
            }
            text = all.toString();
            JSONArray issues = o.getJSONArray("issues");
            List<String> messages = new ArrayList<>();
            for (int i = 0; i < issues.length(); i++) {
                String value = SyncSessionController.formatIssue(issues.getString(i));
                if (!value.isEmpty()) messages.add(value);
            }
            if (messages.isEmpty() && item.incomplete) messages.add("部分片段需要核对");
            warning = String.join("。", messages);
        }

        String subtitles() {
            StringBuilder result = new StringBuilder();
            int count = 0;
            for (Part p : parts) {
                if (!p.speech || p.end <= p.start || p.text.trim().isEmpty()) continue;
                result.append(++count).append('\n').append(srt(p.start)).append(" --> ").append(srt(p.end))
                        .append('\n').append(p.text.replaceAll("[\\r\\n]+", " ")).append("\n\n");
            }
            return result.toString();
        }
    }

    static String clock(long samples) {
        long sec = Math.max(0, samples) / RATE;
        String hh = sec >= 3600 ? (sec / 3600) + ":" : "";
        return hh + String.format(Locale.ROOT, "%02d:%02d", sec / 60 % 60, sec % 60);
    }

    static String srt(long samples) {
        long ms = samples / 16;
        return String.format(Locale.ROOT, "%02d:%02d:%02d,%03d", ms / 3600000, ms / 60000 % 60,
                ms / 1000 % 60, ms % 1000);
    }

    static byte[] header(long samples) {
        if (samples < 0 || samples > MAX_WAV) throw new IllegalArgumentException();
        int bytes = (int) (samples * 2);
        return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
                .putInt(0x46464952).putInt(36 + bytes).putInt(0x45564157).putInt(0x20746d66)
                .putInt(16).putShort((short) 1).putShort((short) 1).putInt(RATE).putInt(RATE * 2)
                .putShort((short) 2).putShort((short) 16).putInt(0x61746164).putInt(bytes).array();
    }

    private static void require(boolean ok) throws JSONException {
        if (!ok) throw new JSONException("Invalid history response");
    }
}
