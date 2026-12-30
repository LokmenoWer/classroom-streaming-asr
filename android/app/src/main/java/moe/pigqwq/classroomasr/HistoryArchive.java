package moe.pigqwq.classroomasr;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/** App-private text snapshots. Files contain no bearer token or audio. */
final class HistoryArchive {
    private static final Object LOCK = new Object();
    private final File directory;

    HistoryArchive(File noBackupDirectory, String url, String token) {
        directory = new File(new File(noBackupDirectory, "lecture-history"), digest(url.trim() + "\0" + token.trim()));
    }

    private static String digest(String input) {
        try {
            byte[] hash = MessageDigest.getInstance("SHA-256").digest(input.getBytes(StandardCharsets.UTF_8));
            StringBuilder key = new StringBuilder();
            for (byte value : hash) {
                key.append(Character.forDigit((value >>> 4) & 15, 16)).append(Character.forDigit(value & 15, 16));
            }
            return key.toString();
        } catch (NoSuchAlgorithmException unavailable) {
            throw new AssertionError(unavailable);
        }
    }

    private File path(String id) { return new File(directory, digest(id) + ".json"); }

    boolean has(String id) { return path(id).isFile(); }

    void remove(String id) throws IOException {
        synchronized (LOCK) { Files.deleteIfExists(path(id).toPath()); }
    }

    void clear() throws IOException {
        synchronized (LOCK) {
            File[] files = directory.listFiles();
            if (files == null && directory.exists()) throw new IOException();
            if (files != null) for (File file : files) {
                if (file.getName().endsWith(".json")) Files.deleteIfExists(file.toPath());
            }
        }
    }

    void save(HistoryData.Detail detail) throws IOException {
        synchronized (LOCK) {
            if (detail.item.trashed) { remove(detail.item.id); return; }
            if (detail.item.unfinished) throw new IOException();
            Files.createDirectories(directory.toPath());
            byte[] bytes = detail.source.toString().getBytes(StandardCharsets.UTF_8);
            if (bytes.length > HistoryData.MAX_MESSAGE) throw new IOException();
            File temp = File.createTempFile(".history-", ".tmp", directory);
            try {
                Files.write(temp.toPath(), bytes);
                Files.move(temp.toPath(), path(detail.item.id).toPath(), StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } finally {
                Files.deleteIfExists(temp.toPath());
            }
        }
    }

    void saveReceipt(SyncSessionController.SessionSnapshot snapshot) throws IOException, JSONException {
        synchronized (LOCK) {
            if (!has(snapshot.lectureId)) save(receipt(snapshot));
        }
    }

    private HistoryData.Detail load(File file, String id) throws IOException, JSONException {
        if (file.length() > HistoryData.MAX_MESSAGE || Files.isSymbolicLink(file.toPath())) throw new IOException();
        String text = new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
        HistoryData.Detail detail = new HistoryData.Detail(new JSONObject(text), id);
        if (!file.equals(path(detail.item.id)) || detail.item.trashed || detail.item.unfinished) throw new IOException();
        return detail;
    }

    HistoryData.Detail read(String id) throws IOException, JSONException { return load(path(id), id); }

    HistoryData.Page search(String query) throws IOException {
        String term = query.toLowerCase(Locale.ROOT);
        List<HistoryData.Item> rows = new ArrayList<>();
        int skipped = 0;
        File[] files = directory.listFiles();
        if (files == null && directory.exists()) throw new IOException();
        if (files != null) for (File file : files) {
            if (Thread.currentThread().isInterrupted()) throw new java.io.InterruptedIOException();
            if (!file.getName().endsWith(".json")) continue;
            try {
                HistoryData.Detail detail = load(file, null);
                if (term.isEmpty() || detail.item.title.toLowerCase(Locale.ROOT).contains(term)
                        || detail.text.toLowerCase(Locale.ROOT).contains(term)
                        || detail.note.toLowerCase(Locale.ROOT).contains(term)) rows.add(detail.item);
            } catch (IOException | JSONException damaged) { skipped++; }
        }
        rows.sort(Comparator.comparingLong((HistoryData.Item i) -> i.when).thenComparing(i -> i.id).reversed());
        return new HistoryData.Page(rows, skipped);
    }

    /** Save the actual acknowledged draft, even when connected to a pre-library server. */
    static HistoryData.Detail receipt(SyncSessionController.SessionSnapshot done) throws JSONException {
        if (!done.serverSaved || done.sessionState != SyncSessionController.SessionState.DONE
                || done.lectureId.isEmpty()) throw new JSONException("Unconfirmed recording");
        long stamp = done.startedAtMillis > 0 ? done.startedAtMillis : System.currentTimeMillis();
        String title = Instant.ofEpochMilli(stamp).atZone(ZoneId.systemDefault())
                .format(DateTimeFormatter.ofPattern("MM月dd日 HH:mm", Locale.CHINA)) + " 课堂转录";
        String text = done.displayedText;
        long duration = Math.max(done.totalCapturedSamples, done.ackedAudioSamples);
        JSONArray segments = new JSONArray();
        StringBuilder rendered = new StringBuilder();
        for (DocumentStore.DocSegment part : done.segments) {
            rendered.append(part.text);
            segments.put(new JSONObject().put("id", part.id).put("kind", part.kind).put("text", part.text)
                    .put("sample_start", part.sampleStart).put("sample_end", part.sampleEnd)
                    .put("failed", done.failedSegments.contains(part.id)).put("edited", false));
        }
        if (!text.contentEquals(rendered)) {
            segments = new JSONArray().put(new JSONObject().put("id", "saved").put("kind", "speech")
                    .put("text", text).put("sample_start", 0).put("sample_end", duration)
                    .put("failed", !done.failedSegments.isEmpty()).put("edited", true));
        }
        int count = text.codePointCount(0, text.length());
        String preview = text.substring(0, text.offsetByCodePoints(0, Math.min(100, count)));
        JSONObject row = new JSONObject().put("lecture_id", done.lectureId).put("revision", "local")
                .put("title", title).put("recorded_at_ms", stamp).put("duration_samples", duration)
                .put("audio_samples", 0).put("state", "saved").put("starred", false).put("trashed", false)
                .put("complete", done.saveComplete).put("char_count", count).put("preview", preview)
                .put("doc_version", done.docVersion).put("can_edit", false).put("can_organize", false);
        return new HistoryData.Detail(new JSONObject().put("item", row).put("segments", segments)
                .put("issues", new JSONArray(done.incompleteIssues)).put("note", ""), done.lectureId);
    }
}
