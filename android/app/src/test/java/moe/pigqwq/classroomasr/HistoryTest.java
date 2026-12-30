package moe.pigqwq.classroomasr;

import org.json.JSONException;
import org.json.JSONObject;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.Assert.*;

public class HistoryTest {
    @Rule public TemporaryFolder temp = new TemporaryFolder();

    @Test public void rangeChecksAndDates() {
        assertEquals("00:59", HistoryData.clock(959999));
        assertEquals("1:00:03", HistoryData.clock(3603 * 16000));
        assertEquals("00:01:02,003", HistoryData.srt(62003 * 16));
        assertEquals("RIFF", new String(HistoryData.header(0), 0, 4, StandardCharsets.US_ASCII));
        assertThrows(IllegalArgumentException.class, () -> HistoryData.header(HistoryData.MAX_WAV + 1));
        assertThrows(JSONException.class, () -> new HistoryData.Page(new JSONObject(), 5));
    }

    @Test public void addressHasOneEncodedToken() {
        okhttp3.HttpUrl url = HistoryClient.authenticated("wss://example.org/ws?token=old&mode=1", "a+b &中").url();
        assertEquals("https", url.scheme());
        assertEquals("a+b &中", url.queryParameter("token"));
        assertEquals(1, url.queryParameterValues("token").size());
        assertEquals("1", url.queryParameter("mode"));
        for (String bad : Arrays.asList("file:///tmp/test", "http://127.0.0.1/ws", "ws://u:p@localhost/ws",
                "ws://localhost/other", "ws://YOUR_SERVER_IP:14514/ws", "ws://localhost/ws#abc")) {
            assertThrows(IllegalArgumentException.class, () -> HistoryClient.authenticated(bad, "secret"));
        }
    }

    private static File root() {
        File dir = new File(System.getProperty("user.dir", ".")).getAbsoluteFile();
        while (dir != null && !new File(dir, "server/tests/history_fixture.py").isFile()) dir = dir.getParentFile();
        if (dir == null) throw new IllegalStateException();
        return dir;
    }

    @Test(timeout = 40000) public void pythonServerRoundTripAndOfflineCache() throws Exception {
        File repo = root(), server = temp.newFolder("server"), phone = temp.newFolder("app");
        File python = new File(repo, ".venv/bin/python");
        String command = python.isFile() ? python.getAbsolutePath() : "python3";
        Process process = new ProcessBuilder(command, "-u", "server/tests/history_fixture.py", server.getAbsolutePath())
                .directory(repo).redirectErrorStream(true).redirectOutput(temp.newFile("fixture.log")).start();
        try {
            File port = new File(server, "port");
            for (int i = 0; i < 200 && port.length() == 0 && process.isAlive(); i++) Thread.sleep(50);
            assertTrue("Loopback fixture did not start", port.length() > 0);
            String url = "ws://127.0.0.1:" + new String(Files.readAllBytes(port.toPath()), StandardCharsets.UTF_8) + "/ws";
            String token = "library-test-only";
            try (HistoryClient client = new HistoryClient(url, token);
                 HistoryClient other = new HistoryClient(url, "wrong")) {
                assertEquals("auth", assertThrows(HistoryClient.Problem.class,
                        () -> other.list("", "all", "", 1)).code);
                HistoryData.Page page = client.list("", "all", "", 2);
                assertEquals(4, page.total);
                assertEquals(2, page.rows.size());
                assertFalse(page.cursor.isEmpty());
                assertEquals(2, client.list("", "all", page.cursor, 2).rows.size());
                assertEquals(1, client.list("", "starred", "", 10).rows.size());
                assertEquals(1, client.list("", "incomplete", "", 10).rows.size());
                HistoryData.Item item = client.list("齿距", "all", "", 5).rows.get(0);
                assertEquals("lec_gear", item.id);
                HistoryData.Detail detail = client.read(item.id);
                assertEquals(3, detail.parts.size());
                assertTrue(detail.subtitles().contains("00:00:12,000 --> 00:00:24,000"));
                assertArrayEquals(new byte[]{-3, -1, 3, 0}, client.audio(item, 1, 2));
                assertEquals(6, client.audio(item, item.audio - 3, 1000).length);
                assertThrows(HistoryClient.Problem.class, () -> client.audio(item, -1, 1));
                AtomicInteger progress = new AtomicInteger();
                ByteArrayOutputStream output = new ByteArrayOutputStream();
                client.exportWave(item, output, progress::set);
                assertEquals(100, progress.get());
                byte[] original = Files.readAllBytes(new File(server, "lec_gear.wav").toPath());
                assertArrayEquals(original, output.toByteArray());
                HistoryData.Detail changed = client.update(item, new JSONObject().put("title", "测试 ⚙️").put("note", "Final"));
                assertEquals("stale", assertThrows(HistoryClient.Problem.class,
                        () -> client.update(item, new JSONObject().put("trashed", true))).code);
                HistoryData.Detail edited = client.edit(changed.item, changed.parts.get(1).id, "校订结果");
                assertTrue(edited.text.contains("校订结果"));
                assertEquals("Final", edited.note);
                assertTrue(edited.parts.get(1).edited);
                HistoryArchive cache = new HistoryArchive(phone, url, token);
                cache.save(edited);
                assertEquals(1, cache.search("fInAl").total);
                assertEquals(0, new HistoryArchive(phone, url, "changed").search("").total);
                assertEquals(edited.text, cache.read(item.id).text);
                assertFalse(cache.read(item.id).source.toString().contains(token));
                HistoryData.Detail trash = client.update(edited.item, new JSONObject().put("trashed", true));
                cache.save(trash);
                assertFalse(cache.has(item.id));
                assertEquals(1, client.list("", "trash", "", 5).total);
                HistoryData.Detail restored = client.update(trash.item, new JSONObject().put("trashed", false));
                assertEquals(edited.text, restored.text);
                assertArrayEquals(original, Files.readAllBytes(new File(server, "lec_gear.wav").toPath()));
                cache.save(restored);
                cache.clear();
                assertEquals(0, cache.search("").total);
            }
        } finally {
            process.destroy();
            if (!process.waitFor(3, TimeUnit.SECONDS)) process.destroyForcibly();
        }
    }
}
