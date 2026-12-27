package moe.pigqwq.classroomasr;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okio.ByteString;

import static org.junit.Assert.*;

/**
 * End-to-end loopback test connecting Android's pure-Java SyncSessionController
 * over real OkHttp WebSocket to the local Python server/asr_server.py v2 endpoint.
 */
public class LoopbackIntegrationTest {
    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    private static File findRepoRoot() {
        File dir = new File(System.getProperty("user.dir", ".")).getAbsoluteFile();
        for (int i = 0; i < 6 && dir != null; i++) {
            if (new File(dir, "server/asr_server.py").isFile()) {
                return dir;
            }
            dir = dir.getParentFile();
        }
        throw new IllegalStateException("Could not locate repo root containing server/asr_server.py");
    }

    private static final class StartedServer implements AutoCloseable {
        final Process process;
        final int port;
        final String token = "android-loopback-token";

        StartedServer(Process process, int port) {
            this.process = process;
            this.port = port;
        }

        String wsUrl() {
            return "ws://127.0.0.1:" + port + "/ws";
        }

        @Override
        public void close() {
            process.destroy();
            try {
                if (!process.waitFor(3, TimeUnit.SECONDS)) {
                    process.destroyForcibly();
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                process.destroyForcibly();
            }
        }
    }

    private static StartedServer startPythonAsrServerV2(File recordingsDir) throws Exception {
        File repoRoot = findRepoRoot();
        File pythonBin = new File(repoRoot, ".venv/bin/python");
        String python = pythonBin.isFile() ? pythonBin.getAbsolutePath() : "python3";

        String script =
                "import asyncio, json, sys, tempfile\n"
                        + "from pathlib import Path\n"
                        + "from unittest.mock import patch\n"
                        + "import websockets\n"
                        + "sys.path.insert(0, sys.argv[1])\n"
                        + "import asr_server\n"
                        + "rec_dir = Path(sys.argv[2])\n"
                        + "rec_dir.mkdir(parents=True, exist_ok=True)\n"
                        + "async def main():\n"
                        + "    cfg = dict(token='android-loopback-token', model='local',\n"
                        + "               min_segment_seconds=0.5, max_segment_seconds=0.5, silence_seconds=0.1)\n"
                        + "    with patch.object(asr_server, 'RECORDINGS', rec_dir), \\\n"
                        + "         patch.object(asr_server, 'CONFIG_PATH', rec_dir / 'config.json'), \\\n"
                        + "         patch.object(asr_server, 'StreamingRecognizer'), \\\n"
                        + "         patch.object(asr_server, 'create_corrector'):\n"
                        + "        app = asr_server.AsrServer(cfg)\n"
                        + "        app.recognizer.recognize.side_effect = lambda s, pcm, final: '求倒数'\n"
                        + "        app.corrector.correct.side_effect = lambda lecture, pcm, *a, **kw: '求倒数'\n"
                        + "        async with websockets.asyncio.server.serve(app.handle, '127.0.0.1', 0, ping_interval=None) as srv:\n"
                        + "            port = srv.sockets[0].getsockname()[1]\n"
                        + "            print(json.dumps({'port': port}), flush=True)\n"
                        + "            await asyncio.Future()\n"
                        + "asyncio.run(main())\n";

        ProcessBuilder pb = new ProcessBuilder(
                python, "-u", "-c", script,
                new File(repoRoot, "server").getAbsolutePath(),
                recordingsDir.getAbsolutePath());
        pb.redirectErrorStream(false);
        Process proc = pb.start();

        BufferedReader stdout = new BufferedReader(new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8));
        String line = stdout.readLine();
        if (line == null) {
            BufferedReader stderr = new BufferedReader(new InputStreamReader(proc.getErrorStream(), StandardCharsets.UTF_8));
            StringBuilder err = new StringBuilder();
            String el;
            while ((el = stderr.readLine()) != null) {
                err.append(el).append('\n');
            }
            proc.destroyForcibly();
            throw new IllegalStateException("Python server failed to start:\n" + err);
        }
        int port = new org.json.JSONObject(line).getInt("port");
        return new StartedServer(proc, port);
    }

    private static byte[] tonePcm(int samples) {
        byte[] pcm = new byte[samples * 2];
        for (int i = 0; i < samples; i++) {
            short v = (short) ((i % 2 == 0) ? 400 : -400);
            pcm[i * 2] = (byte) (v & 0xFF);
            pcm[i * 2 + 1] = (byte) ((v >>> 8) & 0xFF);
        }
        return pcm;
    }

    @Test
    public void fullProtocolV2LoopbackAudioEditDisconnectReplayAndSave() throws Exception {
        File recordingsDir = tmp.newFolder("recordings");
        File spillDir = tmp.newFolder("spill");

        OkHttpClient client = new OkHttpClient.Builder()
                .readTimeout(0, TimeUnit.MILLISECONDS)
                .build();
        ScheduledExecutorService executor = Executors.newSingleThreadScheduledExecutor();

        try (StartedServer server = startPythonAsrServerV2(recordingsDir);
             AudioBacklog backlog = new AudioBacklog(spillDir)) {

            DocumentStore doc = new DocumentStore();
            AtomicReference<WebSocket> socketRef = new AtomicReference<>();
            AtomicReference<ScheduledFuture<?>> reconnectFuture = new AtomicReference<>();
            AtomicReference<SyncSessionController> ctrlRef = new AtomicReference<>();

            CountDownLatch readyLatch = new CountDownLatch(1);
            CountDownLatch textLatch = new CountDownLatch(1);
            CountDownLatch editAckedLatch = new CountDownLatch(1);
            CountDownLatch pausedLatch = new CountDownLatch(1);
            CountDownLatch doneLatch = new CountDownLatch(1);
            AtomicReference<SyncSessionController.SessionSnapshot> lastSnap = new AtomicReference<>();
            AtomicReference<SyncSessionController.SessionSnapshot> firstDraft = new AtomicReference<>();

            SyncSessionController.Transport transport = new SyncSessionController.Transport() {
                @Override
                public void connect(String serverUrl, String token) {
                    int gen = ctrlRef.get().getCurrentConnectionGen();
                    String enc = URLEncoder.encode(token, StandardCharsets.UTF_8);
                    Request req = new Request.Builder().url(serverUrl + "?token=" + enc).build();
                    WebSocket ws = client.newWebSocket(req, new WebSocketListener() {
                        @Override
                        public void onOpen(WebSocket socket, Response response) {
                            ctrlRef.get().onTransportOpen(gen);
                        }

                        @Override
                        public void onMessage(WebSocket socket, String text) {
                            ctrlRef.get().onTransportMessage(gen, text);
                        }

                        @Override
                        public void onFailure(WebSocket socket, Throwable error, Response response) {
                            ctrlRef.get().onTransportFailure(gen, error.getMessage());
                        }

                        @Override
                        public void onClosing(WebSocket socket, int code, String reason) {
                            socket.close(1000, "");
                        }

                        @Override
                        public void onClosed(WebSocket socket, int code, String reason) {
                            ctrlRef.get().onTransportClosed(gen, code, reason);
                        }
                    });
                    WebSocket old = socketRef.getAndSet(ws);
                    if (old != null) {
                        old.cancel();
                    }
                }

                @Override
                public boolean sendText(String json) {
                    WebSocket ws = socketRef.get();
                    return ws != null && ws.send(json);
                }

                @Override
                public boolean sendBinary(byte[] data) {
                    WebSocket ws = socketRef.get();
                    return ws != null && ws.send(ByteString.of(data, 0, data.length));
                }

                @Override
                public void close(int code, String reason) {
                    WebSocket ws = socketRef.getAndSet(null);
                    if (ws != null) {
                        ws.close(code, reason);
                    }
                }
            };

            SyncSessionController.Scheduler scheduler = new SyncSessionController.Scheduler() {
                @Override
                public void scheduleReconnect(long delayMillis, Runnable task) {
                    if (executor.isShutdown()) {
                        return;
                    }
                    ScheduledFuture<?> prev = reconnectFuture.getAndSet(
                            executor.schedule(task, Math.min(delayMillis, 250L), TimeUnit.MILLISECONDS));
                    if (prev != null) {
                        prev.cancel(false);
                    }
                }

                @Override
                public void cancelReconnect() {
                    ScheduledFuture<?> prev = reconnectFuture.getAndSet(null);
                    if (prev != null) {
                        prev.cancel(false);
                    }
                }
            };

            SyncSessionController ctrl = new SyncSessionController(
                    backlog, doc, transport, System::currentTimeMillis, scheduler);
            ctrlRef.set(ctrl);
            ctrl.setListener(new SyncSessionController.Listener() {
                @Override
                public void onSnapshotChanged(SyncSessionController.SessionSnapshot snapshot) {
                    lastSnap.set(snapshot);
                    if (snapshot.ready) {
                        readyLatch.countDown();
                    }
                    if (snapshot.displayedText.contains("求倒数") && firstDraft.compareAndSet(null, snapshot)) {
                        textLatch.countDown();
                    }
                    if (snapshot.displayedText.contains("求导数") && snapshot.pendingEditCount == 0) {
                        editAckedLatch.countDown();
                    }
                    if (snapshot.sessionState == SyncSessionController.SessionState.PAUSED
                            && snapshot.ready && snapshot.pendingEventCount == 0) {
                        pausedLatch.countDown();
                    }
                    if (snapshot.sessionState == SyncSessionController.SessionState.DONE) {
                        doneLatch.countDown();
                    }
                }

                @Override
                public void onNotice(String message) {
                }
            });

            // 1. Start session over real OkHttp WS.
            assertTrue(ctrl.startNewLecture(server.wsUrl(), server.token, "lec_android_e2e"));
            assertTrue("Expected server ready", readyLatch.await(5, TimeUnit.SECONDS));

            // 2. Send 0.6s PCM16 audio (> 0.5s segment cut) and wait for ASR draft/corrected text.
            byte[] chunk = tonePcm(9600);
            ctrl.onAudioCaptured(chunk, 0, chunk.length);
            assertTrue("Expected transcript containing 求倒数", textLatch.await(5, TimeUnit.SECONDS));

            // 3. Simulate abrupt disconnect, keep recording offline, edit text offline, then let reconnect replay.
            WebSocket active = socketRef.get();
            assertNotNull(active);
            active.cancel();
            ctrl.onAudioCaptured(chunk, 0, chunk.length);
            // As in MainActivity, commit against the exact draft the user saw.
            // A second recognizer callback may have expanded it while the socket closed.
            SyncSessionController.SessionSnapshot draft = firstDraft.get();
            String edited = draft.displayedText.replaceFirst("求倒数", "求导数");
            DocumentStore.PendingEdit edit = ctrl.submitLocalEdit(draft.docVersion, draft.displayedText, edited);
            assertNotNull(edit);
            assertEquals("倒", edit.ops.get(0).oldText);
            assertEquals("导", edit.ops.get(0).newText);
            assertTrue("Expected offline edit to stay visible and get acked after reconnect",
                    editAckedLatch.await(8, TimeUnit.SECONDS));

            // 4. Pause & save.
            ctrl.pause("manual");
            assertTrue("Expected paused state", pausedLatch.await(5, TimeUnit.SECONDS));
            ctrl.requestSave();
            assertTrue("Expected done state", doneLatch.await(8, TimeUnit.SECONDS));

            SyncSessionController.SessionSnapshot finalSnap = lastSnap.get();
            assertNotNull(finalSnap);
            assertTrue("Final transcript should preserve user edit 求导数, got: " + finalSnap.displayedText,
                    finalSnap.displayedText.contains("求导数"));
            assertTrue("Save should be complete with no gaps/failures: "
                    + SyncSessionController.formatWarningSummary(finalSnap), finalSnap.saveComplete);
            assertEquals(19200L, finalSnap.ackedAudioSamples);
        } finally {
            executor.shutdownNow();
            client.dispatcher().executorService().shutdown();
            client.connectionPool().evictAll();
        }
    }

    private static StartedServer startLostDoneMockServer() throws Exception {
        File repoRoot = findRepoRoot();
        File pythonBin = new File(repoRoot, ".venv/bin/python");
        String python = pythonBin.isFile() ? pythonBin.getAbsolutePath() : "python3";

        String script =
                "import asyncio, json\n"
                        + "import websockets.asyncio.server\n"
                        + "state = {'conn': 0, 'saved': False}\n"
                        + "async def handle(ws):\n"
                        + "    state['conn'] += 1\n"
                        + "    conn = state['conn']\n"
                        + "    async for raw in ws:\n"
                        + "        if not isinstance(raw, str): continue\n"
                        + "        msg = json.loads(raw)\n"
                        + "        t = msg.get('type')\n"
                        + "        lid = msg.get('lecture_id', 'lec_lost_e2e')\n"
                        + "        if t == 'start':\n"
                        + "            await ws.send(json.dumps({\n"
                        + "                'type': 'ready', 'protocol_version': 2, 'lecture_id': lid,\n"
                        + "                'recording': not state['saved'],\n"
                        + "                'state': 'saved' if state['saved'] else 'recording',\n"
                        + "                'acked_audio_samples': 0, 'recognized_samples': 0,\n"
                        + "                'doc_version': 1,\n"
                        + "                'snapshot': {'doc_version': 1, 'segments': [\n"
                        + "                    {'id': 's1', 'text': '求导数', 'state': 'finalized', 'kind': 'speech',\n"
                        + "                     'sample_start': 0, 'sample_end': 0, 'asr_version': 1, 'uncertain': False}\n"
                        + "                ], 'transcript': '求导数'}\n"
                        + "            }))\n"
                        + "        elif t == 'save':\n"
                        + "            if conn == 1:\n"
                        + "                state['saved'] = True\n"
                        + "                await ws.close(1011, 'simulated drop before done')\n"
                        + "                return\n"
                        + "            await ws.send(json.dumps({\n"
                        + "                'type': 'done', 'protocol_version': 2, 'lecture_id': lid,\n"
                        + "                'doc_version': 1, 'acked_audio_samples': 0, 'recognized_samples': 0,\n"
                        + "                'segments': [{'id': 's1', 'text': '求导数', 'state': 'finalized', 'kind': 'speech',\n"
                        + "                              'sample_start': 0, 'sample_end': 0, 'asr_version': 1, 'uncertain': False}],\n"
                        + "                'transcript': '求导数', 'saved': True, 'complete': True, 'issues': []\n"
                        + "            }))\n"
                        + "async def main():\n"
                        + "    async with websockets.asyncio.server.serve(handle, '127.0.0.1', 0, ping_interval=None) as srv:\n"
                        + "        print(json.dumps({'port': srv.sockets[0].getsockname()[1]}), flush=True)\n"
                        + "        await asyncio.Future()\n"
                        + "asyncio.run(main())\n";

        ProcessBuilder pb = new ProcessBuilder(python, "-u", "-c", script);
        pb.redirectErrorStream(false);
        Process proc = pb.start();
        BufferedReader stdout = new BufferedReader(new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8));
        String line = stdout.readLine();
        if (line == null) {
            BufferedReader stderr = new BufferedReader(new InputStreamReader(proc.getErrorStream(), StandardCharsets.UTF_8));
            StringBuilder err = new StringBuilder();
            String el;
            while ((el = stderr.readLine()) != null) {
                err.append(el).append('\n');
            }
            proc.destroyForcibly();
            throw new IllegalStateException("Mock lost-done server failed to start:\n" + err);
        }
        int port = new org.json.JSONObject(line).getInt("port");
        return new StartedServer(proc, port);
    }

    @Test
    public void lostDoneReconnectLoopbackCompletesIdempotentSave() throws Exception {
        File spillDir = tmp.newFolder("spill_lost_done");
        OkHttpClient client = new OkHttpClient.Builder().readTimeout(0, TimeUnit.MILLISECONDS).build();
        ScheduledExecutorService executor = Executors.newSingleThreadScheduledExecutor();

        try (StartedServer server = startLostDoneMockServer();
             AudioBacklog backlog = new AudioBacklog(spillDir)) {

            DocumentStore doc = new DocumentStore();
            AtomicReference<WebSocket> socketRef = new AtomicReference<>();
            AtomicReference<ScheduledFuture<?>> reconnectFuture = new AtomicReference<>();
            AtomicReference<SyncSessionController> ctrlRef = new AtomicReference<>();
            CountDownLatch readyLatch = new CountDownLatch(1);
            CountDownLatch doneLatch = new CountDownLatch(1);
            AtomicReference<SyncSessionController.SessionSnapshot> lastSnap = new AtomicReference<>();

            SyncSessionController.Transport transport = new SyncSessionController.Transport() {
                @Override
                public void connect(String serverUrl, String token) {
                    int gen = ctrlRef.get().getCurrentConnectionGen();
                    Request req = new Request.Builder().url(serverUrl + "?token=" + token).build();
                    WebSocket ws = client.newWebSocket(req, new WebSocketListener() {
                        @Override
                        public void onOpen(WebSocket socket, Response response) {
                            ctrlRef.get().onTransportOpen(gen);
                        }

                        @Override
                        public void onMessage(WebSocket socket, String text) {
                            ctrlRef.get().onTransportMessage(gen, text);
                        }

                        @Override
                        public void onFailure(WebSocket socket, Throwable error, Response response) {
                            ctrlRef.get().onTransportFailure(gen, error.getMessage());
                        }

                        @Override
                        public void onClosing(WebSocket socket, int code, String reason) {
                            socket.close(1000, "");
                        }

                        @Override
                        public void onClosed(WebSocket socket, int code, String reason) {
                            ctrlRef.get().onTransportClosed(gen, code, reason);
                        }
                    });
                    WebSocket old = socketRef.getAndSet(ws);
                    if (old != null) old.cancel();
                }

                @Override
                public boolean sendText(String json) {
                    WebSocket ws = socketRef.get();
                    return ws != null && ws.send(json);
                }

                @Override
                public boolean sendBinary(byte[] data) {
                    WebSocket ws = socketRef.get();
                    return ws != null && ws.send(ByteString.of(data, 0, data.length));
                }

                @Override
                public void close(int code, String reason) {
                    WebSocket ws = socketRef.getAndSet(null);
                    if (ws != null) ws.close(code, reason);
                }
            };

            SyncSessionController.Scheduler scheduler = new SyncSessionController.Scheduler() {
                @Override
                public void scheduleReconnect(long delayMillis, Runnable task) {
                    if (executor.isShutdown()) {
                        return;
                    }
                    ScheduledFuture<?> prev = reconnectFuture.getAndSet(
                            executor.schedule(task, Math.min(delayMillis, 200L), TimeUnit.MILLISECONDS));
                    if (prev != null) prev.cancel(false);
                }

                @Override
                public void cancelReconnect() {
                    ScheduledFuture<?> prev = reconnectFuture.getAndSet(null);
                    if (prev != null) prev.cancel(false);
                }
            };

            SyncSessionController ctrl = new SyncSessionController(
                    backlog, doc, transport, System::currentTimeMillis, scheduler);
            ctrlRef.set(ctrl);
            ctrl.setListener(new SyncSessionController.Listener() {
                @Override
                public void onSnapshotChanged(SyncSessionController.SessionSnapshot snapshot) {
                    lastSnap.set(snapshot);
                    if (snapshot.ready) readyLatch.countDown();
                    if (snapshot.sessionState == SyncSessionController.SessionState.DONE) doneLatch.countDown();
                }

                @Override
                public void onNotice(String message) {
                }
            });

            assertTrue(ctrl.startNewLecture(server.wsUrl(), server.token, "lec_lost_e2e"));
            assertTrue("Expected initial ready", readyLatch.await(5, TimeUnit.SECONDS));

            // Request save -> server saves & drops socket before done -> reconnect sees ready.state="saved"
            // -> client resets saveSent, retries idempotent save, completes DONE.
            ctrl.requestSave();
            assertTrue("Expected DONE after reconnect retry", doneLatch.await(8, TimeUnit.SECONDS));
            SyncSessionController.SessionSnapshot finalSnap = lastSnap.get();
            assertEquals(SyncSessionController.SessionState.DONE, finalSnap.sessionState);
            assertTrue(finalSnap.saveComplete);
            assertEquals("求导数", finalSnap.displayedText);
        } finally {
            executor.shutdownNow();
            client.dispatcher().executorService().shutdown();
            client.connectionPool().evictAll();
        }
    }
}
