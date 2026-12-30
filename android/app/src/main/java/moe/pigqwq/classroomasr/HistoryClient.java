package moe.pigqwq.classroomasr;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.Closeable;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.IntConsumer;

import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okio.ByteString;

/** One in-flight request per connection. Only used from background executors. */
final class HistoryClient implements Closeable {
    private static final OkHttpClient NETWORK = new OkHttpClient.Builder()
            .followRedirects(false).followSslRedirects(false).connectTimeout(8, TimeUnit.SECONDS)
            .pingInterval(20, TimeUnit.SECONDS).build();
    private final Request request;
    private final Object connectionLock = new Object();
    private Channel channel;
    private boolean closed;

    static final class Problem extends IOException {
        final String code;
        Problem(String code, String text) { super(text); this.code = code; }
    }

    static String message(Exception error) {
        if (error instanceof Problem) return error.getMessage();
        if (error instanceof JSONException) return "电脑返回的文稿格式异常，请刷新或更新服务端。";
        if (error instanceof InterruptedIOException) return "操作已取消";
        return "操作未完成，请检查网络、电脑服务和可用空间。";
    }

    static Request authenticated(String url, String token) {
        if (url == null || (!url.startsWith("ws://") && !url.startsWith("wss://")) || token == null
                || token.trim().isEmpty() || token.startsWith("replace-")) throw new IllegalArgumentException();
        HttpUrl address = new Request.Builder().url(url).build().url();
        if (!"/ws".equals(address.encodedPath()) || address.fragment() != null || !address.username().isEmpty()
                || !address.password().isEmpty() || "your_server_ip".equalsIgnoreCase(address.host())) {
            throw new IllegalArgumentException();
        }
        HttpUrl target = address.newBuilder().setQueryParameter("token", token.trim()).build();
        return new Request.Builder().url(target).build();
    }

    HistoryClient(String url, String token) {
        Request target;
        try { target = authenticated(url, token); } catch (IllegalArgumentException bad) { target = null; }
        request = target;
    }

    HistoryData.Page list(String query, String filter, String cursor, int limit) throws IOException, JSONException {
        return new HistoryData.Page(json(operation("list").put("query", query).put("filter", filter)
                .put("cursor", cursor).put("limit", limit)), limit);
    }

    HistoryData.Detail read(String id) throws IOException, JSONException {
        return new HistoryData.Detail(json(operation("read").put("lecture_id", id)), id);
    }

    HistoryData.Detail update(HistoryData.Item item, JSONObject changes) throws IOException, JSONException {
        return new HistoryData.Detail(json(target("update", item).put("changes", changes)), item.id);
    }

    HistoryData.Detail edit(HistoryData.Item item, String segment, String text) throws IOException, JSONException {
        return new HistoryData.Detail(json(target("edit", item).put("segment_id", segment).put("text", text)), item.id);
    }

    byte[] audio(HistoryData.Item item, long start, int count) throws IOException, JSONException {
        if (start < 0 || start >= item.audio || count < 1 || count > HistoryData.RATE * 30) throw invalidAudio();
        Object frame = exchange(target("audio", item).put("start_sample", start).put("samples", count));
        if (!(frame instanceof ByteString)) throw invalidAudio();
        ByteString wav = (ByteString) frame;
        int expected = (int) Math.min(count, item.audio - start);
        if (wav.size() != 44 + expected * 2 || !Arrays.equals(HistoryData.header(expected),
                wav.substring(0, 44).toByteArray())) throw invalidAudio();
        return wav.substring(44).toByteArray();
    }

    void exportWave(HistoryData.Item item, OutputStream out, IntConsumer progress) throws IOException, JSONException {
        if (item.audio <= 0) throw invalidAudio();
        out.write(HistoryData.header(item.audio));
        long start = 0;
        while (start < item.audio) {
            if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
            byte[] pcm = audio(item, start, HistoryData.RATE * 30);
            out.write(pcm);
            start += pcm.length / 2;
            progress.accept((int) (100 * start / item.audio));
        }
    }

    private static Problem invalidAudio() { return new Problem("audio", "录音数据异常，请刷新会话后再试。"); }

    private static JSONObject operation(String op) throws JSONException {
        return new JSONObject().put("type", "history").put("protocol_version", 2).put("op", op);
    }

    private static JSONObject target(String op, HistoryData.Item item) throws JSONException {
        return operation(op).put("lecture_id", item.id).put("revision", item.revision);
    }

    private JSONObject json(JSONObject packet) throws IOException, JSONException {
        Object value = exchange(packet);
        if (value instanceof JSONObject) return (JSONObject) value;
        throw new JSONException("Unexpected binary result");
    }

    private Channel open() throws IOException {
        synchronized (connectionLock) {
            if (closed) throw new InterruptedIOException();
            if (request == null) throw new Problem("settings", "请先在服务器设置中填写电脑地址和访问令牌。");
            if (channel == null) {
                channel = new Channel();
                channel.socket = NETWORK.newWebSocket(request, channel);
            }
            return channel;
        }
    }

    /** Never retry a write if the acknowledgement was lost. Its revision may already have changed. */
    private synchronized Object exchange(JSONObject packet) throws IOException, JSONException {
        String op = packet.getString("op");
        boolean safeToRetry = "list".equals(op) || "read".equals(op) || "audio".equals(op);
        for (int attempt = 0; ; attempt++) {
            if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
            Channel link = open();
            boolean reused = link.received;
            Object frame;
            try {
                frame = link.take(packet.toString());
            } catch (IOException failed) {
                disconnect();
                if (attempt == 0 && reused && safeToRetry && failed instanceof Problem
                        && "network".equals(((Problem) failed).code)) continue;
                throw failed;
            }
            if (frame instanceof ByteString) return frame;
            JSONObject reply = new JSONObject((String) frame);
            String type = reply.optString("type");
            if ("error".equals(type)) {
                String message = reply.optString("message", "请求失败，请重新加载");
                throw new Problem(reply.optString("code"), message.length() > 200 ? "请求失败，请重新加载" : message);
            }
            if (!"history".equals(type) || !op.equals(reply.optString("op"))
                    || reply.optInt("protocol_version") != 2) throw unsupported();
            return reply;
        }
    }

    private static Problem unsupported() {
        return new Problem("version", "电脑未响应历史请求，请更新电脑端。也可以阅读本机文稿。");
    }

    private static Problem network() {
        return new Problem("network", "暂时连不上电脑，请检查网络和转录服务，或查看本机文稿。");
    }

    /** Interrupt a stalled request without blocking the UI or touching the recorder. */
    void disconnect() {
        synchronized (connectionLock) {
            if (channel != null) {
                channel.inbox.offer(new InterruptedIOException());
                channel.socket.cancel();
            }
            channel = null;
        }
    }

    @Override public void close() {
        synchronized (connectionLock) {
            closed = true;
            disconnect();
        }
    }

    private static final class Channel extends WebSocketListener {
        WebSocket socket;
        boolean received;
        final ArrayBlockingQueue<Object> inbox = new ArrayBlockingQueue<>(2);

        Object take(String text) throws IOException {
            if (!socket.send(text)) throw network();
            try {
                Object frame = inbox.poll(14, TimeUnit.SECONDS);
                if (frame == null) throw received ? network() : unsupported();
                if (frame instanceof IOException) throw (IOException) frame;
                received = true;
                return frame;
            } catch (InterruptedException stop) {
                Thread.currentThread().interrupt();
                throw new InterruptedIOException();
            }
        }

        @Override public void onMessage(WebSocket socket, String text) {
            if (text.length() > HistoryData.MAX_MESSAGE
                    || text.getBytes(StandardCharsets.UTF_8).length > HistoryData.MAX_MESSAGE) {
                inbox.offer(new Problem("too_large", "文稿太大，请在电脑上查看。"));
                socket.cancel();
            } else if (!inbox.offer(text)) socket.cancel();
        }

        @Override public void onMessage(WebSocket socket, ByteString bytes) {
            if (bytes.size() > HistoryData.RATE * 60 + 44) {
                inbox.offer(invalidAudio());
                socket.cancel();
            } else if (!inbox.offer(bytes)) socket.cancel();
        }

        @Override public void onClosing(WebSocket socket, int code, String reason) {
            inbox.offer(code == 4401 ? new Problem("auth", "访问令牌不正确，请检查服务器设置。")
                    : code == 1008 ? unsupported() : network());
            socket.close(1000, null);
        }

        @Override public void onFailure(WebSocket socket, Throwable error, Response response) {
            inbox.offer(network());
        }
    }
}
