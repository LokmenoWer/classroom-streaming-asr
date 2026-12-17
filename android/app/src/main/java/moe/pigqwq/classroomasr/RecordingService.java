package moe.pigqwq.classroomasr;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Binder;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.net.URLEncoder;
import java.util.concurrent.TimeUnit;

import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okio.ByteString;

public class RecordingService extends Service {
    public static final String ACTION_START = "moe.pigqwq.classroomasr.START";
    public static final String ACTION_STOP = "moe.pigqwq.classroomasr.STOP";
    public static final int IDLE = 0;
    public static final int CONNECTING = 1;
    public static final int RECORDING = 2;
    public static final int STOPPING = 3;
    public static final int ERROR = 4;
    public static final int PAUSED = 5;
    public static final int SAVING = 6;

    public interface Listener {
        void onState(int state, String message);
        void onTranscript(String text);
    }

    private final IBinder binder = new LocalBinder();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final OkHttpClient client = new OkHttpClient.Builder()
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build();
    private volatile WebSocket webSocket;
    private volatile Thread audioThread;
    private volatile AudioRecord audioRecord;
    private volatile Listener listener;
    private volatile int state = IDLE;
    private volatile String status = "准备就绪";
    private volatile String transcript = "";
    private volatile String stableText = "";
    private volatile String liveText = "";
    private volatile int stableLength;
    private volatile long startedAt;
    private boolean foreground;

    public class LocalBinder extends Binder {
        public RecordingService getService() {
            return RecordingService.this;
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        NotificationManager manager = getSystemService(NotificationManager.class);
        manager.createNotificationChannel(new NotificationChannel(
                "recording", "课堂转录", NotificationManager.IMPORTANCE_LOW));
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_STOP.equals(intent.getAction())) {
            stopTranscription();
            return START_NOT_STICKY;
        }
        if (intent != null && ACTION_START.equals(intent.getAction()) && !isActive()) {
            transcript = "";
            stableText = "";
            liveText = "";
            stableLength = 0;
            notifyTranscript();
            startForegroundWithNotification();
            setState(CONNECTING, "正在连接电脑…");
            connect();
        }
        return START_NOT_STICKY;
    }

    private void startForegroundWithNotification() {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent openPending = PendingIntent.getActivity(
                this, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Intent stop = new Intent(this, RecordingService.class).setAction(ACTION_STOP);
        PendingIntent stopPending = PendingIntent.getService(
                this, 1, stop, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification notification = new Notification.Builder(this, "recording")
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentTitle("课堂转录进行中")
                .setContentText("正在采集麦克风，录音和文字会保存到电脑")
                .setContentIntent(openPending)
                .addAction(new Notification.Action.Builder(null, "暂停", stopPending).build())
                .setOngoing(true)
                .build();
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(7, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
        } else {
            startForeground(7, notification);
        }
        foreground = true;
    }

    private void connect() {
        try {
            String token = URLEncoder.encode(ServerSettings.getAccessToken(this), "UTF-8");
            Request request = new Request.Builder()
                    .url(ServerSettings.getServerUrl(this) + "?token=" + token)
                    .build();
            webSocket = client.newWebSocket(request, new WebSocketListener() {
                @Override
                public void onOpen(WebSocket socket, Response response) {
                    try {
                        socket.send(new JSONObject()
                                .put("type", "start")
                                .put("sample_rate", 16000)
                                .put("channels", 1)
                                .put("encoding", "pcm16")
                                .toString());
                    } catch (JSONException e) {
                        fail("启动参数错误");
                    }
                }

                @Override
                public void onMessage(WebSocket socket, String text) {
                    handleMessage(socket, text);
                }

                @Override
                public void onFailure(WebSocket socket, Throwable error, Response response) {
                    if (isActive() || state == PAUSED || state == SAVING) {
                        fail("连接失败：" + friendlyError(error));
                    }
                }

                @Override
                public void onClosed(WebSocket socket, int code, String reason) {
                    if (isActive() || state == PAUSED || state == SAVING) {
                        fail("连接已断开：" + reason);
                    }
                }
            });
        } catch (IOException e) {
            fail("服务器地址错误");
        }
    }

    private void handleMessage(WebSocket socket, String message) {
        try {
            JSONObject data = new JSONObject(message);
            String type = data.getString("type");
            if ("ready".equals(type)) {
                setState(RECORDING, "正在转录 00:00");
                startedAt = System.currentTimeMillis();
                startAudio(socket);
            } else if ("text".equals(type)) {
                if ("corrected".equals(data.optString("stage"))) {
                    String corrected = data.optString("text");
                    stableText += corrected;
                    stableLength += corrected.length();
                }
                liveText = data.optString("pending_text") + data.optString("draft_text");
                transcript = stableText + liveText;
                notifyTranscript();
            } else if ("paused".equals(type)) {
                liveText = "";
                stableLength = stableText.length();
                transcript = stableText;
                notifyTranscript();
                stopAudioRecord();
                leaveForeground();
                setState(PAUSED, "已暂停 · 可直接修改文字，再保存或继续转录");
            } else if ("done".equals(type)) {
                liveText = "";
                stableLength = stableText.length();
                transcript = stableText;
                notifyTranscript();
                setState(IDLE, "已完成 · 录音和文字已保存到电脑");
                cleanup();
            } else if ("error".equals(type)) {
                fail(data.optString("message", "识别服务错误"));
            }
        } catch (JSONException e) {
            fail("电脑返回了无法解析的数据");
        }
    }

    private void startAudio(WebSocket socket) {
        int minimum = AudioRecord.getMinBufferSize(
                16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        if (minimum <= 0) {
            fail("无法初始化麦克风");
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            fail("没有麦克风权限");
            return;
        }
        AudioRecord recorder = new AudioRecord(
                MediaRecorder.AudioSource.MIC, 16000,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                Math.max(minimum, 19200));
        if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
            recorder.release();
            fail("麦克风不可用");
            return;
        }
        audioRecord = recorder;
        recorder.startRecording();
        audioThread = new Thread(() -> {
            byte[] buffer = new byte[3840];
            try {
                while (state == RECORDING && socket == webSocket) {
                    int count = recorder.read(buffer, 0, buffer.length);
                    if (count > 0 && !socket.send(ByteString.of(buffer, 0, count))) {
                        fail("网络发送队列已满，请检查连接");
                        break;
                    } else if (count < 0) {
                        fail("麦克风读取失败");
                        break;
                    }
                }
            } catch (SecurityException e) {
                fail("没有麦克风权限");
            }
        }, "microphone");
        audioThread.start();
    }

    public void stopTranscription() {
        if (!isActive()) {
            return;
        }
        setState(STOPPING, "正在暂停并识别最后一段…");
        Thread thread = audioThread;
        if (thread != null) {
            try {
                thread.join(1000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        stopAudioRecord();
        WebSocket socket = webSocket;
        if (socket != null) {
            try {
                socket.send(new JSONObject().put("type", "pause").toString());
            } catch (JSONException e) {
                fail("停止失败");
            }
        } else {
            fail("连接已断开");
        }
    }

    public void resumeTranscription(String editedText) {
        if (state != PAUSED) {
            return;
        }
        WebSocket socket = webSocket;
        if (socket == null) {
            fail("连接已断开，请重新开始");
            return;
        }
        stableText = editedText;
        stableLength = editedText.length();
        liveText = "";
        transcript = editedText;
        startForegroundWithNotification();
        setState(CONNECTING, "正在继续转录…");
        try {
            socket.send(new JSONObject()
                    .put("type", "resume")
                    .put("text", editedText)
                    .toString());
        } catch (JSONException e) {
            fail("继续转录失败");
        }
    }

    public void saveTranscription(String editedText) {
        if (state != PAUSED) {
            return;
        }
        WebSocket socket = webSocket;
        if (socket == null) {
            fail("连接已断开，无法保存到电脑");
            return;
        }
        stableText = editedText;
        stableLength = editedText.length();
        liveText = "";
        transcript = editedText;
        setState(SAVING, "正在保存修改后的文字…");
        try {
            socket.send(new JSONObject()
                    .put("type", "save")
                    .put("text", editedText)
                    .toString());
        } catch (JSONException e) {
            fail("保存失败");
        }
    }

    public void updateEditedText(String editedText) {
        if (state == PAUSED) {
            stableText = editedText;
            stableLength = editedText.length();
            liveText = "";
            transcript = editedText;
        }
    }

    public void updateStableText(String editedText, int newStableLength) {
        stableText = editedText;
        stableLength = newStableLength;
        transcript = stableText + liveText;
    }

    public int getStableLength() {
        return stableLength;
    }

    public String getTranscript() {
        return transcript;
    }

    private void stopAudioRecord() {
        AudioRecord recorder = audioRecord;
        audioRecord = null;
        if (recorder != null) {
            try {
                recorder.stop();
            } catch (IllegalStateException ignored) {
            }
            recorder.release();
        }
        audioThread = null;
    }

    private void fail(String message) {
        setState(ERROR, message);
        cleanup();
    }

    private void leaveForeground() {
        if (foreground) {
            stopForeground(STOP_FOREGROUND_REMOVE);
            foreground = false;
        }
    }

    private void cleanup() {
        stopAudioRecord();
        WebSocket socket = webSocket;
        webSocket = null;
        if (socket != null) {
            socket.close(1000, "完成");
        }
        leaveForeground();
        stopSelf();
    }

    private String friendlyError(Throwable error) {
        String message = error.getMessage();
        if (message == null || message.trim().isEmpty()) {
            return error.getClass().getSimpleName();
        }
        return message;
    }

    private void setState(int value, String message) {
        state = value;
        status = message;
        main.post(() -> {
            if (listener != null) {
                listener.onState(value, message);
            }
        });
    }

    private void notifyTranscript() {
        main.post(() -> {
            if (listener != null) {
                listener.onTranscript(transcript);
            }
        });
    }

    public void setListener(Listener value) {
        listener = value;
        if (value != null) {
            value.onState(state, status);
            value.onTranscript(transcript);
        }
    }

    public boolean isActive() {
        return state == CONNECTING || state == RECORDING || state == STOPPING;
    }

    public int getState() {
        return state;
    }

    public long getStartedAt() {
        return startedAt;
    }

    @Override
    public void onDestroy() {
        stopAudioRecord();
        WebSocket socket = webSocket;
        if (socket != null) {
            socket.close(1000, "服务退出");
        }
        client.dispatcher().executorService().shutdown();
        super.onDestroy();
    }
}
