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

import java.io.File;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okio.ByteString;

public class RecordingService extends Service implements SyncSessionController.Listener {
    public static final String ACTION_START = "moe.pigqwq.classroomasr.START";
    public static final String ACTION_PAUSE = "moe.pigqwq.classroomasr.PAUSE";

    public interface Listener {
        void onSnapshot(SyncSessionController.SessionSnapshot snapshot);
        void onNotice(String message);
    }

    private final IBinder binder = new LocalBinder();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService receipts = Executors.newSingleThreadExecutor();
    private volatile HistoryArchive archive;
    private String archivedId = "";
    private final OkHttpClient client = new OkHttpClient.Builder()
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build();

    private final Object socketLock = new Object();
    private WebSocket activeWebSocket;
    private int activeSocketGen;
    private Runnable pendingReconnectTask;

    private final Object audioLock = new Object();
    private volatile boolean captureRunning;
    private Thread audioThread;
    private AudioRecord audioRecord;

    private AudioBacklog backlog;
    private DocumentStore documentStore;
    private SyncSessionController controller;
    private volatile Listener listener;
    private volatile SyncSessionController.SessionSnapshot latestPostedSnapshot;
    private boolean foreground;
    private String notificationText;

    public class LocalBinder extends Binder {
        public RecordingService getService() {
            return RecordingService.this;
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        NotificationManager manager = getSystemService(NotificationManager.class);
        if (manager != null) {
            manager.createNotificationChannel(new NotificationChannel(
                    "recording", "课堂转录", NotificationManager.IMPORTANCE_LOW));
        }
        File spillDir = new File(getCacheDir(), "asr_audio_backlog");
        backlog = new AudioBacklog(spillDir);
        documentStore = new DocumentStore();
        controller = new SyncSessionController(
                backlog,
                documentStore,
                new OkHttpTransport(),
                System::currentTimeMillis,
                new HandlerScheduler()
        );
        controller.setListener(this);
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_PAUSE.equals(intent.getAction())) {
            pauseTranscription();
            return START_NOT_STICKY;
        }
        if (intent != null && ACTION_START.equals(intent.getAction())) {
            startTranscription();
        }
        return START_NOT_STICKY;
    }

    public boolean startTranscription() {
        if (isRecordingActive()) {
            return true;
        }
        String url = ServerSettings.getServerUrl(this);
        String token = ServerSettings.getAccessToken(this);
        if (!controller.startNewLecture(url, token)) {
            return false;
        }
        startForegroundWithNotification("正在采集麦克风，录音和文字会同步到电脑");
        startAudioCapture();
        return true;
    }

    public void pauseTranscription() {
        SyncSessionController.SessionSnapshot snap = controller.getSnapshot();
        if (snap.sessionState == SyncSessionController.SessionState.IDLE
                || snap.sessionState == SyncSessionController.SessionState.DONE
                || snap.sessionState == SyncSessionController.SessionState.PAUSED) {
            return;
        }
        stopAudioCapture();
        controller.pause("manual");
        leaveForeground();
    }

    public void resumeTranscription() {
        SyncSessionController.SessionSnapshot snap = controller.getSnapshot();
        if (snap.sessionState != SyncSessionController.SessionState.PAUSED) {
            return;
        }
        String url = ServerSettings.getServerUrl(this);
        String token = ServerSettings.getAccessToken(this);
        if (controller.isBoundToDifferentServer(url)) {
            onNotice("服务器地址已变更，无法将当前课堂继续发送至新服务器");
            return;
        }
        startForegroundWithNotification("正在继续采集麦克风…");
        if (!controller.resume(url, token)) {
            stopAudioCapture();
            leaveForeground();
            return;
        }
        startAudioCapture();
    }

    public void saveTranscription() {
        stopAudioCapture();
        controller.requestSave();
        leaveForeground();
    }

    public void forceSaveTranscription() {
        stopAudioCapture();
        controller.requestForceSave();
        leaveForeground();
    }

    public void syncOnly() {
        String url = ServerSettings.getServerUrl(this);
        String token = ServerSettings.getAccessToken(this);
        controller.syncOnly(url, token);
    }

    public void discardLocally() {
        stopAudioCapture();
        controller.discardLocally();
        leaveForeground();
    }

    public void submitEdit(String newDisplayedText) {
        controller.submitLocalEdit(newDisplayedText);
    }

    public void submitEdit(int baseVersion, String baseText, String editedText) {
        controller.submitLocalEdit(baseVersion, baseText, editedText);
    }

    public boolean isBoundToDifferentServer(String url) {
        return controller != null && controller.isBoundToDifferentServer(url);
    }

    public boolean hasUnsyncedData() {
        return controller != null && controller.hasUnsyncedData();
    }

    public boolean isRecordingActive() {
        if (controller == null) {
            return false;
        }
        SyncSessionController.SessionSnapshot snap = controller.getSnapshot();
        return snap.recordingActive
                || snap.sessionState == SyncSessionController.SessionState.CONNECTING
                || snap.sessionState == SyncSessionController.SessionState.RECORDING;
    }

    public SyncSessionController.SessionSnapshot getSnapshot() {
        return controller != null ? controller.getSnapshot() : null;
    }

    void refreshSaved(String address, String token, HistoryData.Detail detail) {
        if (controller != null) controller.refreshSaved(address, token, detail);
    }

    public void setListener(Listener value) {
        listener = value;
        if (value != null && controller != null) {
            value.onSnapshot(controller.getSnapshot());
        }
    }

    @Override
    public void onSnapshotChanged(SyncSessionController.SessionSnapshot snapshot) {
        if (snapshot.sessionState == SyncSessionController.SessionState.DONE) {
            stopAudioCapture();
            leaveForeground();
            HistoryArchive destination = archive;
            if (snapshot.serverSaved && !snapshot.lectureId.equals(archivedId) && destination != null) {
                archivedId = snapshot.lectureId;
                if (ServerSettings.keepText(this) && !receipts.isShutdown()) {
                    receipts.execute(() -> {
                        try { destination.saveReceipt(snapshot); }
                        catch (Exception failed) { onNotice("电脑已保存，本机文稿副本写入失败，请检查手机空间。"); }
                    });
                }
            }
        }
        latestPostedSnapshot = snapshot;
        main.post(() -> {
            if (snapshot != latestPostedSnapshot) {
                return; // A newer local edit or server response superseded this UI update.
            }
            if (foreground && snapshot.recordingActive) {
                updateNotification(snapshot.connected
                        ? "正在转录并实时同步到电脑"
                        : "网络断开，录音正在本地缓存…");
            }
            Listener current = listener;
            if (current != null) {
                current.onSnapshot(snapshot);
            }
        });
    }

    @Override
    public void onNotice(String message) {
        main.post(() -> {
            Listener current = listener;
            if (current != null) {
                current.onNotice(message);
            }
        });
    }

    private void startAudioCapture() {
        synchronized (audioLock) {
            if (captureRunning) {
                return;
            }
            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                controller.onAudioInterruption(0L, "mic_error");
                onNotice("没有麦克风权限");
                return;
            }
            int minimum = AudioRecord.getMinBufferSize(
                    AudioBacklog.SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT);
            if (minimum <= 0) {
                controller.onAudioInterruption(0L, "mic_error");
                onNotice("无法初始化麦克风");
                return;
            }
            AudioRecord recorder = new AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    AudioBacklog.SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    Math.max(minimum, 19200));
            if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                recorder.release();
                controller.onAudioInterruption(0L, "mic_error");
                onNotice("麦克风不可用");
                return;
            }
            audioRecord = recorder;
            captureRunning = true;
            try {
                recorder.startRecording();
            } catch (IllegalStateException | SecurityException e) {
                captureRunning = false;
                audioRecord = null;
                recorder.release();
                controller.onAudioInterruption(0L, "mic_error");
                onNotice("麦克风启动失败");
                return;
            }
            audioThread = new Thread(() -> runAudioLoop(recorder), "asr-microphone");
            audioThread.start();
        }
    }

    private void runAudioLoop(AudioRecord recorder) {
        byte[] buffer = new byte[3840]; // 120ms PCM16 mono 16kHz
        try {
            while (captureRunning && recorder == audioRecord) {
                int count = recorder.read(buffer, 0, buffer.length);
                if (count > 0) {
                    int even = count & ~1;
                    if (even > 0) {
                        controller.onAudioCaptured(buffer, 0, even);
                    }
                } else if (count < 0) {
                    if (captureRunning) {
                        controller.onAudioInterruption(120L, "mic_error");
                        onNotice("麦克风读取失败");
                    }
                    break;
                }
            }
        } catch (SecurityException e) {
            controller.onAudioInterruption(0L, "mic_error");
            onNotice("麦克风权限被收回");
        }
    }

    private void stopAudioCapture() {
        Thread thread;
        AudioRecord recorder;
        synchronized (audioLock) {
            captureRunning = false;
            thread = audioThread;
            audioThread = null;
            recorder = audioRecord;
            audioRecord = null;
        }
        if (recorder != null) {
            try {
                recorder.stop();
            } catch (IllegalStateException ignored) {
            }
        }
        if (thread != null && thread != Thread.currentThread()) {
            try {
                thread.join(500);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (recorder != null) {
            recorder.release();
        }
    }

    private Notification buildNotification(String text) {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent openPending = PendingIntent.getActivity(
                this, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Intent pause = new Intent(this, RecordingService.class).setAction(ACTION_PAUSE);
        PendingIntent pausePending = PendingIntent.getService(
                this, 1, pause, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, "recording")
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentTitle("课堂转录进行中")
                .setContentText(text)
                .setContentIntent(openPending)
                .addAction(new Notification.Action.Builder(null, "暂停", pausePending).build())
                .setOngoing(true)
                .build();
    }

    private void startForegroundWithNotification(String text) {
        Notification notification = buildNotification(text);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(7, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
        } else {
            startForeground(7, notification);
        }
        foreground = true;
        notificationText = text;
    }

    private void updateNotification(String text) {
        // PCM and ack snapshots arrive many times per second. Only notify
        // Android when the visible connection state actually changes.
        if (text.equals(notificationText)) {
            return;
        }
        NotificationManager manager = getSystemService(NotificationManager.class);
        if (manager != null) {
            manager.notify(7, buildNotification(text));
            notificationText = text;
        }
    }

    private void leaveForeground() {
        if (foreground) {
            stopForeground(STOP_FOREGROUND_REMOVE);
            foreground = false;
        }
    }

    private final class HandlerScheduler implements SyncSessionController.Scheduler {
        @Override
        public void scheduleReconnect(long delayMillis, Runnable task) {
            synchronized (socketLock) {
                if (pendingReconnectTask != null) {
                    main.removeCallbacks(pendingReconnectTask);
                }
                pendingReconnectTask = task;
                main.postDelayed(task, delayMillis);
            }
        }

        @Override
        public void cancelReconnect() {
            synchronized (socketLock) {
                if (pendingReconnectTask != null) {
                    main.removeCallbacks(pendingReconnectTask);
                    pendingReconnectTask = null;
                }
            }
        }
    }

    private final class OkHttpTransport implements SyncSessionController.Transport {
        @Override
        public void connect(String serverUrl, String token) {
            final int connGen = controller.getCurrentConnectionGen();
            Request request;
            try {
                request = HistoryClient.authenticated(serverUrl, token);
                archive = new HistoryArchive(getNoBackupFilesDir(), serverUrl, token);
            } catch (IllegalArgumentException e) {
                controller.onTransportFailure(connGen, "服务器地址无效");
                return;
            }

            WebSocket previous;
            synchronized (socketLock) {
                previous = activeWebSocket;
                activeSocketGen = connGen;
                activeWebSocket = client.newWebSocket(request, new WebSocketListener() {
                    @Override
                    public void onOpen(WebSocket socket, Response response) {
                        controller.onTransportOpen(connGen);
                    }

                    @Override
                    public void onMessage(WebSocket socket, String text) {
                        controller.onTransportMessage(connGen, text);
                    }

                    @Override
                    public void onFailure(WebSocket socket, Throwable error, Response response) {
                        controller.onTransportFailure(connGen, friendlyError(error));
                    }

                    @Override
                    public void onClosing(WebSocket socket, int code, String reason) {
                        socket.close(1000, "");
                    }

                    @Override
                    public void onClosed(WebSocket socket, int code, String reason) {
                        controller.onTransportClosed(connGen, code, reason);
                    }
                });
            }
            if (previous != null) {
                previous.cancel();
            }
        }

        @Override
        public boolean sendText(String json) {
            WebSocket socket;
            synchronized (socketLock) {
                socket = activeWebSocket;
            }
            return socket != null && socket.send(json);
        }

        @Override
        public boolean sendBinary(byte[] data) {
            WebSocket socket;
            synchronized (socketLock) {
                socket = activeWebSocket;
            }
            return socket != null && socket.send(ByteString.of(data, 0, data.length));
        }

        @Override
        public void close(int code, String reason) {
            WebSocket socket;
            synchronized (socketLock) {
                socket = activeWebSocket;
                activeWebSocket = null;
            }
            if (socket != null) {
                socket.close(code, reason);
            }
        }
    }

    private static String friendlyError(Throwable error) {
        if (error == null) {
            return "未知网络错误";
        }
        String message = error.getMessage();
        if (message == null || message.trim().isEmpty()) {
            return error.getClass().getSimpleName();
        }
        return message;
    }

    @Override
    public void onDestroy() {
        stopAudioCapture();
        synchronized (socketLock) {
            if (pendingReconnectTask != null) {
                main.removeCallbacks(pendingReconnectTask);
                pendingReconnectTask = null;
            }
            if (activeWebSocket != null) {
                activeWebSocket.close(1000, "服务退出");
                activeWebSocket = null;
            }
        }
        if (backlog != null) {
            backlog.close();
        }
        client.dispatcher().executorService().shutdown();
        receipts.shutdown();
        super.onDestroy();
    }
}
