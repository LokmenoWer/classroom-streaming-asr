package moe.pigqwq.classroomasr;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioTrack;
import android.media.PlaybackParams;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;

import java.io.Closeable;
import java.io.IOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static moe.pigqwq.classroomasr.HistoryData.RATE;

/** The playback worker never touches the microphone, the ASR socket, or its queue. */
final class HistoryPlayer implements Closeable {
    interface Listener { void changed(String problem); }

    private final Context context;
    private final String address, token;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService audio = Executors.newSingleThreadExecutor();
    private final Listener listener;
    private final AudioManager manager;
    private final AudioAttributes attributes;
    private final AudioFocusRequest focus;
    private final BroadcastReceiver unplugged = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) { pause(); }
    };

    private volatile long sequence;
    private HistoryClient stream;
    private Future<?> task;
    private HistoryData.Item item;
    private long sample;
    private boolean waiting;
    private float speed = 1f;

    HistoryPlayer(Context context, String address, String token, Listener listener) {
        this.context = context;
        this.address = address;
        this.token = token;
        this.listener = listener;
        manager = context.getSystemService(AudioManager.class);
        attributes = new AudioAttributes.Builder().setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .setUsage(AudioAttributes.USAGE_MEDIA).build();
        focus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                .setOnAudioFocusChangeListener(change -> { if (change < 0) pause(); }, main)
                .setAudioAttributes(attributes).setWillPauseWhenDucked(true).build();
        IntentFilter filter = new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY);
        if (Build.VERSION.SDK_INT >= 33) context.registerReceiver(unplugged, filter, Context.RECEIVER_NOT_EXPORTED);
        else context.registerReceiver(unplugged, filter);
    }

    boolean playing() { return task != null; }
    boolean waiting() { return waiting; }
    long position() { return sample; }
    float speed() { return speed; }

    void speed(float value) {
        speed = value;
        if (playing()) play(item, sample);
        else listener.changed(null);
    }

    void toggle(HistoryData.Item target) {
        if (playing()) pause();
        else play(target, sample >= target.audio ? 0 : sample);
    }

    void seek(HistoryData.Item target, long value) {
        long clamped = Math.max(0, Math.min(value, target.audio));
        if (playing()) play(target, clamped);
        else { sample = clamped; listener.changed(null); }
    }

    void reset() { stop(); item = null; sample = 0; }

    void pause() {
        if (playing()) { stop(); listener.changed(null); }
    }

    private void stop() {
        sequence++;
        if (task != null) {
            task.cancel(true);
            stream.close();
            stream = null;
            task = null;
            manager.abandonAudioFocusRequest(focus);
        }
        waiting = false;
    }

    void play(HistoryData.Item target, long from) {
        stop();
        item = target;
        sample = Math.max(0, Math.min(from, target.audio));
        if (sample >= target.audio) { listener.changed(null); return; }
        if (manager == null || manager.requestAudioFocus(focus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            listener.changed("其他应用正在使用声音，请稍后重试。");
            return;
        }
        waiting = true;
        final long key = sequence;
        final long start = sample;
        final float rate = speed;
        HistoryClient client = new HistoryClient(address, token);
        stream = client;
        task = audio.submit(() -> stream(client, key, target, start, rate));
        listener.changed(null);
    }

    private void stream(HistoryClient client, long key, HistoryData.Item target, long from, float rate) {
        AudioTrack track = null;
        try {
            // Leave several seconds queued at the output while fetching the next range.
            AudioFormat format = new AudioFormat.Builder().setSampleRate(RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build();
            int minimum = AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT);
            track = new AudioTrack.Builder().setAudioAttributes(attributes).setAudioFormat(format)
                    .setBufferSizeInBytes(Math.max(minimum * 2, RATE * 2 * 4))
                    .setTransferMode(AudioTrack.MODE_STREAM).build();
            track.setPlaybackParams(new PlaybackParams().setPitch(1f).setSpeed(rate));
            final AudioTrack output = track;
            for (long position = from; position < target.audio && sequence == key; ) {
                int count = (position == from ? 5 : 15) * RATE;
                byte[] bytes = client.audio(target, position, count);
                if (sequence != key) return;
                if (position == from) {
                    track.play();
                    main.post(() -> tick(key, output, from));
                }
                for (int at = 0; at < bytes.length && sequence == key; ) {
                    int n = track.write(bytes, at, Math.min(4096, bytes.length - at), AudioTrack.WRITE_BLOCKING);
                    if (n <= 0) throw new IOException();
                    at += n;
                }
                position += bytes.length / 2;
            }
            while (sequence == key && track.getPlaybackHeadPosition() + from < target.audio) {
                Thread.sleep(60);
            }
            if (sequence == key) main.post(() -> finished(key, null));
        } catch (Exception failed) {
            if (sequence == key) main.post(() -> finished(key, HistoryClient.message(failed)));
        } finally {
            if (track != null) track.release();
            client.close();
        }
    }

    private void tick(long key, AudioTrack track, long from) {
        if (sequence != key || !playing() || track.getState() != AudioTrack.STATE_INITIALIZED) return;
        long latest = from + track.getPlaybackHeadPosition();
        waiting = latest == sample;
        sample = Math.min(item.audio, latest);
        listener.changed(null);
        main.postDelayed(() -> tick(key, track, from), 240);
    }

    private void finished(long key, String error) {
        if (sequence != key) return;
        if (error == null) sample = item.audio;
        stop();
        listener.changed(error);
    }

    @Override public void close() {
        reset();
        main.removeCallbacksAndMessages(null);
        context.unregisterReceiver(unplugged);
        audio.shutdownNow();
    }
}
