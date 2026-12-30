package moe.pigqwq.classroomasr;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.widget.Toast;

import java.io.Closeable;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** Stage the complete file in private cache before asking for a document destination. */
final class HistoryDelivery implements Closeable {
    private static final int CREATE = 2450;
    private final Activity host;
    private final String address, token;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final File directory;
    private HistoryClient connection;
    private AlertDialog progress;
    private Future<?> job;
    private int version;
    private File offered;

    HistoryDelivery(Activity host, String address, String token) {
        this.host = host;
        this.address = address;
        this.token = token;
        directory = new File(host.getCacheDir(), "history-exports");
        worker.execute(() -> {
            File[] old = directory.listFiles();
            if (old != null) for (File file : old) {
                if (file.lastModified() < System.currentTimeMillis() - 86400000L) discard(file);
            }
        });
    }

    void share(HistoryData.Detail detail) {
        if (detail.text.length() > 100000) {
            toast("文稿较长，请用 TXT 文件分享");
            choose(detail, "txt");
            return;
        }
        Intent send = new Intent(Intent.ACTION_SEND).setType("text/plain")
                .putExtra(Intent.EXTRA_SUBJECT, detail.item.title).putExtra(Intent.EXTRA_TEXT, detail.text);
        try { host.startActivity(Intent.createChooser(send, "分享文稿")); }
        catch (RuntimeException failed) { toast("无法打开分享，请导出 TXT 文件"); }
    }

    boolean exporting() { return progress != null; }

    void save(Bundle bundle) {
        if (offered != null) bundle.putString("export_path", offered.getName());
    }

    void restore(Bundle bundle) {
        String name = bundle.getString("export_path", "");
        if (name.matches("[a-f0-9-]{36}\\.tmp")) offered = new File(directory, name);
    }

    private void show(String title, boolean cancellable) {
        AlertDialog.Builder box = new AlertDialog.Builder(host).setTitle(title)
                .setMessage("请稍候…").setCancelable(false);
        if (cancellable) box.setNegativeButton("取消", (d, index) -> cancel());
        progress = box.show();
    }

    private void hide() {
        if (progress != null) progress.dismiss();
        progress = null;
        job = null;
        if (connection != null) connection.close();
        connection = null;
    }

    private void cancel() {
        version++;
        if (job != null) job.cancel(true);
        hide();
    }

    void choose(HistoryData.Detail detail, String format) {
        if (offered != null || exporting()) return;
        int key = ++version;
        show("正在准备 " + format.toUpperCase(java.util.Locale.ROOT), true);
        File file = new File(directory, UUID.randomUUID().toString() + ".tmp");
        HistoryClient source = new HistoryClient(address, token);
        connection = source;
        job = worker.submit(() -> {
            try {
                Files.createDirectories(directory.toPath());
                try (OutputStream out = new FileOutputStream(file)) {
                    if ("wav".equals(format)) {
                        source.exportWave(detail.item, out, percent -> main.post(() -> {
                            if (key == version && progress != null) progress.setMessage("已下载 " + percent + "%");
                        }));
                    } else {
                        String text = "srt".equals(format) ? detail.subtitles() : detail.text;
                        out.write(text.getBytes(StandardCharsets.UTF_8));
                    }
                }
                main.post(() -> {
                    if (key != version || host.isDestroyed()) { discard(file); return; }
                    hide();
                    offered = file;
                    String mime = "wav".equals(format) ? "audio/wav"
                            : "srt".equals(format) ? "application/x-subrip" : "text/plain";
                    String name = detail.item.title.replaceAll("[\\p{Cntrl}/\\\\:*?\"<>|]", "_");
                    Intent save = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType(mime)
                            .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, name + "." + format);
                    try { host.startActivityForResult(save, CREATE); }
                    catch (RuntimeException failed) {
                        discard(offered); offered = null; toast("无法打开文件选择器");
                    }
                });
            } catch (Exception failure) {
                discard(file);
                main.post(() -> {
                    if (key == version) { hide(); toast("导出未完成，" + HistoryClient.message(failure)); }
                });
            }
        });
    }

    void onResult(int request, int result, Intent data) {
        if (request != CREATE || offered == null) return;
        File file = offered;
        offered = null;
        Uri target = data == null ? null : data.getData();
        if (result != Activity.RESULT_OK || target == null || !"content".equals(target.getScheme())) {
            discard(file);
            return;
        }
        show("正在保存文件", false);
        int key = ++version;
        job = worker.submit(() -> {
            boolean success = false;
            try (OutputStream out = host.getContentResolver().openOutputStream(target, "wt")) {
                if (out == null || !file.isFile()) throw new IOException();
                Files.copy(file.toPath(), out);
                success = true;
            } catch (Exception failure) { success = false; }
            finally { discard(file); }
            String message = success ? "已导出到所选位置" : "保存失败，请检查文件权限和剩余空间";
            main.post(() -> { if (key == version) { hide(); toast(message); } });
        });
    }

    private void toast(String text) { Toast.makeText(host, text, Toast.LENGTH_LONG).show(); }

    private static void discard(File file) {
        if (file == null) return;
        try { Files.deleteIfExists(file.toPath()); } catch (IOException ignored) { /* retry on next launch */ }
    }

    @Override public void close() {
        cancel();
        if (!host.isChangingConfigurations()) discard(offered);
        worker.shutdown();
    }
}
