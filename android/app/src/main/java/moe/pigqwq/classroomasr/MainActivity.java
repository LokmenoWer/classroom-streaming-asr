package moe.pigqwq.classroomasr;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.view.inputmethod.BaseInputConnection;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.util.Locale;

public class MainActivity extends Activity implements RecordingService.Listener {
    private RecordingService service;
    private boolean bound;

    private TextView statusView;
    private TextView metricsView;
    private TextView syncBadgeView;
    private TextView warningBannerView;
    private EditText transcriptView;
    private ScrollView scrollView;
    private Button startButton;
    private Button saveButton;
    private Button forceSaveButton;
    private Button syncButton;
    private Button discardButton;

    private boolean updatingText;
    private boolean editorChanged;
    private String visibleBaseText = "";
    private int visibleBaseDocVersion = 0;
    private SyncSessionController.SessionSnapshot latestSnapshot;
    private SyncSessionController.SessionSnapshot deferredServerSnapshot;

    private long lastEditInteraction = System.currentTimeMillis();
    private int lastSelectionStart = -1;
    private int lastSelectionEnd = -1;
    private final Handler autoScrollHandler = new Handler(Looper.getMainLooper());
    private final Runnable autoScrollToLatest = new Runnable() {
        @Override
        public void run() {
            long idle = System.currentTimeMillis() - lastEditInteraction;
            if (idle >= 5000) {
                scrollToLatest();
            } else {
                autoScrollHandler.postDelayed(this, 5000 - idle);
            }
        }
    };
    private final Runnable selectionWatcher = new Runnable() {
        @Override
        public void run() {
            if (transcriptView != null) {
                int start = transcriptView.getSelectionStart();
                int end = transcriptView.getSelectionEnd();
                if (start != lastSelectionStart || end != lastSelectionEnd) {
                    lastSelectionStart = start;
                    lastSelectionEnd = end;
                    markEditInteraction();
                }
            }
            autoScrollHandler.postDelayed(this, 200);
        }
    };
    private final Handler timer = new Handler(Looper.getMainLooper());
    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            SyncSessionController.SessionSnapshot snap = latestSnapshot;
            if (snap != null && snap.recordingActive && snap.startedAtMillis > 0) {
                long seconds = Math.max(0, (System.currentTimeMillis() - snap.startedAtMillis) / 1000);
                String prefix = snap.connected ? "正在转录" : "离线录音中（自动缓存）";
                statusView.setText(String.format(Locale.getDefault(), "%s  %02d:%02d", prefix, seconds / 60, seconds % 60));
                timer.postDelayed(this, 1000);
            }
        }
    };

    private final ServiceConnection connection = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder binder) {
            service = ((RecordingService.LocalBinder) binder).getService();
            bound = true;
            service.setListener(MainActivity.this);
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            bound = false;
            service = null;
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildInterface();
        if (ServerSettings.needsConfiguration(this)) {
            showSettingsDialog();
        }
    }

    private void buildInterface() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(20), dp(22), dp(20), dp(18));
        root.setBackgroundColor(Color.rgb(248, 250, 252));
        root.setLayoutParams(new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        TextView title = new TextView(this);
        title.setText("课堂转录");
        title.setTextSize(26);
        title.setTextColor(Color.rgb(15, 23, 42));
        title.setTypeface(null, android.graphics.Typeface.BOLD);
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.addView(title, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        Button library = new Button(this, null, android.R.attr.borderlessButtonStyle);
        library.setText("历史会话");
        library.setTextSize(15);
        library.setTextColor(Color.rgb(29, 78, 216));
        library.setOnClickListener(v -> {
            flushPendingImeOrLocalEdit();
            startActivity(new Intent(this, HistoryActivity.class));
        });
        header.addView(library);
        ImageButton settingsButton = new ImageButton(this);
        settingsButton.setImageResource(android.R.drawable.ic_menu_manage);
        settingsButton.setColorFilter(Color.rgb(71, 85, 105));
        settingsButton.setBackgroundColor(Color.TRANSPARENT);
        settingsButton.setContentDescription("服务器设置");
        settingsButton.setPadding(dp(10), dp(10), dp(10), dp(10));
        settingsButton.setOnClickListener(v -> showSettingsDialog());
        header.addView(settingsButton, new LinearLayout.LayoutParams(dp(48), dp(48)));
        root.addView(header);

        TextView subtitle = new TextView(this);
        subtitle.setText(getString(R.string.transcript_subtitle, BuildConfig.VERSION_NAME));
        subtitle.setTextSize(12);
        subtitle.setTextColor(Color.rgb(100, 116, 139));
        LinearLayout.LayoutParams subParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        subParams.setMargins(0, dp(2), 0, dp(12));
        root.addView(subtitle, subParams);

        statusView = new TextView(this);
        statusView.setText("准备就绪");
        statusView.setTextSize(15);
        statusView.setTextColor(Color.rgb(30, 64, 175));
        statusView.setGravity(Gravity.CENTER_VERTICAL);
        statusView.setPadding(dp(14), dp(11), dp(14), dp(11));
        statusView.setBackground(rounded(Color.rgb(219, 234, 254), 12));
        root.addView(statusView);

        // Distinct backlog, recognition lag, and sync badge row.
        LinearLayout metricsRow = new LinearLayout(this);
        metricsRow.setOrientation(LinearLayout.HORIZONTAL);
        metricsRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams metricsRowParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        metricsRowParams.setMargins(0, dp(8), 0, 0);

        metricsView = new TextView(this);
        metricsView.setText(getString(R.string.sync_metrics, 0, 0, 0, ""));
        metricsView.setTextSize(12);
        metricsView.setTextColor(Color.rgb(71, 85, 105));
        metricsRow.addView(metricsView, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));

        syncBadgeView = new TextView(this);
        syncBadgeView.setText("已同步");
        syncBadgeView.setTextSize(12);
        syncBadgeView.setTextColor(Color.rgb(22, 101, 52));
        syncBadgeView.setPadding(dp(10), dp(4), dp(10), dp(4));
        syncBadgeView.setBackground(rounded(Color.rgb(220, 252, 231), 10));
        metricsRow.addView(syncBadgeView);
        root.addView(metricsRow, metricsRowParams);

        warningBannerView = new TextView(this);
        warningBannerView.setVisibility(View.GONE);
        warningBannerView.setTextSize(13);
        warningBannerView.setTextColor(Color.rgb(154, 52, 18));
        warningBannerView.setPadding(dp(12), dp(8), dp(12), dp(8));
        warningBannerView.setBackground(rounded(Color.rgb(255, 237, 213), 10));
        LinearLayout.LayoutParams warnParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        warnParams.setMargins(0, dp(8), 0, 0);
        root.addView(warningBannerView, warnParams);

        TextView label = new TextView(this);
        label.setText("全部文字（含实时草稿）均可直接修改");
        label.setTextSize(13);
        label.setTextColor(Color.rgb(71, 85, 105));
        LinearLayout.LayoutParams labelParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        labelParams.setMargins(0, dp(14), 0, dp(6));
        root.addView(label, labelParams);

        scrollView = new ScrollView(this) {
            @Override
            public boolean dispatchTouchEvent(MotionEvent event) {
                // Observe both scrolling and editing without handling clicks or
                // consuming the editor's selection and accessibility gestures.
                markEditInteraction();
                return super.dispatchTouchEvent(event);
            }
        };
        scrollView.setFillViewport(true);
        scrollView.setPadding(dp(14), dp(12), dp(14), dp(12));
        scrollView.setBackground(rounded(Color.WHITE, 14));

        transcriptView = new EditText(this);
        transcriptView.setHint("点击“开始使用麦克风转录”，允许麦克风权限后说话。\n\n无论已定稿还是实时草稿，都可以直接点击修改；断网期间录音和修改都会自动缓存在本地。");
        transcriptView.setTextSize(20);
        transcriptView.setLineSpacing(dp(5), 1);
        transcriptView.setTextColor(Color.rgb(30, 41, 59));
        transcriptView.setHintTextColor(Color.rgb(100, 116, 139));
        transcriptView.setInputType(InputType.TYPE_CLASS_TEXT
                | InputType.TYPE_TEXT_FLAG_MULTI_LINE
                | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        transcriptView.setSingleLine(false);
        transcriptView.setGravity(Gravity.TOP | Gravity.START);
        transcriptView.setBackground(null);
        transcriptView.setOnFocusChangeListener((view, hasFocus) -> markEditInteraction());
        transcriptView.addTextChangedListener(new TextWatcher() {
            @Override
            public void beforeTextChanged(CharSequence text, int start, int count, int after) {
            }

            @Override
            public void onTextChanged(CharSequence text, int start, int before, int count) {
            }

            @Override
            public void afterTextChanged(Editable text) {
                if (updatingText) {
                    return;
                }
                editorChanged = true;
                markEditInteraction();
                // Protect Chinese IME composition: never emit partial pinyin EditOps.
                if (service == null || isImeComposing()) {
                    return;
                }
                flushPendingImeOrLocalEdit();
                // Apply any server update that was deferred while IME was composing.
                if (deferredServerSnapshot != null) {
                    deferredServerSnapshot = null;
                    SyncSessionController.SessionSnapshot fresh = service.getSnapshot();
                    if (fresh != null) {
                        applyServerText(fresh.displayedText, fresh.docVersion);
                    }
                }
            }
        });
        scrollView.addView(transcriptView, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        root.addView(scrollView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));

        startButton = new Button(this);
        startButton.setText("开始使用麦克风转录");
        startButton.setTextSize(17);
        startButton.setTextColor(Color.WHITE);
        startButton.setAllCaps(false);
        startButton.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.rgb(37, 99, 235)));
        startButton.setOnClickListener(v -> {
            SyncSessionController.SessionSnapshot snap = latestSnapshot;
            if (service != null && snap != null && snap.recordingActive) {
                service.pauseTranscription();
            } else if (service != null && snap != null
                    && snap.sessionState == SyncSessionController.SessionState.PAUSED) {
                service.resumeTranscription();
            } else {
                requestAndStart();
            }
        });
        LinearLayout.LayoutParams startParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(54));
        startParams.setMargins(0, dp(14), 0, 0);
        root.addView(startButton, startParams);

        LinearLayout secondaryRow = new LinearLayout(this);
        secondaryRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams secParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        secParams.setMargins(0, dp(6), 0, 0);

        saveButton = new Button(this);
        saveButton.setText("保存");
        saveButton.setTextSize(15);
        saveButton.setAllCaps(false);
        saveButton.setEnabled(false);
        saveButton.setOnClickListener(v -> {
            if (prepareSave()) {
                service.saveTranscription();
            }
        });
        secondaryRow.addView(saveButton, new LinearLayout.LayoutParams(
                0, dp(46), 1));

        syncButton = new Button(this);
        syncButton.setText("仅同步");
        syncButton.setTextSize(15);
        syncButton.setAllCaps(false);
        syncButton.setVisibility(View.GONE);
        syncButton.setOnClickListener(v -> {
            if (service != null) {
                flushPendingImeOrLocalEdit();
                service.syncOnly();
            }
        });
        secondaryRow.addView(syncButton, new LinearLayout.LayoutParams(
                0, dp(46), 1));

        discardButton = new Button(this);
        discardButton.setText("放弃");
        discardButton.setTextSize(15);
        discardButton.setTextColor(Color.rgb(185, 28, 28));
        discardButton.setAllCaps(false);
        discardButton.setVisibility(View.GONE);
        discardButton.setOnClickListener(v -> confirmDiscard());
        secondaryRow.addView(discardButton, new LinearLayout.LayoutParams(
                0, dp(46), 1));

        root.addView(secondaryRow, secParams);

        forceSaveButton = new Button(this);
        forceSaveButton.setText("强制结束并保存");
        forceSaveButton.setTextSize(15);
        forceSaveButton.setTextColor(Color.rgb(146, 64, 14));
        forceSaveButton.setAllCaps(false);
        forceSaveButton.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.rgb(254, 243, 199)));
        forceSaveButton.setVisibility(View.GONE);
        forceSaveButton.setOnClickListener(v -> {
            if (prepareSave()) {
                confirmForceSave();
            }
        });
        LinearLayout.LayoutParams forceParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(46));
        forceParams.setMargins(0, dp(4), 0, 0);
        root.addView(forceSaveButton, forceParams);

        setContentView(root);
    }

    private boolean prepareSave() {
        if (service == null) return false;
        if (isImeComposing()) {
            Toast.makeText(this, R.string.confirm_composition, Toast.LENGTH_SHORT).show();
            return false;
        }
        flushPendingImeOrLocalEdit();
        return true;
    }

    private void flushPendingImeOrLocalEdit() {
        if (!editorChanged || service == null || isImeComposing()) {
            return;
        }
        String current = transcriptView.getText().toString();
        editorChanged = false;
        if (!current.equals(visibleBaseText)) {
            service.submitEdit(visibleBaseDocVersion, visibleBaseText, current);
            visibleBaseText = current;
        }
    }

    private void confirmForceSave() {
        new AlertDialog.Builder(this)
                .setTitle("强制结束并保存？")
                .setMessage("强制结束将保留电脑上已保存的文稿和录音，但尚未上传的音频或修改可能不会被包含。")
                .setPositiveButton("确认强制结束", (dialog, which) -> {
                    if (service != null) {
                        service.forceSaveTranscription();
                    }
                })
                .setNegativeButton("取消", null)
                .show();
    }

    private void confirmDiscard() {
        new AlertDialog.Builder(this)
                .setTitle("放弃本地未同步内容？")
                .setMessage("这将丢弃当前课堂在手机上尚未同步的录音和修改，且无法恢复。")
                .setPositiveButton("确认放弃", (dialog, which) -> {
                    if (service != null) {
                        service.discardLocally();
                    }
                    deferredServerSnapshot = null;
                    editorChanged = false;
                    visibleBaseText = "";
                    visibleBaseDocVersion = 0;
                    updatingText = true;
                    transcriptView.setText("");
                    updatingText = false;
                })
                .setNegativeButton("取消", null)
                .show();
    }

    private void markEditInteraction() {
        lastEditInteraction = System.currentTimeMillis();
        scheduleAutoScroll();
    }

    private void scheduleAutoScroll() {
        autoScrollHandler.removeCallbacks(autoScrollToLatest);
        SyncSessionController.SessionSnapshot snap = latestSnapshot;
        if (snap != null && snap.recordingActive) {
            autoScrollHandler.postDelayed(autoScrollToLatest, 5000);
        }
    }

    private boolean isImeComposing() {
        Editable text = transcriptView.getText();
        int start = BaseInputConnection.getComposingSpanStart(text);
        int end = BaseInputConnection.getComposingSpanEnd(text);
        return start >= 0 && end >= 0 && start != end;
    }

    private void scrollToLatest() {
        if (isImeComposing()) {
            scheduleAutoScroll();
            return;
        }
        SyncSessionController.SessionSnapshot snap = latestSnapshot;
        if (snap == null || !snap.recordingActive) {
            return;
        }
        int end = transcriptView.length();
        transcriptView.setSelection(end);
        lastSelectionStart = end;
        lastSelectionEnd = end;
        scrollView.post(() -> scrollView.fullScroll(ScrollView.FOCUS_DOWN));
    }

    private GradientDrawable rounded(int color, int radiusDp) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setColor(color);
        drawable.setCornerRadius(dp(radiusDp));
        return drawable;
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private void showSettingsDialog() {
        LinearLayout form = new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setPadding(dp(22), dp(12), dp(22), 0);

        TextView urlLabel = new TextView(this);
        urlLabel.setText(R.string.server_url_label);
        form.addView(urlLabel);
        EditText urlInput = new EditText(this);
        urlInput.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        urlInput.setSingleLine(true);
        urlInput.setHint("ws://192.168.1.100:14514/ws");
        urlInput.setText(ServerSettings.getServerUrl(this));
        urlInput.setSelection(urlInput.length());
        form.addView(urlInput);

        TextView tokenLabel = new TextView(this);
        tokenLabel.setText("访问令牌");
        LinearLayout.LayoutParams tokenParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tokenParams.setMargins(0, dp(16), 0, 0);
        form.addView(tokenLabel, tokenParams);
        EditText tokenInput = new EditText(this);
        tokenInput.setInputType(InputType.TYPE_CLASS_TEXT
                | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        tokenInput.setSingleLine(true);
        tokenInput.setHint("与电脑 config.json 中的 token 一致");
        tokenInput.setText(ServerSettings.getAccessToken(this));
        form.addView(tokenInput);

        AlertDialog dialog = new AlertDialog.Builder(this)
                .setTitle("服务器设置")
                .setView(form)
                .setPositiveButton("保存", null)
                .setNegativeButton("取消", null)
                .create();
        dialog.setOnShowListener(ignored -> dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                .setOnClickListener(v -> {
                    String url = urlInput.getText().toString().trim();
                    String token = tokenInput.getText().toString().trim();
                    android.net.Uri uri = android.net.Uri.parse(url);
                    String scheme = uri.getScheme();
                    boolean validScheme = "ws".equals(scheme) || "wss".equals(scheme);
                    if (!validScheme || uri.getHost() == null || !url.endsWith("/ws")) {
                        urlInput.setError("请输入正确地址，例如 ws://192.168.1.100:14514/ws");
                        return;
                    }
                    if (token.isEmpty() || token.startsWith("replace-")) {
                        tokenInput.setError("请输入真实的访问令牌");
                        return;
                    }
                    if (service != null && service.hasUnsyncedData()
                            && service.isBoundToDifferentServer(url)) {
                        new AlertDialog.Builder(this)
                                .setTitle("当前课堂尚未同步")
                                .setMessage("修改服务器地址后，旧课堂不会自动发送到新服务器。请切回原服务器完成同步，或先点击“放弃”。是否仍要保存新设置？")
                                .setPositiveButton("仍要保存", (d, w) -> {
                                    ServerSettings.save(this, url, token);
                                    dialog.dismiss();
                                    Toast.makeText(this, "设置已保存，旧课堂已保持锁定不会自动发送到新服务器",
                                            Toast.LENGTH_LONG).show();
                                })
                                .setNegativeButton("取消", null)
                                .show();
                        return;
                    }
                    ServerSettings.save(this, url, token);
                    dialog.dismiss();
                    Toast.makeText(this, "设置已保存，下次开始转录时生效",
                            Toast.LENGTH_SHORT).show();
                }));
        dialog.show();
    }

    private void requestAndStart() {
        String url = ServerSettings.getServerUrl(this);
        if (ServerSettings.needsConfiguration(this)) {
            showSettingsDialog();
            return;
        }
        if (service != null && service.isBoundToDifferentServer(url)) {
            new AlertDialog.Builder(this)
                    .setTitle("存在未同步的旧课堂")
                    .setMessage("当前课堂绑定在另一台服务器上，已阻止自动发送。请切回原服务器同步，或点击“放弃”后再开始新课堂。")
                    .setPositiveButton("知道了", null)
                    .show();
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            String[] permissions;
            if (Build.VERSION.SDK_INT >= 33) {
                permissions = new String[]{Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS};
            } else {
                permissions = new String[]{Manifest.permission.RECORD_AUDIO};
            }
            requestPermissions(permissions, 42);
            return;
        }
        startTranscription();
    }

    private void startTranscription() {
        deferredServerSnapshot = null;
        editorChanged = false;
        visibleBaseText = "";
        visibleBaseDocVersion = 0;
        updatingText = true;
        transcriptView.setText("");
        updatingText = false;
        Intent intent = new Intent(this, RecordingService.class).setAction(RecordingService.ACTION_START);
        startForegroundService(intent);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == 42 && grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startTranscription();
        } else if (requestCode == 42) {
            Toast.makeText(this, "需要麦克风权限才能转录", Toast.LENGTH_LONG).show();
        }
    }

    private void updateUiFromSnapshot(SyncSessionController.SessionSnapshot snap) {
        SyncSessionController.SessionState st = snap.sessionState;
        boolean paused = st == SyncSessionController.SessionState.PAUSED;
        boolean saving = st == SyncSessionController.SessionState.SAVING;
        boolean incompleteSavePaused = paused && snap.saveIncompletePaused;
        boolean active = snap.recordingActive || st == SyncSessionController.SessionState.CONNECTING;
        boolean hasUnsynced = snap.pendingEditCount > 0 || snap.queuedSeconds > 0.05 || snap.pendingEventCount > 0;

        statusView.setText(snap.statusMessage);
        if ((st == SyncSessionController.SessionState.DONE && !snap.saveComplete)
                || incompleteSavePaused
                || (!snap.connected && active)) {
            statusView.setBackground(rounded(Color.rgb(254, 243, 199), 12));
            statusView.setTextColor(Color.rgb(146, 64, 14));
        } else {
            statusView.setBackground(rounded(Color.rgb(219, 234, 254), 12));
            statusView.setTextColor(Color.rgb(30, 64, 175));
        }

        // Distinct upload backlog vs recognition lag.
        int qSec = (int) Math.ceil(snap.queuedSeconds);
        int lagSec = (int) Math.round(snap.recognitionLagSeconds);
        String suffix = snap.pendingEditCount > 0
                ? getString(R.string.pending_edit_suffix, snap.pendingEditCount) : "";
        metricsView.setText(getString(R.string.sync_metrics, qSec / 60, qSec % 60, lagSec, suffix));

        updateSyncBadge(snap.syncState);

        // Incomplete save / audio gap / storage warning banner (amber, readable Chinese).
        String warning = buildWarningText(snap);
        if (warning != null) {
            warningBannerView.setText(warning);
            warningBannerView.setVisibility(View.VISIBLE);
        } else {
            warningBannerView.setVisibility(View.GONE);
        }

        startButton.setText(active ? "暂停" : paused ? "继续转录" : "开始使用麦克风转录");
        startButton.setEnabled(!saving);
        saveButton.setText(incompleteSavePaused ? "重试保存" : "保存");
        saveButton.setEnabled(paused);
        forceSaveButton.setVisibility(incompleteSavePaused ? View.VISIBLE : View.GONE);
        forceSaveButton.setEnabled(incompleteSavePaused);
        syncButton.setVisibility(paused && hasUnsynced ? View.VISIBLE : View.GONE);
        syncButton.setEnabled(paused && hasUnsynced && snap.syncState != SyncSessionController.SyncState.SERVER_MISMATCH);
        discardButton.setVisibility((paused || snap.syncState == SyncSessionController.SyncState.SERVER_MISMATCH)
                && (hasUnsynced || incompleteSavePaused)
                ? View.VISIBLE : View.GONE);
        transcriptView.setEnabled(!saving && st != SyncSessionController.SessionState.DONE);

        timer.removeCallbacks(tick);
        if (snap.recordingActive) {
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            timer.post(tick);
            scheduleAutoScroll();
        } else {
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            autoScrollHandler.removeCallbacks(autoScrollToLatest);
        }
    }

    private void updateSyncBadge(SyncSessionController.SyncState syncState) {
        switch (syncState) {
            case SYNCED:
                syncBadgeView.setText("已同步");
                syncBadgeView.setTextColor(Color.rgb(22, 101, 52));
                syncBadgeView.setBackground(rounded(Color.rgb(220, 252, 231), 10));
                break;
            case SYNCING:
                syncBadgeView.setText("同步中");
                syncBadgeView.setTextColor(Color.rgb(30, 64, 175));
                syncBadgeView.setBackground(rounded(Color.rgb(219, 234, 254), 10));
                break;
            case PENDING:
                syncBadgeView.setText("待同步");
                syncBadgeView.setTextColor(Color.rgb(146, 64, 14));
                syncBadgeView.setBackground(rounded(Color.rgb(254, 243, 199), 10));
                break;
            case DISCONNECTED:
                syncBadgeView.setText("待同步（离线）");
                syncBadgeView.setTextColor(Color.rgb(154, 52, 18));
                syncBadgeView.setBackground(rounded(Color.rgb(255, 237, 213), 10));
                break;
            case SERVER_MISMATCH:
                syncBadgeView.setText("服务器不匹配");
                syncBadgeView.setTextColor(Color.rgb(153, 27, 27));
                syncBadgeView.setBackground(rounded(Color.rgb(254, 226, 226), 10));
                break;
        }
    }

    private static String buildWarningText(SyncSessionController.SessionSnapshot snap) {
        return SyncSessionController.formatWarningSummary(snap);
    }

    /**
     * Minimal Editable.replace(...) preserving cursor/selection and respecting
     * Unicode code-point boundaries (never splits a surrogate pair).
     */
    private void applyServerText(String target, int docVersion) {
        String current = target == null ? "" : target;
        String previous = visibleBaseText;
        if (previous.equals(current)) {
            visibleBaseText = current;
            visibleBaseDocVersion = docVersion;
            return;
        }

        Editable editable = transcriptView.getText();
        int selStart = transcriptView.getSelectionStart();
        int selEnd = transcriptView.getSelectionEnd();

        DiffEngine.TextChange span = DiffEngine.changedSpan(previous, current);
        updatingText = true;
        try {
            editable.replace(span.startUtf16, span.oldEndUtf16, current, span.startUtf16, span.newEndUtf16);
            int delta = span.newEndUtf16 - span.oldEndUtf16;
            int newLen = editable.length();
            int newSelStart = adjustSelection(selStart, span.startUtf16, span.oldEndUtf16, delta, newLen);
            int newSelEnd = adjustSelection(selEnd, span.startUtf16, span.oldEndUtf16, delta, newLen);
            if (newSelStart >= 0 && newSelEnd >= 0) {
                transcriptView.setSelection(newSelStart, newSelEnd);
            }
            visibleBaseText = current;
            visibleBaseDocVersion = docVersion;
            lastSelectionStart = transcriptView.getSelectionStart();
            lastSelectionEnd = transcriptView.getSelectionEnd();
        } finally {
            updatingText = false;
        }
    }

    private static int adjustSelection(int pos, int editStart, int editEnd, int delta, int newLen) {
        if (pos < 0) {
            return -1;
        }
        int adjusted;
        if (pos <= editStart) {
            adjusted = pos;
        } else if (pos >= editEnd) {
            adjusted = pos + delta;
        } else {
            adjusted = editEnd + delta;
        }
        return Math.max(0, Math.min(adjusted, newLen));
    }

    @Override
    public void onSnapshot(SyncSessionController.SessionSnapshot snapshot) {
        latestSnapshot = snapshot;
        updateUiFromSnapshot(snapshot);
        // Defer server text refresh while Chinese IME is actively composing.
        if (isImeComposing()) {
            deferredServerSnapshot = snapshot;
            return;
        }
        deferredServerSnapshot = null;
        if (editorChanged && service != null) {
            // An IME may finish by removing its composing span without a text
            // change. Commit against the frozen screen before applying new text.
            flushPendingImeOrLocalEdit();
            snapshot = service.getSnapshot();
            if (snapshot == null) return;
        }
        applyServerText(snapshot.displayedText, snapshot.docVersion);
        if (snapshot.recordingActive && System.currentTimeMillis() - lastEditInteraction >= 5000) {
            scrollToLatest();
        }
    }

    @Override
    public void onNotice(String message) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show();
    }

    @Override
    protected void onStart() {
        super.onStart();
        bindService(new Intent(this, RecordingService.class), connection, Context.BIND_AUTO_CREATE);
        autoScrollHandler.post(selectionWatcher);
    }

    @Override
    protected void onStop() {
        if (bound) {
            if (service != null) {
                flushPendingImeOrLocalEdit();
                service.setListener(null);
            }
            unbindService(connection);
            bound = false;
        }
        timer.removeCallbacks(tick);
        autoScrollHandler.removeCallbacks(autoScrollToLatest);
        autoScrollHandler.removeCallbacks(selectionWatcher);
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        timer.removeCallbacks(tick);
        autoScrollHandler.removeCallbacksAndMessages(null);
        super.onDestroy();
    }
}
