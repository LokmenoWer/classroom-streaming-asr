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
    private EditText transcriptView;
    private ScrollView scrollView;
    private Button startButton;
    private Button saveButton;
    private boolean updatingText;
    private int changeStart;
    private int changeBefore;
    private int changeAfter;
    private long lastTailWarning;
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
            if (service != null && service.getState() == RecordingService.RECORDING) {
                long seconds = Math.max(0, (System.currentTimeMillis() - service.getStartedAt()) / 1000);
                statusView.setText(String.format(Locale.getDefault(), "正在转录  %02d:%02d", seconds / 60, seconds % 60));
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
        root.setPadding(dp(22), dp(24), dp(22), dp(20));
        root.setBackgroundColor(Color.rgb(248, 250, 252));
        root.setLayoutParams(new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        TextView title = new TextView(this);
        title.setText("课堂流式转录");
        title.setTextSize(28);
        title.setTextColor(Color.rgb(15, 23, 42));
        title.setTypeface(null, android.graphics.Typeface.BOLD);
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.addView(title, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        ImageButton settingsButton = new ImageButton(this);
        settingsButton.setImageResource(android.R.drawable.ic_menu_manage);
        settingsButton.setColorFilter(Color.rgb(71, 85, 105));
        settingsButton.setBackgroundColor(Color.TRANSPARENT);
        settingsButton.setContentDescription("服务器设置");
        settingsButton.setPadding(dp(10), dp(10), dp(10), dp(10));
        settingsButton.setOnClickListener(v -> showSettingsDialog());
        header.addView(settingsButton, new LinearLayout.LayoutParams(dp(52), dp(52)));
        root.addView(header);

        TextView server = new TextView(this);
        server.setText("v" + BuildConfig.VERSION_NAME + " · 480ms 草稿 · Qwen 1.7B 自动校正");
        server.setTextSize(13);
        server.setTextColor(Color.rgb(100, 116, 139));
        LinearLayout.LayoutParams serverParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        serverParams.setMargins(0, dp(3), 0, dp(18));
        root.addView(server, serverParams);

        statusView = new TextView(this);
        statusView.setText("准备就绪");
        statusView.setTextSize(15);
        statusView.setTextColor(Color.rgb(30, 64, 175));
        statusView.setGravity(Gravity.CENTER_VERTICAL);
        statusView.setPadding(dp(16), dp(13), dp(16), dp(13));
        statusView.setBackground(rounded(Color.rgb(219, 234, 254), 12));
        root.addView(statusView);

        TextView label = new TextView(this);
        label.setText("已校正文字可随时修改 · 实时尾部自动更新");
        label.setTextSize(14);
        label.setTextColor(Color.rgb(71, 85, 105));
        LinearLayout.LayoutParams labelParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        labelParams.setMargins(0, dp(22), 0, dp(8));
        root.addView(label, labelParams);

        scrollView = new ScrollView(this);
        scrollView.setFillViewport(true);
        scrollView.setPadding(dp(16), dp(14), dp(16), dp(14));
        scrollView.setBackground(rounded(Color.WHITE, 14));
        scrollView.setOnTouchListener((view, event) -> {
            markEditInteraction();
            return false;
        });
        transcriptView = new EditText(this);
        transcriptView.setHint("点击“开始使用麦克风转录”，允许麦克风权限后说话。\n\n已校正的前文随时可以修改，实时尾部会在校正后开放编辑；暂停后可修改全部文字并保存。");
        transcriptView.setTextSize(21);
        transcriptView.setLineSpacing(dp(5), 1);
        transcriptView.setTextColor(Color.rgb(30, 41, 59));
        transcriptView.setHintTextColor(Color.rgb(100, 116, 139));
        transcriptView.setInputType(InputType.TYPE_CLASS_TEXT
                | InputType.TYPE_TEXT_FLAG_MULTI_LINE
                | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        transcriptView.setSingleLine(false);
        transcriptView.setGravity(Gravity.TOP | Gravity.START);
        transcriptView.setBackground(null);
        transcriptView.setOnTouchListener((view, event) -> {
            markEditInteraction();
            return false;
        });
        transcriptView.setOnFocusChangeListener((view, hasFocus) -> markEditInteraction());
        transcriptView.addTextChangedListener(new TextWatcher() {
            @Override
            public void beforeTextChanged(CharSequence text, int start, int count, int after) {
                changeStart = start;
                changeBefore = count;
            }

            @Override
            public void onTextChanged(CharSequence text, int start, int before, int count) {
                changeAfter = count;
            }

            @Override
            public void afterTextChanged(Editable text) {
                if (updatingText || service == null) {
                    return;
                }
                markEditInteraction();
                int oldStableLength = service.getStableLength();
                if (changeStart < 0 || changeStart + changeBefore > oldStableLength) {
                    String current = service.getTranscript();
                    updatingText = true;
                    text.replace(0, text.length(), current);
                    transcriptView.setSelection(Math.min(changeStart, current.length()));
                    updatingText = false;
                    long now = System.currentTimeMillis();
                    if (now - lastTailWarning > 1500) {
                        Toast.makeText(MainActivity.this,
                                "实时尾部校正完成后即可修改，前面的文字可直接编辑",
                                Toast.LENGTH_SHORT).show();
                        lastTailWarning = now;
                    }
                    return;
                }
                int newStableLength = oldStableLength - changeBefore + changeAfter;
                String editedStable = text.subSequence(0, newStableLength).toString();
                service.updateStableText(editedStable, newStableLength);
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
            if (service != null && service.isActive()) {
                service.stopTranscription();
            } else if (service != null && service.getState() == RecordingService.PAUSED) {
                service.resumeTranscription(transcriptView.getText().toString());
            } else {
                requestAndStart();
            }
        });
        LinearLayout.LayoutParams startParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(56));
        startParams.setMargins(0, dp(18), 0, 0);
        root.addView(startButton, startParams);

        saveButton = new Button(this);
        saveButton.setText("保存");
        saveButton.setTextSize(16);
        saveButton.setAllCaps(false);
        saveButton.setEnabled(false);
        saveButton.setOnClickListener(v -> {
            if (service != null) {
                service.saveTranscription(transcriptView.getText().toString());
            }
        });
        LinearLayout.LayoutParams saveParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(50));
        saveParams.setMargins(0, dp(6), 0, 0);
        root.addView(saveButton, saveParams);

        setContentView(root);
    }

    private void markEditInteraction() {
        lastEditInteraction = System.currentTimeMillis();
        scheduleAutoScroll();
    }

    private void scheduleAutoScroll() {
        autoScrollHandler.removeCallbacks(autoScrollToLatest);
        if (service != null && service.getState() != RecordingService.PAUSED
                && service.getState() != RecordingService.SAVING
                && service.getState() != RecordingService.STOPPING) {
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
        if (service != null && (service.getState() == RecordingService.PAUSED
                || service.getState() == RecordingService.SAVING
                || service.getState() == RecordingService.STOPPING)) {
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
        urlLabel.setText("服务器地址（以 /ws 结尾）");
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
                    ServerSettings.save(this, url, token);
                    dialog.dismiss();
                    Toast.makeText(this, "设置已保存，下次开始转录时生效",
                            Toast.LENGTH_SHORT).show();
                }));
        dialog.show();
    }

    private void requestAndStart() {
        if (ServerSettings.needsConfiguration(this)) {
            showSettingsDialog();
            return;
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M
                && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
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
        transcriptView.setText("");
        Intent intent = new Intent(this, RecordingService.class).setAction(RecordingService.ACTION_START);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent);
        } else {
            startService(intent);
        }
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

    private void updateButtonStates(int state) {
        boolean active = state == RecordingService.CONNECTING
                || state == RecordingService.RECORDING
                || state == RecordingService.STOPPING;
        boolean paused = state == RecordingService.PAUSED;
        startButton.setText(active ? "暂停" : paused ? "继续转录" : "开始使用麦克风转录");
        startButton.setEnabled(state != RecordingService.STOPPING && state != RecordingService.SAVING);
        saveButton.setEnabled(paused);
        transcriptView.setEnabled(state != RecordingService.SAVING);
    }

    @Override
    public void onState(int state, String message) {
        statusView.setText(message);
        updateButtonStates(state);
        timer.removeCallbacks(tick);
        if (state == RecordingService.RECORDING) {
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            timer.post(tick);
        } else {
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        }
        if (state == RecordingService.RECORDING) {
            scheduleAutoScroll();
        } else if (state == RecordingService.PAUSED || state == RecordingService.SAVING
                || state == RecordingService.STOPPING || state == RecordingService.IDLE
                || state == RecordingService.ERROR) {
            autoScrollHandler.removeCallbacks(autoScrollToLatest);
        }
    }

    private void replaceChangedText(String current) {
        Editable editable = transcriptView.getText();
        String previous = editable.toString();
        int prefix = 0;
        int maximumPrefix = Math.min(previous.length(), current.length());
        while (prefix < maximumPrefix && previous.charAt(prefix) == current.charAt(prefix)) {
            prefix++;
        }
        int suffix = 0;
        int maximumSuffix = maximumPrefix - prefix;
        while (suffix < maximumSuffix
                && previous.charAt(previous.length() - 1 - suffix)
                == current.charAt(current.length() - 1 - suffix)) {
            suffix++;
        }
        updatingText = true;
        editable.replace(prefix, previous.length() - suffix,
                current.substring(prefix, current.length() - suffix));
        lastSelectionStart = transcriptView.getSelectionStart();
        lastSelectionEnd = transcriptView.getSelectionEnd();
        updatingText = false;
    }

    @Override
    public void onTranscript(String text) {
        String current = service != null ? service.getTranscript() : text;
        if (!current.equals(transcriptView.getText().toString())) {
            replaceChangedText(current);
        }
        if (System.currentTimeMillis() - lastEditInteraction >= 5000) {
            scrollToLatest();
        } else {
            scheduleAutoScroll();
        }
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
                service.updateEditedText(transcriptView.getText().toString());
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
