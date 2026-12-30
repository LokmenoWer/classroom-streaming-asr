package moe.pigqwq.classroomasr;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ComponentName;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.text.InputFilter;
import android.view.Gravity;
import android.view.View;
import android.view.inputmethod.InputMethodManager;
import android.widget.BaseAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.PopupMenu;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Consumer;

import static android.view.ViewGroup.LayoutParams.MATCH_PARENT;
import static android.view.ViewGroup.LayoutParams.WRAP_CONTENT;
import static moe.pigqwq.classroomasr.HistoryData.*;
import static moe.pigqwq.classroomasr.HistoryViews.*;

/** Separate navigation and transport. Going back to a lecture never sends a recording start. */
public final class HistoryActivity extends Activity {
    private static final String[] CATEGORIES = {"全部", "星标", "待核对", "本机文稿", "未结束", "回收站"};
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper());
    private final List<Item> rows = new ArrayList<>();
    private final List<Part> shown = new ArrayList<>();
    private HistoryViews ui;
    private HistoryClient client;
    private HistoryPlayer player;
    private HistoryArchive archive;
    private HistoryDelivery delivery;
    private RecordingService recording;
    private boolean bound, loading, writing, cached, local, failedOnly, seeking, reading;
    private int category, generation, scrollIndex, scrollOffset;
    private String address, token, query = "", cursor = "", inside = "", activeId = "";
    private Future<?> job;
    private Detail detail;
    private LinearLayout root, filters;
    private ListView list;
    private BaseAdapter adapter;
    private TextView summary, elapsed;
    private Button more, play, speed, problems;
    private SeekBar slider;
    private final Runnable search = () -> loadPage(false);

    private final ServiceConnection connection = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName name, IBinder binder) {
            recording = ((RecordingService.LocalBinder) binder).getService();
            if (detail != null) {
                if (!canPlay()) player.pause();
                renderDetail(true);
            }
        }
        @Override public void onServiceDisconnected(ComponentName name) {
            recording = null;
            player.pause();
        }
    };

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        ui = new HistoryViews(this);
        address = ServerSettings.getServerUrl(this);
        token = ServerSettings.getAccessToken(this);
        archive = new HistoryArchive(getNoBackupFilesDir(), address, token);
        client = new HistoryClient(address, token);
        player = new HistoryPlayer(this, address, token, this::playbackChanged);
        delivery = new HistoryDelivery(this, address, token);
        if (state != null) {
            category = state.getInt("category");
            query = state.getString("query", "");
            scrollIndex = state.getInt("index");
            delivery.restore(state);
            String id = state.getString("lecture");
            if (id != null) {
                inside = state.getString("inside", "");
                failedOnly = state.getBoolean("failed");
                open(id, state.getBoolean("local"));
                return;
            }
        }
        library();
    }

    @Override protected void onStart() {
        super.onStart();
        bound = bindService(new Intent(this, RecordingService.class), connection, BIND_AUTO_CREATE);
    }

    @Override protected void onStop() {
        player.pause();
        if (bound) unbindService(connection);
        recording = null;
        bound = false;
        super.onStop();
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        out.putInt("category", category);
        out.putString("query", query);
        out.putInt("index", scrollIndex);
        delivery.save(out);
        if (detail != null) {
            out.putString("lecture", detail.item.id);
            out.putString("inside", inside);
            out.putBoolean("failed", failedOnly);
            out.putBoolean("local", local);
        }
    }

    @Override protected void onDestroy() {
        generation++;
        main.removeCallbacksAndMessages(null);
        player.close();
        delivery.close();
        if (!writing) { client.close(); io.shutdownNow(); }
        else { io.execute(client::close); io.shutdown(); }
        super.onDestroy();
    }

    @Override public void onBackPressed() { back(); }

    private void back() {
        if (writing || delivery.exporting()) { toast("请等待保存完成"); return; }
        if (reading || detail != null) library();
        else finish();
    }

    private void newScreen(String title, String action, Consumer<View> menu) {
        main.removeCallbacks(search);
        View focused = getCurrentFocus();
        if (focused != null) {
            getSystemService(InputMethodManager.class).hideSoftInputFromWindow(focused.getWindowToken(), 0);
        }
        root = ui.line(false);
        root.setBackgroundColor(SURFACE);
        ui.pad(root, 16, 6);
        root.setFocusableInTouchMode(true);
        LinearLayout header = ui.line(true);
        header.addView(ui.action("返回", this::back));
        TextView heading = ui.label(title, 19, INK, true);
        heading.setGravity(Gravity.CENTER);
        header.addView(heading, ui.fill());
        Button right = ui.action(action, () -> {});
        right.setOnClickListener(menu::accept);
        header.addView(right);
        root.addView(header);
        setContentView(root);
        root.requestFocus();
    }

    private interface Work<T> { T run() throws Exception; }

    private void cancelRead() {
        if (writing) return;
        generation++;
        if (job != null && !job.isDone()) job.cancel(true);
        loading = false;
    }

    private <T> void run(boolean write, Work<T> work, Consumer<T> ok, Consumer<Exception> failed) {
        if (writing) { toast("正在保存修改"); return; }
        cancelRead();
        final int id = generation;
        loading = true;
        writing = write;
        job = io.submit(() -> {
            try {
                T result = work.run();
                main.post(() -> {
                    if (id != generation || isFinishing()) return;
                    loading = writing = false;
                    ok.accept(result);
                });
            } catch (Exception e) {
                main.post(() -> {
                    if (id != generation || isFinishing()) return;
                    loading = writing = false;
                    failed.accept(e);
                });
            }
        });
    }

    private void library() {
        cancelRead();
        player.reset();
        detail = null;
        reading = false;
        inside = "";
        failedOnly = false;
        newScreen("历史会话", "管理", this::libraryMenu);
        EditText field = ui.search("搜索标题、备注或文稿", query, text -> {
            query = text;
            main.removeCallbacks(search);
            cancelRead();
            scrollIndex = scrollOffset = 0;
            main.postDelayed(search, 300);
        });
        field.setFilters(new InputFilter[]{new InputFilter.LengthFilter(128)});
        root.addView(field);
        HorizontalScrollView strip = new HorizontalScrollView(this);
        strip.setHorizontalScrollBarEnabled(false);
        filters = ui.line(true);
        for (int i = 0; i < CATEGORIES.length; i++) {
            int choice = i;
            Button chip = ui.action(CATEGORIES[i], () -> {
                main.removeCallbacks(search);
                category = choice;
                styleFilters();
                scrollIndex = scrollOffset = 0;
                loadPage(false);
            });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(WRAP_CONTENT, ui.dp(42));
            lp.setMargins(0, ui.dp(12), ui.dp(8), ui.dp(6));
            filters.addView(chip, lp);
        }
        strip.addView(filters);
        root.addView(strip);
        styleFilters();
        strip.post(() -> strip.scrollTo(Math.max(0, filters.getChildAt(category).getLeft() - ui.dp(80)), 0));
        LinearLayout head = ui.line(true);
        summary = ui.label("", 13, MUTED, false);
        head.addView(summary, ui.fill());
        head.addView(ui.action("刷新", () -> loadPage(false)));
        root.addView(head);
        list = ui.list();
        more = ui.action("加载更多", () -> loadPage(true));
        list.addFooterView(more, null, false);
        adapter = ui.adapter(rows, (cell, row) -> cell.catalog(row, () -> {
            if (writing) return;
            scrollIndex = list.getFirstVisiblePosition();
            scrollOffset = list.getChildCount() == 0 ? 0 : list.getChildAt(0).getTop() - list.getPaddingTop();
            open(row.id, isLocalFilter());
        }));
        list.setAdapter(adapter);
        root.addView(list, ui.rest());
        loadPage(false);
    }

    private void styleFilters() {
        for (int i = 0; i < filters.getChildCount(); i++) {
            Button chip = (Button) filters.getChildAt(i);
            chip.setSelected(i == category);
            chip.setTextColor(i == category ? PAPER : INK);
            chip.setBackground(ui.background(i == category ? BLUE : PAPER, 24));
        }
    }

    private boolean isLocalFilter() { return "local".equals(FILTERS[category]); }

    private void loadPage(boolean append) {
        if (writing || (append && (loading || cursor.isEmpty()))) return;
        String term = query.trim(), filter = FILTERS[category], key = append ? cursor : "";
        boolean offline = isLocalFilter();
        if (!append) { rows.clear(); cursor = ""; adapter.notifyDataSetChanged(); }
        more.setVisibility(View.GONE);
        summary.setTextColor(MUTED);
        summary.setText(offline ? "正在读取文稿…" : "正在连接电脑…");
        run(false, () -> offline ? archive.search(term) : client.list(term, filter, key, 40), page -> {
            for (Item item : page.rows) {
                if (rows.stream().noneMatch(r -> r.id.equals(item.id))) rows.add(item);
            }
            cursor = page.cursor;
            more.setVisibility(cursor.isEmpty() ? View.GONE : View.VISIBLE);
            if (rows.isEmpty()) {
                String[] empty = {"结束并保存第一节课后，在这里查看文稿和原声。", "在会话详情点星标收藏课程。", "没有待核对的课程。",
                        "暂无本机文稿，可在详情中手动保留。", "没有未结束的课程。", "回收站是空的。"};
                summary.setText(term.isEmpty() ? empty[category] : "没有匹配的课程，请更换关键词。");
            } else {
                String scope = offline ? "本机副本 · 可离线阅读" : category == 5 ? "回收站 · 可以恢复" : "电脑文稿";
                summary.setText(getString(R.string.history_count, scope, page.total));
            }
            if (page.skipped > 0) summary.append(getString(R.string.history_skipped, page.skipped));
            adapter.notifyDataSetChanged();
            if (!append && scrollIndex < rows.size()) list.setSelectionFromTop(scrollIndex, scrollOffset);
        }, error -> {
            summary.setTextColor(GOLD);
            summary.setText(HistoryClient.message(error));
            more.setVisibility(append ? View.VISIBLE : View.GONE);
        });
    }

    private void libraryMenu(View anchor) {
        PopupMenu menu = new PopupMenu(this, anchor);
        boolean keep = ServerSettings.keepText(this);
        menu.getMenu().add("保存后自动保留本机文稿").setCheckable(true).setChecked(keep)
                .setOnMenuItemClickListener(entry -> {
                    ServerSettings.keepText(this, !keep);
                    toast(keep ? "不再自动保留，已有副本不受影响" : "保存后将保留本机文稿");
                    return true;
                });
        option(menu, "清除当前服务器的本机文稿", () -> confirm("清除本机文稿？", "只会移除当前服务器在本机的文字副本。电脑上的文件不受影响。",
                "清除", () -> run(true, () -> { archive.clear(); return true; },
                        ignored -> { toast("已清除本机文稿"); loadPage(false); }, this::report)));
        menu.show();
    }

    private void open(String id, boolean offline) {
        cancelRead();
        reading = true;
        local = offline;
        player.reset();
        activeId = "";
        newScreen(offline ? "本机文稿" : "会话详情", "重试", v -> open(id, offline));
        TextView progress = ui.label("正在打开文稿…", 16, MUTED, false);
        ui.pad(progress, 10, 18);
        root.addView(progress);
        run(false, () -> {
            Detail value = offline ? archive.read(id) : client.read(id);
            if (!offline && archive.has(id)) refreshArchive(value);
            return value;
        }, value -> {
            reading = false;
            apply(value, false);
        }, error -> {
            progress.setText(HistoryClient.message(error));
            if (!offline && archive.has(id)) root.addView(ui.action("打开本机副本", () -> open(id, true)));
            if (offline) root.addView(ui.action("从电脑读取", () -> open(id, false)));
        });
    }

    private void refreshArchive(Detail value) {
        try { archive.save(value); }
        catch (Exception failed) { main.post(() -> toast("本机副本更新失败，请检查手机存储空间。")); }
    }

    private void apply(Detail value, boolean preserve) {
        detail = value;
        cached = archive.has(value.item.id);
        if (!local && recording != null) recording.refreshSaved(address, token, value);
        renderDetail(preserve);
    }

    private boolean canPlay() {
        if (recording == null || local || detail == null || detail.item.audio <= 0) return false;
        SyncSessionController.SessionSnapshot current = recording.getSnapshot();
        return current != null && (current.sessionState == SyncSessionController.SessionState.IDLE
                || current.sessionState == SyncSessionController.SessionState.DONE);
    }

    private void renderDetail(boolean preserve) {
        int first = preserve && list != null ? list.getFirstVisiblePosition() : 0;
        int offset = preserve && list != null && list.getChildCount() > 0
                ? list.getChildAt(0).getTop() - list.getPaddingTop() : 0;
        Item item = detail.item;
        boolean playable = canPlay();
        newScreen(local ? "本机文稿" : "会话详情", "更多", this::actions);
        root.addView(ui.search("在这节课内查找", inside, text -> {
            inside = text;
            filterText();
            list.setSelection(0);
        }));
        list = ui.list();
        LinearLayout intro = ui.line(false);
        intro.setBackground(ui.background(PAPER, 16));
        ui.pad(intro, 16, 14);
        TextView name = ui.label((item.starred ? "★  " : "") + item.title, 20, INK, true);
        name.setTextIsSelectable(true);
        intro.addView(name);
        TextView info = ui.label(item.info(), 13, MUTED, false);
        ui.pad(info, 0, 7);
        intro.addView(info);
        if (!detail.note.isEmpty()) {
            TextView note = ui.label(detail.note, 15, INK, false);
            note.setTextIsSelectable(true);
            ui.pad(note, 0, 5);
            intro.addView(note);
        }
        if (local) intro.addView(ui.label("这是本机副本，点击更多可查看电脑最新版。", 14, MUTED, false));
        else if (item.unfinished) intro.addView(ui.label("课程尚未结束，仅显示电脑已收到的部分。", 14, GOLD, false));
        else if (item.audio == 0) intro.addView(ui.label("录音不可用，仍可阅读和导出文稿。", 14, MUTED, false));
        else if (!playable) intro.addView(ui.label("当前录音结束后可以回听。", 14, MUTED, false));
        if (!detail.warning.isEmpty()) intro.addView(ui.label(detail.warning, 14, GOLD, false));
        if (!local && item.organize && !item.trashed) {
            LinearLayout tools = ui.line(true);
            tools.addView(ui.action(item.starred ? "取消星标" : "设为星标", () -> change("starred", !item.starred)));
            tools.addView(ui.action("标题和备注", () -> editor(null)));
            intro.addView(tools);
        }
        LinearLayout section = ui.line(true);
        summary = ui.label("课堂文稿", 15, INK, true);
        section.addView(summary, ui.fill());
        problems = ui.action("只看待核对", () -> { failedOnly = !failedOnly; filterText(); });
        boolean suspect = detail.parts.stream().anyMatch(p -> p.failed && p.visible());
        if (suspect) section.addView(problems);
        else failedOnly = false;
        intro.addView(section);
        list.addHeaderView(intro, null, false);
        adapter = ui.adapter(shown, (cell, part) -> {
            boolean active = player.playing() && activeId.equals(part.id);
            cell.speech(part, inside.trim(), active,
                    playable && part.start < item.audio ? () -> {
                        if (active) player.pause();
                        else if (canPlay()) player.play(item, part.start);
                    } : null,
                    !local && item.edit ? () -> editor(part) : null);
        });
        list.setAdapter(adapter);
        root.addView(list, ui.rest());
        filterText();
        if (preserve) list.setSelectionFromTop(first, offset);
        if (playable) buildPlayback(item);
        else play = null;
    }

    private void filterText() {
        shown.clear();
        String term = inside.trim().toLowerCase(Locale.ROOT);
        for (Part p : detail.parts) {
            if (p.visible() && (!failedOnly || p.failed) && (term.isEmpty()
                    || p.text.toLowerCase(Locale.ROOT).contains(term))) shown.add(p);
        }
        problems.setText(failedOnly ? "显示全部" : "只看待核对");
        summary.setText(shown.isEmpty() ? term.isEmpty() ? "暂无文稿" : "未找到匹配片段"
                : (failedOnly ? "待核对" : "课堂文稿") + "  ·  " + shown.size() + " 段");
        adapter.notifyDataSetChanged();
    }

    private void buildPlayback(Item item) {
        LinearLayout box = ui.line(false);
        box.setBackground(ui.background(PAPER, 18));
        ui.pad(box, 10, 5);
        LinearLayout timeline = ui.line(true);
        elapsed = ui.label("", 12, MUTED, false);
        timeline.addView(elapsed);
        slider = new SeekBar(this);
        slider.setMax(10000);
        slider.setContentDescription("回听进度");
        slider.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onStartTrackingTouch(SeekBar bar) { seeking = true; }
            @Override public void onStopTrackingTouch(SeekBar bar) {
                seeking = false;
                player.seek(item, item.audio * bar.getProgress() / bar.getMax());
            }
            @Override public void onProgressChanged(SeekBar bar, int point, boolean user) {
                if (user) elapsed.setText(clock(item.audio * point / bar.getMax()));
            }
        });
        timeline.addView(slider, ui.fill());
        timeline.addView(ui.label(clock(item.audio), 12, MUTED, false));
        box.addView(timeline);
        LinearLayout bar = ui.line(true);
        speed = ui.action("1×", this::chooseRate);
        bar.addView(speed);
        Button rewind = ui.action("−10", () -> player.seek(item, player.position() - RATE * 10));
        rewind.setContentDescription("后退十秒");
        bar.addView(rewind, ui.fill());
        play = ui.action("播放", () -> { if (canPlay()) player.toggle(item); });
        play.setTextColor(PAPER);
        play.setBackground(ui.background(BLUE, 24));
        bar.addView(play, new LinearLayout.LayoutParams(ui.dp(76), ui.dp(46)));
        Button forward = ui.action("+10", () -> player.seek(item, player.position() + RATE * 10));
        forward.setContentDescription("前进十秒");
        bar.addView(forward, ui.fill());
        bar.addView(ui.action("定位", () -> {
            for (int i = 0; i < shown.size(); i++) {
                Part part = shown.get(i);
                if (part.start <= player.position() && player.position() < part.end) {
                    list.setSelectionFromTop(i + 1, ui.dp(4));
                    return;
                }
            }
            toast("当前没有匹配的文稿片段");
        }));
        box.addView(bar);
        root.addView(box);
        playbackChanged(null);
    }

    private void chooseRate() {
        PopupMenu menu = new PopupMenu(this, speed);
        for (float value : new float[]{0.75f, 1f, 1.25f, 1.5f, 1.75f, 2f}) {
            option(menu, rate(value), () -> player.speed(value));
        }
        menu.show();
    }

    private static String rate(float value) {
        return Float.toString(value).replaceAll("\\.0$", "") + "×";
    }

    private void playbackChanged(String error) {
        if (error != null) toast(error);
        if (play == null || detail == null || reading || isDestroyed()) return;
        if (!seeking) {
            elapsed.setText(clock(player.position()));
            slider.setProgress((int) (player.position() * slider.getMax() / Math.max(1, detail.item.audio)));
        }
        play.setText(!player.playing() ? "播放" : player.waiting() ? "缓冲中" : "暂停");
        speed.setText(rate(player.speed()));
        String current = "";
        if (player.playing()) for (Part p : shown) {
            if (p.start <= player.position() && p.end > player.position()) { current = p.id; break; }
        }
        if (!current.equals(activeId)) {
            activeId = current;
            adapter.notifyDataSetChanged();
        }
    }

    private void actions(View anchor) {
        if (writing) return;
        PopupMenu menu = new PopupMenu(this, anchor);
        Item item = detail.item;
        option(menu, local ? "查看电脑最新版" : "刷新会话", () -> open(item.id, false));
        option(menu, "复制全文", () -> {
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText(item.title, detail.text));
            toast("文稿已复制");
        });
        option(menu, "分享文稿", () -> delivery.share(detail));
        option(menu, "导出文稿 TXT", () -> export("txt"));
        if (detail.parts.stream().anyMatch(p -> p.speech && p.end > p.start && !p.text.trim().isEmpty())) {
            option(menu, "导出字幕 SRT", () -> export("srt"));
        }
        if (!local && item.audio > 0 && !item.unfinished) option(menu, "导出原录音 WAV", () -> {
            String amount = android.text.format.Formatter.formatFileSize(this, item.audio * 2 + 44);
            confirm("导出原录音？", "将从电脑下载约 " + amount + " 的录音，请保持页面打开。", "导出", () -> export("wav"));
        });
        if (cached) {
            option(menu, "移除本机文稿", () -> confirm("移除本机文稿？", "电脑上的录音和文稿将保留。", "移除",
                    () -> run(true, () -> { archive.remove(item.id); return true; }, ignored -> {
                        cached = false;
                        if (local) library();
                        else toast("已移除本机文稿");
                    }, this::report)));
        } else if (!item.unfinished && !item.trashed) {
            Detail current = detail;
            option(menu, "保存本机文稿", () -> run(true, () -> { archive.save(current); return true; },
                    ignored -> { cached = true; toast("已保存，可在本机文稿中离线阅读"); }, this::report));
        }
        if (!local && item.organize) {
            if (item.trashed) option(menu, "恢复会话", () -> change("trashed", false));
            else option(menu, "移到回收站", () -> confirm("移到回收站？",
                    "电脑上的文稿和录音可以恢复，手机上的本机副本将移除。", "移到回收站", () -> change("trashed", true)));
        }
        menu.show();
    }

    private void change(String key, boolean value) {
        Item item = detail.item;
        player.pause();
        mutate(() -> client.update(item, new JSONObject().put(key, value)), result -> {
            if ("trashed".equals(key)) library();
            else apply(result, true);
        }, this::report);
    }

    private void mutate(Work<Detail> work, Consumer<Detail> ok, Consumer<Exception> failed) {
        run(true, () -> {
            Detail next = work.run();
            if (archive.has(next.item.id)) refreshArchive(next);
            return next;
        }, ok, failed);
    }

    private void editor(Part part) {
        if (writing || local) return;
        player.pause();
        Item item = detail.item;
        LinearLayout form = ui.line(false);
        ui.pad(form, 18, 10);
        EditText name = ui.input("课程名称", item.title, false);
        if (part == null) {
            form.addView(ui.label("课程标题 · 最多 80 字", 13, MUTED, false));
            form.addView(name);
            form.addView(ui.label("课堂备注 · 最多 4000 字", 13, MUTED, false));
        } else {
            form.addView(ui.label(clock(part.start) + " – " + clock(part.end) + "  ·  保留录音和原始核对提示",
                    13, MUTED, false));
        }
        EditText content = ui.input(part == null ? "添加备注" : "按原声校订", part == null ? detail.note : part.text, true);
        content.setMinLines(5);
        content.setMaxLines(10);
        form.addView(content);
        TextView error = ui.label("", 14, RED, false);
        form.addView(error);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(form);
        AlertDialog dialog = new AlertDialog.Builder(this).setTitle(part == null ? "标题和备注" : "校订文稿")
                .setView(scroll).setPositiveButton("保存", null).setNegativeButton("取消", null)
                .setNeutralButton("复制修改", null).create();
        dialog.setCanceledOnTouchOutside(false);
        dialog.show();
        Button save = dialog.getButton(AlertDialog.BUTTON_POSITIVE);
        Button cancel = dialog.getButton(AlertDialog.BUTTON_NEGATIVE);
        Runnable discard = () -> {
            if ((part != null && content.getText().toString().equals(part.text))
                    || (part == null && name.getText().toString().equals(item.title)
                    && content.getText().toString().equals(detail.note))) dialog.dismiss();
            else confirm("放弃修改？", "这次修改还没有保存到电脑。", "放弃修改", dialog::dismiss);
        };
        cancel.setOnClickListener(v -> discard.run());
        dialog.setOnKeyListener((window, key, event) -> {
            if (key != android.view.KeyEvent.KEYCODE_BACK) return false;
            if (!writing && event.getAction() == android.view.KeyEvent.ACTION_UP) discard.run();
            return true;
        });
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(v -> {
            String copy = (part == null ? name.getText().toString() + "\n" : "") + content.getText();
            getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("课堂修改", copy));
            toast("已复制修改");
        });
        save.setOnClickListener(v -> {
            String title = name.getText().toString().trim(), text = content.getText().toString();
            if (part == null && (title.isEmpty() || title.codePointCount(0, title.length()) > 80)) {
                name.setError("请输入 1 至 80 字标题"); return;
            }
            if (text.codePointCount(0, text.length()) > (part == null ? 4000 : 16000)) {
                content.setError("文字超过长度限制，请缩短"); return;
            }
            save.setEnabled(false);
            cancel.setEnabled(false);
            content.setEnabled(false);
            name.setEnabled(false);
            error.setText("");
            save.setText("保存中");
            mutate(() -> part == null ? client.update(item, new JSONObject().put("title", title).put("note", text))
                    : client.edit(item, part.id, text), next -> {
                dialog.dismiss();
                apply(next, true);
                toast("已保存到电脑");
            }, e -> {
                save.setEnabled(true);
                cancel.setEnabled(true);
                name.setEnabled(true);
                content.setEnabled(true);
                save.setText("保存");
                error.setText(getString(R.string.history_keep_changes, HistoryClient.message(e)));
            });
        });
    }

    private void option(PopupMenu menu, String text, Runnable action) {
        menu.getMenu().add(text).setOnMenuItemClickListener(item -> { action.run(); return true; });
    }

    private void confirm(String title, String message, String yes, Runnable action) {
        new AlertDialog.Builder(this).setTitle(title).setMessage(message).setNegativeButton("取消", null)
                .setPositiveButton(yes, (d, which) -> action.run()).show();
    }

    private void export(String format) {
        player.pause();
        delivery.choose(detail, format);
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        delivery.onResult(code, result, data);
    }

    private void report(Exception problem) { toast(HistoryClient.message(problem)); }

    private void toast(String message) {
        if (!isFinishing() && !isDestroyed()) Toast.makeText(this, message, Toast.LENGTH_LONG).show();
    }
}
