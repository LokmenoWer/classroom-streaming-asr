package moe.pigqwq.classroomasr;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.text.Editable;
import android.text.InputType;
import android.text.SpannableString;
import android.text.Spanned;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.text.style.BackgroundColorSpan;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.TextView;

import java.util.List;
import java.util.function.Consumer;

import static android.view.ViewGroup.LayoutParams.MATCH_PARENT;
import static android.view.ViewGroup.LayoutParams.WRAP_CONTENT;

/** Native, reusable components for both the catalog and a long transcript. */
final class HistoryViews {
    static final int PAPER = Color.WHITE;
    static final int SURFACE = 0xfff3f6fb;
    static final int INK = 0xff14233c;
    static final int MUTED = 0xff54657b;
    static final int BLUE = 0xff1d4ed8;
    static final int TINT = 0xffe5efff;
    static final int GOLD = 0xff995012;
    static final int RED = 0xffb42318;
    final Activity host;

    HistoryViews(Activity host) { this.host = host; }

    int dp(int n) { return Math.round(n * host.getResources().getDisplayMetrics().density); }

    GradientDrawable background(int color, int radius) {
        GradientDrawable shape = new GradientDrawable();
        shape.setCornerRadius(dp(radius));
        shape.setColor(color);
        return shape;
    }

    void pad(View view, int x, int y) { view.setPadding(dp(x), dp(y), dp(x), dp(y)); }

    LinearLayout line(boolean horizontal) {
        LinearLayout view = new LinearLayout(host);
        view.setOrientation(horizontal ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        if (horizontal) view.setGravity(Gravity.CENTER_VERTICAL);
        return view;
    }

    LinearLayout.LayoutParams fill() { return new LinearLayout.LayoutParams(0, WRAP_CONTENT, 1); }
    LinearLayout.LayoutParams rest() { return new LinearLayout.LayoutParams(MATCH_PARENT, 0, 1); }

    TextView label(String value, int size, int color, boolean bold) {
        TextView title = new TextView(host);
        title.setTextSize(size);
        title.setTextColor(color);
        title.setText(value);
        title.setLineSpacing(dp(3), 1);
        if (bold) title.setTypeface(Typeface.DEFAULT_BOLD);
        return title;
    }

    Button action(String name, Runnable listener) {
        Button button = new Button(host, null, android.R.attr.borderlessButtonStyle);
        button.setText(name);
        button.setAllCaps(false);
        button.setTextSize(15);
        button.setTextColor(BLUE);
        button.setMinWidth(dp(44));
        button.setMinimumWidth(dp(44));
        button.setMinHeight(dp(46));
        pad(button, 10, 4);
        button.setOnClickListener(v -> listener.run());
        return button;
    }

    EditText input(String hint, String value, boolean multiline) {
        EditText field = new EditText(host);
        field.setHint(hint);
        field.setTextColor(INK);
        field.setTextSize(16);
        field.setHintTextColor(MUTED);
        field.setSingleLine(!multiline);
        field.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                | (multiline ? InputType.TYPE_TEXT_FLAG_MULTI_LINE : 0));
        field.setGravity(multiline ? Gravity.TOP | Gravity.START : Gravity.CENTER_VERTICAL | Gravity.START);
        field.setText(value);
        field.setSelection(value.length());
        field.setBackground(background(PAPER, 13));
        pad(field, 14, 11);
        field.setMinHeight(dp(48));
        return field;
    }

    EditText search(String hint, String value, Consumer<String> change) {
        EditText input = input(hint, value, false);
        input.setImeOptions(android.view.inputmethod.EditorInfo.IME_ACTION_SEARCH);
        input.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
            @Override public void afterTextChanged(Editable s) { change.accept(s.toString()); }
        });
        return input;
    }

    ListView list() {
        ListView view = new ListView(host);
        view.setDivider(null);
        view.setDividerHeight(dp(10));
        view.setClipToPadding(false);
        view.setPadding(0, dp(8), 0, dp(16));
        view.setVerticalScrollBarEnabled(false);
        return view;
    }

    <T> BaseAdapter adapter(List<T> rows, Binder<T> binder) {
        return new BaseAdapter() {
            @Override public int getCount() { return rows.size(); }
            @Override public T getItem(int index) { return rows.get(index); }
            @Override public long getItemId(int index) { return index; }
            @Override public View getView(int index, View recycled, ViewGroup parent) {
                Cell cell = recycled == null ? new Cell() : (Cell) recycled.getTag();
                binder.bind(cell, rows.get(index));
                return cell.box;
            }
        };
    }

    interface Binder<T> { void bind(Cell cell, T row); }

    final class Cell {
        final LinearLayout box = line(false);
        final LinearLayout bar = line(true);
        final TextView title = label("", 17, INK, true);
        final TextView preview = label("", 15, MUTED, false);
        final TextView footer = label("", 13, MUTED, false);
        final Button listen = action("", () -> {});
        final Button revise = action("校订", () -> {});

        Cell() {
            box.setTag(this);
            box.setBackground(background(PAPER, 16));
            pad(box, 16, 13);
            bar.addView(listen);
            bar.addView(title, fill());
            bar.addView(revise);
            box.addView(bar);
            pad(preview, 0, 6);
            box.addView(preview);
            box.addView(footer);
        }

        void catalog(HistoryData.Item item, Runnable select) {
            listen.setVisibility(View.GONE);
            revise.setVisibility(View.GONE);
            title.setText(item.starred ? host.getString(R.string.history_starred_title, item.title) : item.title);
            title.setMaxLines(2);
            title.setEllipsize(TextUtils.TruncateAt.END);
            preview.setText(item.preview.isEmpty() ? "暂无文稿" : item.preview);
            preview.setMaxLines(2);
            preview.setEllipsize(TextUtils.TruncateAt.END);
            footer.setText(item.info());
            footer.setTextColor(item.incomplete ? GOLD : MUTED);
            box.setOnClickListener(v -> select.run());
        }

        void speech(HistoryData.Part part, String search, boolean active, Runnable play, Runnable edit) {
            box.setBackground(background(active ? TINT : PAPER, 16));
            pad(box, 12, 6);
            String time = HistoryData.clock(part.start);
            listen.setText(play == null ? time
                    : host.getString(active ? R.string.history_pause_at : R.string.history_play_at, time));
            listen.setContentDescription((play == null ? "时间 " : active ? "暂停 " : "回听 ") + time);
            listen.setEnabled(play != null);
            listen.setTextColor(play == null ? MUTED : BLUE);
            listen.setOnClickListener(play == null ? null : v -> play.run());
            title.setTextSize(13);
            title.setTextColor(part.failed ? GOLD : MUTED);
            if (part.failed) title.setText(part.edited ? R.string.history_flag_edited_review : R.string.history_flag_review);
            else title.setText(part.edited ? host.getString(R.string.history_flag_edited) : "");
            revise.setVisibility(edit == null ? View.GONE : View.VISIBLE);
            revise.setContentDescription("校订 " + time);
            revise.setOnClickListener(edit == null ? null : v -> edit.run());
            preview.setTextSize(17);
            preview.setLineSpacing(dp(6), 1);
            preview.setTextColor(part.text.isEmpty() ? MUTED : INK);
            preview.setText(part.text.isEmpty() ? (part.failed ? "未能听清，请回听原声。" : "这段文字已清空。")
                    : highlighted(part.text, search));
            preview.setTextIsSelectable(true);
            footer.setVisibility(View.GONE);
        }
    }

    static CharSequence highlighted(String original, String query) {
        if (query.isEmpty()) return original;
        SpannableString value = new SpannableString(original);
        int count = 0;
        for (int pos = 0; pos + query.length() <= original.length() && count < 200; ) {
            if (original.regionMatches(true, pos, query, 0, query.length())) {
                value.setSpan(new BackgroundColorSpan(0xffffe7a8), pos, pos + query.length(),
                        Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                count++;
                pos += query.length();
            } else pos++;
        }
        return value;
    }
}
