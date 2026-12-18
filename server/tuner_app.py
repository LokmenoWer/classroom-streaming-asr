"""Cross-platform local desktop interface. Inference runs in a disposable process."""
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import tuning
from tuning import asr

ROOT = asr.ROOT.parent
LABELS = {
    "draft_ms": ("草稿窗口", " ms"), "draft_threads": ("推理线程", ""),
    "min_segment_seconds": ("最短分段", " 秒"), "max_segment_seconds": ("最长分段", " 秒"),
    "silence_seconds": ("静音时长", " 秒"), "silence_threshold": ("静音阈值", ""),
}


def hardware():
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
        return f"macOS   /   {cpu}   /   {memory:.0f} GB"
    return f"{platform.system()} {platform.release()}   /   {platform.machine()}   /   {os.cpu_count()} 逻辑核心"


def latest():
    paths = [p for folder in ("recordings-local", "recordings")
             for p in (asr.ROOT / folder).glob("*.wav") if p.stat().st_size > 230400]
    return max(paths, key=lambda p: p.stat().st_mtime, default=None)


def measure(path, events):
    try:
        tuning.benchmark(path, lambda **fields: events.send(fields))
    except Exception as exc:
        events.send({"error": str(exc)[:300]})
    finally:
        events.close()


class Tuner:
    def __init__(self, root):
        self.root = root
        root.title("课堂转写 · 本机调优")
        root.minsize(800, 580)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.proc = self.result = None
        self.backend = ""
        self.path = latest()
        self.status = tk.StringVar(value="选择至少 7.2 秒的中文讲话录音，建议在没有转写任务时检测。")
        self.file = tk.StringVar(value=self.path.name if self.path else "尚未选择录音")
        self.detail = tk.StringVar(value="校正模型待检测")
        main = ttk.Frame(root, padding=20)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(4, weight=1)
        ttk.Label(main, text="本机性能调优", font=("TkDefaultFont", 20, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(main, text=hardware()).grid(row=0, column=1, sticky="e")
        ttk.Label(main, textvariable=self.file, width=44).grid(row=1, column=0, sticky="w", pady=12)
        self.select = ttk.Button(main, text="选择 WAV…", command=self.choose)
        self.select.grid(row=1, column=1, sticky="e")
        ttk.Label(main, textvariable=self.status, wraplength=440).grid(row=2, column=0, sticky="w")
        ttk.Label(main, textvariable=self.detail).grid(row=2, column=1, sticky="e")
        self.progress = ttk.Progressbar(main)
        self.progress.grid(row=3, column=0, columnspan=2, sticky="ew", pady=10)
        self.rows = self.table(main, 0, ["线程", "窗口", "首字估算", "推理 P95", "一致度"], [52, 72, 86, 86, 66])
        self.params = self.table(main, 1, ["参数", "当前", "推荐"], [84, 85, 85])
        self.rows.tag_configure("best", background="#c8f1e7", foreground="#114939")
        ttk.Label(main, text="P95 表示 95% 的草稿推理在该时间内完成。一致度只比较草稿与校正文字。"
                  "\n录音仅在本机处理，应用前会备份调优参数。").grid(row=5, column=0, columnspan=2, sticky="w", pady=12)
        footer = ttk.Frame(main)
        footer.grid(row=6, column=0, columnspan=2, sticky="ew")
        self.restore = ttk.Button(footer, text="恢复上次配置", command=self.undo)
        self.restore.pack(side="left")
        self.run = ttk.Button(footer, text="检测并应用", command=lambda: self.start(True))
        self.run.pack(side="right")
        self.preview = ttk.Button(footer, text="仅检测", command=lambda: self.start(False))
        self.preview.pack(side="right", padx=5)
        self.apply = ttk.Button(footer, text="应用推荐值", command=self.save)
        self.apply.pack(side="right")
        self.refresh()

    @staticmethod
    def table(parent, col, labels, widths):
        tree = ttk.Treeview(parent, columns=labels, height=10, show="headings", selectmode="none")
        tree.grid(row=4, column=col, sticky="nsew", padx=(10 if col else 0, 0))
        for label, width in zip(labels, widths):
            tree.heading(label, text=label)
            tree.column(label, width=width, anchor="center")
        return tree

    def refresh(self):
        current = tuning.settings(asr.load_config())
        self.params.delete(*self.params.get_children())
        for k, (label, unit) in LABELS.items():
            after = f"{self.result[k]}{unit}" if self.result else "—"
            self.params.insert("", "end", values=(label, f"{current[k]}{unit}", after))
        for button in (self.select, self.preview):
            button.configure(state="disabled" if self.proc else "normal")
        self.apply.configure(state="normal" if self.result and current != self.result and not self.proc else "disabled")
        self.restore.configure(state="normal" if tuning.BACKUP.exists() and not self.proc else "disabled")
        self.run.configure(text="取消检测" if self.proc else "检测并应用")

    def choose(self):
        name = filedialog.askopenfilename(filetypes=[("WAV 音频", "*.wav")])
        if name:
            self.path = Path(name)
            self.file.set(self.path.name)
            self.clear()
            self.status.set("已选择录音，准备检测。")

    def clear(self):
        self.result = None
        self.rows.delete(*self.rows.get_children())
        self.progress["value"] = 0
        self.detail.set("校正模型待检测")
        self.refresh()

    def start(self, auto):
        if self.proc:
            self.cancelled = True
            self.proc.terminate()
            return
        if not self.path:
            self.choose()
            if not self.path:
                return
        self.clear()
        self.auto, self.cancelled = auto, False
        self.before = asr.load_config()
        self.status.set("正在读取本地录音…")
        self.events, sender = mp.Pipe(duplex=False)
        self.proc = mp.Process(target=measure, args=(self.path, sender))
        self.proc.start()
        sender.close()
        self.refresh()
        self.root.after(100, self.poll)

    def poll(self):
        while self.events.poll():
            try:
                msg = self.events.recv()
            except (EOFError, OSError):
                self.events.close()
                self.proc.join()
                failed = self.proc.exitcode != 0
                self.proc = None
                if self.cancelled:
                    self.clear()
                    self.status.set("已取消，配置未修改。")
                elif failed or not self.result:
                    self.result = None
                    if not self.status.get().startswith("检测失败"):
                        self.status.set("检测失败，请检查模型、依赖和可用内存。")
                elif self.auto:
                    self.save()
                self.refresh()
                return
            if "error" in msg:
                self.status.set("检测失败 · " + msg["error"])
            if "progress" in msg:
                self.progress["value"] = msg["progress"]
                self.status.set(msg["status"])
            if "backend" in msg:
                self.backend = msg["backend"]
                self.detail.set(self.backend)
            if "correction" in msg:
                self.detail.set(f"{self.backend}   /   校正 7.2 秒语音耗时 {msg['correction']} 秒")
            if "row" in msg:
                r = msg["row"]
                self.rows.insert("", "end", iid=f"{r['threads']}-{r['ms']}",
                                 values=(r["threads"], f"{r['ms']} ms", f"{r['first']} ms",
                                         f"{r['p95']} ms", f"{r['match']:.0%}"))
            if "result" in msg:
                self.result = msg["result"]
                key = f"{self.result['draft_threads']}-{self.result['draft_ms']}"
                self.rows.item(key, tags=("best",))
                self.rows.see(key)
                self.status.set("已标出推荐组合，尚未修改配置。")
        self.root.after(100, self.poll)

    def save(self):
        try:
            tuning.update(self.result, self.before)
            self.status.set("推荐值已写入。全部客户端断开后，下次连接生效。")
            self.refresh()
        except (OSError, ValueError) as exc:
            messagebox.showerror("未能应用", str(exc))

    def undo(self):
        if not messagebox.askyesno("恢复调优参数", "恢复上次调优前的六项参数？其他配置保持不变。"):
            return
        try:
            tuning.update()
            tuning.BACKUP.unlink(missing_ok=True)
            self.clear()
            self.status.set("已恢复上次配置。全部客户端断开后，下次连接生效。")
        except (OSError, ValueError) as exc:
            messagebox.showerror("未能恢复", str(exc))

    def close(self):
        if self.proc:
            self.proc.terminate()
        self.root.destroy()


if __name__ == "__main__":
    os.chdir(ROOT)
    root = tk.Tk()
    try:
        if not asr.CONFIG_PATH.is_file():
            raise ValueError("未找到 config.json，请先按 README 配置转写服务。")
        Tuner(root)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("无法启动调优工具", str(exc))
        raise
