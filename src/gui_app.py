import argparse
import logging
import os
import sys
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from datetime import datetime
import json
from typing import Any, Dict, Optional

from pipeline import PipelineConfig, PipelineError, VideoPipeline


class _TextWidgetHandler(logging.Handler):
    def __init__(self, callback):
        super().__init__()
        self._callback = callback

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - UI glue
        try:
            message = self.format(record)
        except Exception:  # pragma: no cover
            message = record.getMessage()
        self._callback(message)


class PipelineGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AI 视频流水线 - 提示词控制台")
        self.root.geometry("720x640")

        self.title_var = tk.StringVar()
        self.user_var = tk.StringVar()
        self.music_var = tk.StringVar()
        self.api_key_var = tk.StringVar(value=os.getenv("DIFY_API_KEY", ""))
        self.workflow_var = tk.StringVar(value=os.getenv("DIFY_WORKFLOW_ID", ""))
        self.input_field_var = tk.StringVar(value=os.getenv("DIFY_INPUT_FIELD", "prompt"))
        self.use_regression_var = tk.BooleanVar(value=False)
        self.use_whisper_var = tk.BooleanVar(value=False)

        self._build_form()
        self._install_logging_bridge()

    def _build_form(self) -> None:
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main, text="标题：").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(main, textvariable=self.title_var).grid(row=0, column=1, columnspan=3, sticky=tk.EW, pady=4)

        ttk.Label(main, text="内容提示词：").grid(row=1, column=0, sticky=tk.NW)
        self.content_text = tk.Text(main, height=8, wrap=tk.WORD)
        self.content_text.grid(row=1, column=1, columnspan=3, sticky=tk.EW, pady=4)

        ttk.Label(main, text="旁白/全文：").grid(row=2, column=0, sticky=tk.NW)
        self.narration_text = tk.Text(main, height=6, wrap=tk.WORD)
        self.narration_text.grid(row=2, column=1, columnspan=3, sticky=tk.EW, pady=4)

        ttk.Label(main, text="自定义用户ID：").grid(row=3, column=0, sticky=tk.W)
        ttk.Entry(main, textvariable=self.user_var).grid(row=3, column=1, sticky=tk.EW, pady=4)

        ttk.Label(main, text="背景音乐文件(可选)：").grid(row=4, column=0, sticky=tk.W)
        music_frame = ttk.Frame(main)
        music_frame.grid(row=4, column=1, columnspan=3, sticky=tk.EW, pady=4)
        ttk.Entry(music_frame, textvariable=self.music_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(music_frame, text="浏览", command=self._select_music).pack(side=tk.LEFT, padx=6)

        ttk.Label(main, text="Dify API Key：").grid(row=5, column=0, sticky=tk.W)
        ttk.Entry(main, textvariable=self.api_key_var, show="*").grid(row=5, column=1, columnspan=3, sticky=tk.EW, pady=4)

        ttk.Label(main, text="Workflow ID：").grid(row=6, column=0, sticky=tk.W)
        ttk.Entry(main, textvariable=self.workflow_var).grid(row=6, column=1, columnspan=3, sticky=tk.EW, pady=4)

        ttk.Label(main, text="Input 字段名：").grid(row=7, column=0, sticky=tk.W)
        ttk.Entry(main, textvariable=self.input_field_var).grid(row=7, column=1, columnspan=3, sticky=tk.EW, pady=4)

        ttk.Checkbutton(main, text="启用线性回归优化", variable=self.use_regression_var).grid(
            row=8, column=0, columnspan=2, sticky=tk.W, pady=(4, 0)
        )
        ttk.Checkbutton(main, text="启用 Whisper 字幕识别（慢但更准）", variable=self.use_whisper_var).grid(
            row=8, column=2, columnspan=2, sticky=tk.W, pady=(4, 0)
        )

        buttons = ttk.Frame(main)
        buttons.grid(row=9, column=0, columnspan=4, sticky=tk.EW, pady=12)
        self.run_button = ttk.Button(buttons, text="运行流水线", command=self._start_pipeline)
        self.run_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.clean_button = ttk.Button(buttons, text="清理缓存", command=self._start_cleanup)
        self.clean_button.pack(side=tk.LEFT, padx=8)
        self.view_samples_button = ttk.Button(buttons, text="查看特征日志", command=self._show_regression_samples)
        self.view_samples_button.pack(side=tk.LEFT)

        ttk.Label(main, text="日志输出：").grid(row=10, column=0, sticky=tk.W)
        self.log_text = tk.Text(main, height=12, state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.grid(row=11, column=0, columnspan=4, sticky=tk.NSEW)

        scrollbar = ttk.Scrollbar(main, command=self.log_text.yview)
        scrollbar.grid(row=11, column=4, sticky=tk.NS)
        self.log_text.configure(yscrollcommand=scrollbar.set)

        for col in range(4):
            main.columnconfigure(col, weight=1)
        main.rowconfigure(11, weight=1)

    def _select_music(self) -> None:
        path = filedialog.askopenfilename(title="选择音乐文件", filetypes=(("音频文件", "*.mp3 *.wav"), ("所有文件", "*.*")))
        if path:
            self.music_var.set(path)

    def _start_pipeline(self) -> None:
        payload = self._collect_data()
        if not payload:
            return
        self.run_button.config(state=tk.DISABLED)
        self._append_log("开始运行流水线...")
        thread = threading.Thread(target=self._run_pipeline, args=(payload,), daemon=True)
        thread.start()

    def _collect_data(self) -> Optional[Dict[str, Any]]:
        title = self.title_var.get().strip()
        content = self.content_text.get("1.0", tk.END).strip()
        narration = self.narration_text.get("1.0", tk.END).strip()
        user_id = self.user_var.get().strip()

        if not any([title, content, narration]):
            messagebox.showwarning("缺少内容", "请至少填写标题、内容或旁白中的一项。")
            return None
        if not narration and content:
            narration = content

        payload: Dict[str, Any] = {}
        if title:
            payload["title"] = title
        if content:
            payload["content"] = content
        if narration:
            payload["narration"] = narration
        if user_id:
            payload["user_id"] = user_id
        return payload

    def _run_pipeline(self, payload: Dict[str, Any]) -> None:
        music = self.music_var.get().strip() or None
        args = argparse.Namespace(data=None, music=music)
        try:
            config = PipelineConfig.from_env(args)
            api_key = self.api_key_var.get().strip()
            workflow_id = self.workflow_var.get().strip()
            input_field = self.input_field_var.get().strip()
            if api_key:
                config.dify_api_key = api_key
            if workflow_id:
                config.dify_workflow_id = workflow_id
            if input_field:
                config.dify_input_field = input_field
            config.use_whisper = self.use_whisper_var.get()
            if not config.dify_api_key or not config.dify_workflow_id:
                raise PipelineError("缺少 Dify API Key 或 Workflow ID，无法调用工作流。")
            pipeline = VideoPipeline(config)
            if self.use_regression_var.get():
                self._append_log("线性回归优化：已启用。")
            else:
                self._append_log("线性回归优化：未启用。")
            self._append_log(f"字幕模式：{'Whisper 语音识别' if self.use_whisper_var.get() else '文字直接生成（快）'}。")
            result = pipeline.run(data_override=payload, use_regression=self.use_regression_var.get())
            self._append_log(f"完成：{result}")
            self._show_message("info", "成功", f"视频已生成：\n{result}")
        except PipelineError as err:
            self._append_log(f"流水线失败：{err}")
            self._show_message("error", "流水线失败", str(err))
        except Exception as err:  # pragma: no cover - GUI safety net
            self._append_log(f"意外错误：{err}")
            self._show_message("error", "意外错误", str(err))
        finally:
            self.root.after(0, lambda: self.run_button.config(state=tk.NORMAL))

    def _start_cleanup(self) -> None:
        self.clean_button.config(state=tk.DISABLED)
        self._append_log("开始清理缓存目录...")
        thread = threading.Thread(target=self._cleanup_task, daemon=True)
        thread.start()

    def _cleanup_task(self) -> None:
        args = argparse.Namespace(data=None, music=None)
        removed: list[str] = []
        errors: list[str] = []
        try:
            config = PipelineConfig.from_env(args)
            targets = [
                config.workspace / "artifacts",
                config.workspace / "media" / "videos",
                config.workspace / "media" / "images",
            ]
            for target in targets:
                if target.exists():
                    try:
                        shutil.rmtree(target)
                        removed.append(str(target))
                        self._append_log(f"已清理：{target}")
                    except Exception as err:  # pragma: no cover - filesystem variability
                        errors.append(f"{target}: {err}")
                        self._append_log(f"清理失败：{target} -> {err}")
                else:
                    self._append_log(f"目录不存在，无需清理：{target}")
            if not removed and not errors:
                self._append_log("缓存目录本已为空。")
            summary = f"清理完成。删除 {len(removed)} 个目录。" if removed else "清理完成。"
            level = "warning" if errors else "info"
            message = summary if not errors else summary + "\n存在未清理成功的目录，请查看日志。"
            self._show_message(level, "清理结果", message)
        except Exception as err:  # pragma: no cover - defensive
            self._append_log(f"清理过程中出现错误：{err}")
            self._show_message("error", "清理失败", str(err))
        finally:
            self.root.after(0, lambda: self.clean_button.config(state=tk.NORMAL))

    def _append_log(self, message: str) -> None:
        def _write() -> None:
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, message + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)

        self.root.after(0, _write)

    def _install_logging_bridge(self) -> None:
        handler = _TextWidgetHandler(self._append_log)
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        self._log_handler = handler

    def _show_message(self, level: str, title: str, text: str) -> None:
        def _call() -> None:
            if level == "info":
                messagebox.showinfo(title, text)
            elif level == "warning":
                messagebox.showwarning(title, text)
            else:
                messagebox.showerror(title, text)

        self.root.after(0, _call)

    def _show_regression_samples(self) -> None:
        try:
            path = Path(__file__).resolve().parents[1] / "data" / "regression_samples.json"
            if not path.exists():
                messagebox.showinfo("特征日志", "暂无样本数据。")
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list) or not payload:
                messagebox.showinfo("特征日志", "暂无样本数据。")
                return
            win = tk.Toplevel(self.root)
            win.title("特征日志查看")
            win.geometry("760x420")
            container = ttk.Frame(win, padding=8)
            container.pack(fill=tk.BOTH, expand=True)

            summary = ttk.Label(container, text=f"总样本数：{len(payload)}（显示最近最多50条）")
            summary.pack(anchor=tk.W, pady=(0, 8))

            columns = ("时间", "场景数", "平均文本长", "函数比例", "旁白字数", "耗时(分钟)")
            tree = ttk.Treeview(container, columns=columns, show="headings", height=15)
            for col in columns:
                tree.heading(col, text=col)
            tree.column("时间", width=160, anchor=tk.CENTER)
            tree.column("场景数", width=80, anchor=tk.CENTER)
            tree.column("平均文本长", width=100, anchor=tk.CENTER)
            tree.column("函数比例", width=90, anchor=tk.CENTER)
            tree.column("旁白字数", width=90, anchor=tk.CENTER)
            tree.column("耗时(分钟)", width=100, anchor=tk.CENTER)

            vs = ttk.Scrollbar(container, orient=tk.VERTICAL, command=tree.yview)
            tree.configure(yscrollcommand=vs.set)
            tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            vs.pack(side=tk.RIGHT, fill=tk.Y)

            recent = payload[-50:]
            for item in recent:
                ts = item.get("timestamp")
                dt = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if isinstance(ts, (int, float)) else "" 
                feats = item.get("features") or {}
                row = (
                    dt,
                    f"{feats.get('scene_count', 0):.0f}",
                    f"{feats.get('avg_text_len', 0):.2f}",
                    f"{feats.get('function_ratio', 0):.3f}",
                    f"{feats.get('narration_chars', 0):.0f}",
                    f"{float(item.get('minutes', 0)):.2f}",
                )
                tree.insert("", tk.END, values=row)
        except Exception as err:
            messagebox.showerror("特征日志", f"读取失败：{err}")


def main() -> None:
    root = tk.Tk()
    PipelineGUI(root)
    root.mainloop()


if __name__ == "__main__":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
