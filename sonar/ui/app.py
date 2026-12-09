# -*- coding: utf-8 -*-
"""
控制台 —— 拖文件夹进来，看进度，点结果看图，出 Excel 输出报告。

线程模型
    计算在后台线程，通过 queue 把事件送回主线程刷新界面；
    tkinter 控件只在主线程碰，避免随机卡死。
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .. import data as data_mod
from ..batch import Batch
from ..config import PRESETS, Params, preset_params
from .theme import (ACCENT, ACCENT_HI, AMBER, BG, CARD, FONT, FONT_B, FONT_S,
                    FONT_T, GREEN, INK, LINE, MUTED, RED)

# 拖拽需要 TkinterDnD.Tk 作基类；没有这个库就退回普通 Tk（功能仍在，只是不能拖）
try:
    from tkinterdnd2 import TkinterDnD
    _Base, _HAS_DND = TkinterDnD.Tk, True
except Exception:
    _Base, _HAS_DND = tk.Tk, False


class App(_Base):
    def __init__(self, initial: list[str] | None = None):
        super().__init__()
        self.title("声呐弱目标轨迹提取 · 批处理控制台")
        # 高度给到 880：模型训练页有四步 + 日志 + 进度，800 会把底部进度条挤出可视区
        self.geometry("1240x880")
        self.minsize(1060, 740)
        self.configure(bg=BG)

        self.inputs: list[str] = []
        self.datasets: list[data_mod.Dataset] = []
        self.labels: dict[int, str] = {}
        self.results = []
        self.batch: Batch | None = None
        self.thread: threading.Thread | None = None
        self.q: queue.Queue = queue.Queue()
        self.params = Params()
        self.out_root: Path | None = None

        self._img = None
        self._photo = None
        self._zoom = 1.0
        self._cur_ds = -1

        self._style()
        self._build()
        self._bind_dnd()
        self.after(120, self._poll)
        # 从 bat 拖进来的路径：控件建好后再塞，避免日志控件还没创建
        if initial:
            self.after(220, lambda: self.add_inputs(list(initial)))

    # ------------------------------------------------------------ 外观
    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", font=FONT, background=BG, foreground=INK)
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=CARD, relief="flat")
        s.configure("TLabel", background=BG, foreground=INK, font=FONT)
        s.configure("Muted.TLabel", background=BG, foreground=MUTED, font=FONT_S)
        s.configure("Title.TLabel", background=BG, foreground=ACCENT, font=FONT_T)
        s.configure("TButton", font=FONT, padding=(10, 5))
        s.configure("Accent.TButton", font=FONT_B, padding=(14, 6),
                    background=ACCENT, foreground="white", borderwidth=0)
        s.map("Accent.TButton", background=[("active", ACCENT_HI), ("disabled", "#9FB3C8")])
        s.configure("Ghost.TButton", background=CARD, foreground=INK, borderwidth=1)
        s.configure("Treeview", font=FONT, rowheight=26, background=CARD,
                    fieldbackground=CARD, borderwidth=0)
        s.configure("Treeview.Heading", font=FONT_B, background="#EDF0F3",
                    foreground=INK, relief="flat", padding=(6, 6))
        s.map("Treeview", background=[("selected", "#DCE9F5")],
              foreground=[("selected", INK)])
        s.configure("TProgressbar", background=ACCENT, troughcolor="#E3E7EC",
                    borderwidth=0, thickness=8)
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", font=FONT, padding=(14, 6))
        s.configure("TCombobox", padding=4)

    def _build(self):
        # ---------- 顶部 ----------
        head = ttk.Frame(self, padding=(16, 12, 16, 8))
        head.pack(fill="x")
        ttk.Label(head, text="声呐弱目标轨迹提取", style="Title.TLabel").pack(side="left")
        ttk.Label(head, text="批处理 · 伪迹自动剔除 · Excel 输出报告",
                  style="Muted.TLabel").pack(side="left", padx=(10, 0), pady=(4, 0))

        # ---------- 工具栏 ----------
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=16, pady=(0, 8))
        self.btn_dir = ttk.Button(bar, text="添加文件夹", style="Ghost.TButton",
                                  command=self.ask_folder)
        self.btn_dir.pack(side="left")
        self.btn_file = ttk.Button(bar, text="添加文件", style="Ghost.TButton",
                                   command=self.ask_files)
        self.btn_file.pack(side="left", padx=(8, 0))

        tk.Label(bar, text="预设", bg=BG, fg=MUTED, font=FONT_S).pack(side="left", padx=(18, 4))
        self.preset_var = tk.StringVar(value="标准（默认）")
        cb = ttk.Combobox(bar, textvariable=self.preset_var, values=list(PRESETS),
                          width=18, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self._apply_preset())

        ttk.Button(bar, text="参数…", style="Ghost.TButton",
                   command=self.open_params).pack(side="left", padx=(8, 0))

        # 报告图（给人看）和训练数据包（给 U-Net）同一次计算里一起出，
        # 勾上只是多写几个 npz，不额外跑一遍。
        self.export_var = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="同时导出训练数据", variable=self.export_var,
                       bg=BG, fg=MUTED, activebackground=BG, activeforeground=INK,
                       selectcolor=CARD, font=FONT_S, bd=0, highlightthickness=0
                       ).pack(side="left", padx=(14, 0))
        # 勾选只对"下一次开始处理"生效；跑完再勾不会补出数据，说清楚免得白等
        try:
            self.export_var.trace_add("write", self._on_export_toggle)
        except Exception:
            pass

        # U-Net 判据：模型补漏检 + 压多报。要权重文件，没有就勾不上。
        self.unet_var = tk.BooleanVar(value=False)
        self.unet_chk = tk.Checkbutton(
            bar, text="U-Net 判据", variable=self.unet_var,
            bg=BG, fg=MUTED, activebackground=BG, activeforeground=INK,
            selectcolor=CARD, font=FONT_S, bd=0, highlightthickness=0,
            command=self._on_unet_toggle)
        self.unet_chk.pack(side="left", padx=(12, 0))
        self._sync_unet_state()

        self.btn_start = ttk.Button(bar, text="开始处理", style="Accent.TButton",
                                    command=self.start)
        self.btn_start.pack(side="right")
        self.btn_stop = ttk.Button(bar, text="停止", style="Ghost.TButton",
                                   command=self.stop, state="disabled")
        self.btn_stop.pack(side="right", padx=(0, 8))
        self.btn_open = ttk.Button(bar, text="打开输出目录", style="Ghost.TButton",
                                   command=self.open_out, state="disabled")
        self.btn_open.pack(side="right", padx=(0, 8))

        # ---------- 主体 ----------
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        # 左：任务列表
        left = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 12))
        lh = tk.Frame(left, bg=CARD)
        lh.pack(fill="x", padx=12, pady=(10, 6))
        tk.Label(lh, text="任务列表", bg=CARD, fg=INK, font=FONT_B).pack(side="left")
        self.count_lbl = tk.Label(lh, text="0 组", bg=CARD, fg=MUTED, font=FONT_S)
        self.count_lbl.pack(side="right")

        cols = ("name", "kind", "status")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=18,
                                 selectmode="browse")
        self.tree.heading("name", text="数据组")
        self.tree.heading("kind", text="内容")
        self.tree.heading("status", text="状态")
        self.tree.column("name", width=138, anchor="w")
        self.tree.column("kind", width=94, anchor="w")
        self.tree.column("status", width=70, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.tag_configure("ok", foreground=INK)
        self.tree.tag_configure("run", foreground=ACCENT)
        self.tree.tag_configure("bad", foreground=RED)

        tip = tk.Label(left, text="把文件夹或 npz / png 拖进窗口\n或点上方按钮添加",
                       bg=CARD, fg=MUTED, font=FONT_S, justify="left")
        tip.pack(anchor="w", padx=12, pady=(0, 10))

        bottom_left = tk.Frame(left, bg=CARD)
        bottom_left.pack(fill="x", padx=8, pady=(0, 10))
        ttk.Button(bottom_left, text="移除选中", style="Ghost.TButton",
                   command=self.remove_selected).pack(side="left")
        ttk.Button(bottom_left, text="清空", style="Ghost.TButton",
                   command=self.clear_all).pack(side="left", padx=(6, 0))

        # 右：预览 + 日志
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)

        # --- 预览页 ---
        pv = tk.Frame(self.nb, bg=CARD)
        self.nb.add(pv, text="  结果预览  ")

        pvbar = tk.Frame(pv, bg=CARD)
        pvbar.pack(fill="x", padx=10, pady=(8, 2))
        # 按钮必须比文字先 pack：pack 按顺序切分横向空间，最后放置的会被长文字挤没
        ttk.Button(pvbar, text="原图", style="Ghost.TButton",
                   command=lambda: self._zoom_to(1.0)).pack(side="right")
        ttk.Button(pvbar, text="适合窗口", style="Ghost.TButton",
                   command=self._fit).pack(side="right", padx=(6, 0))
        self.btn_review = ttk.Button(pvbar, text="人工复核", style="Accent.TButton",
                                     command=self.review_current, state="disabled")
        self.btn_review.pack(side="right", padx=(0, 8))
        self.case_var = tk.StringVar(value="—")
        self.case_cb = ttk.Combobox(pvbar, textvariable=self.case_var, values=[],
                                    width=16, state="readonly")
        self.case_cb.pack(side="left")
        self.case_cb.bind("<<ComboboxSelected>>", lambda e: self._load_current())

        # 核对信息单独占一行，不与按钮争同一行的宽度
        self.pv_info = tk.Label(pv, text="处理完成后在这里看三栏图", bg=CARD,
                                fg=MUTED, font=FONT_S, anchor="w")
        self.pv_info.pack(fill="x", padx=12, pady=(0, 2))

        self.canvas = tk.Canvas(pv, bg="#101418", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # --- 日志页 ---
        lg = tk.Frame(self.nb, bg=CARD)
        self.nb.add(lg, text="  运行日志  ")
        self.log = tk.Text(lg, bg="#101418", fg="#D6DEE8", insertbackground="white",
                           font=("Consolas", 9), relief="flat", padx=12, pady=10,
                           wrap="word", state="disabled")
        sb = ttk.Scrollbar(lg, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("ok", foreground="#7EE787")
        self.log.tag_configure("warn", foreground="#E3B341")
        self.log.tag_configure("err", foreground="#FF7B72")
        self.log.tag_configure("dim", foreground="#8B949E")

        # --- 模型训练页 ---
        # 原来训练和出图是两个独立批处理窗口，
        # 并进这里：导出、训练、出图、打包都在同一页点，不用换程序。
        from .unet_panel import UnetPanel
        self.unet = UnetPanel(self.nb, self)
        self.nb.add(self.unet, text="  模型训练  ")

        # ---------- 进度 ----------
        pf = tk.Frame(self, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        pf.pack(fill="x", padx=16, pady=(0, 8))
        self.pf = pf
        inner = tk.Frame(pf, bg=CARD)
        inner.pack(fill="x", padx=12, pady=9)
        self.pb = ttk.Progressbar(inner, mode="determinate", maximum=100)
        self.pb.pack(fill="x")
        row = tk.Frame(inner, bg=CARD)
        row.pack(fill="x", pady=(6, 0))
        self.status = tk.Label(row, text="就绪", bg=CARD, fg=MUTED, font=FONT_S, anchor="w")
        self.status.pack(side="left")
        self.pct = tk.Label(row, text="", bg=CARD, fg=ACCENT, font=FONT_B)
        self.pct.pack(side="right")

        # 切到「模型训练」页时收起这条处理进度：那一页有自己的进度条，
        # 两条叠在底部会让人分不清现在在跑哪件事。
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab)

    def _on_tab(self, _evt=None):
        try:
            on_unet = self.nb.index(self.nb.select()) == 2
        except Exception:
            return
        # 从「模型训练」页回来时权重可能刚训好，顺手刷新开关可用状态
        if not on_unet:
            self._sync_unet_state()
        if on_unet:
            self.pf.pack_forget()
        elif not self.pf.winfo_ismapped():
            self.pf.pack(fill="x", padx=16, pady=(0, 8))

    # ------------------------------------------------------------ 拖拽
    def _bind_dnd(self):
        try:
            self.drop_target_register("DND_Files")
            self.dnd_bind("<<Drop>>", self._on_drop)
            self._dnd = True
        except Exception:
            self._dnd = False
            self._log("当前环境不支持拖拽，请用「添加文件夹」按钮", "warn")

    def _on_drop(self, event):
        try:
            paths = list(self.tk.splitlist(event.data))
        except Exception:
            paths = [event.data]
        self.add_inputs(paths)

    # ------------------------------------------------------------ 输入
    def ask_folder(self):
        d = filedialog.askdirectory(title="选择包含 npz 的文件夹")
        if d:
            self.add_inputs([d])

    def ask_files(self):
        fs = filedialog.askopenfilenames(
            title="选择数据文件",
            filetypes=[("数据文件", "*.npz *.png *.jpg"), ("全部", "*.*")])
        if fs:
            self.add_inputs(list(fs))

    def add_inputs(self, paths):
        added = 0
        for p in paths:
            p = os.path.abspath(p)
            if os.path.exists(p) and p not in self.inputs:
                self.inputs.append(p)
                added += 1
        if not added:
            return
        self._rescan()
        self._log(f"添加 {added} 个路径，识别到 {len(self.datasets)} 组数据")
        if not self.datasets:
            self._log("没有识别到 spectrum_阵N 数据；确认 npz 里含该数组名", "warn")

    def _rescan(self):
        self.datasets, warns = data_mod.discover(self.inputs)
        self.tree.delete(*self.tree.get_children())
        # 一批里十几个包都叫 spectrum_terrain.npz 是常态，重名时显示所在文件夹
        cnt = {}
        for d in self.datasets:
            cnt[d.name] = cnt.get(d.name, 0) + 1
        self.labels = {}
        for i, d in enumerate(self.datasets):
            shown = d.root.name if cnt[d.name] > 1 else d.name
            self.labels[i] = shown
            self.tree.insert("", "end", iid=str(i),
                             values=(shown, d.describe(), "待处理"))
        self.count_lbl.config(text=f"{len(self.datasets)} 组")
        for w in warns:
            self._log(w, "warn")

    def remove_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        i = int(sel[0])
        if 0 <= i < len(self.datasets):
            root = str(self.datasets[i].root)
            self.inputs = [p for p in self.inputs if p != root]
            self._rescan()

    def clear_all(self):
        self.inputs.clear()
        self.datasets.clear()
        self.results = []
        self.tree.delete(*self.tree.get_children())
        self.count_lbl.config(text="0 组")
        self.case_cb.config(values=[])
        self.case_var.set("—")
        self._img = None
        self._placeholder()

    # ------------------------------------------------------------ 参数
    def _apply_preset(self):
        name = self.preset_var.get()
        self.params = preset_params(name)
        self._log(f"参数预设：{name}　（{self.params.label()}）")

    def open_params(self):
        w = tk.Toplevel(self)
        w.title("算法参数")
        w.configure(bg=CARD)
        w.resizable(False, False)
        w.transient(self)
        w.grab_set()

        tk.Label(w, text="一般不用改；改完只影响之后的任务", bg=CARD, fg=MUTED,
                 font=FONT_S).grid(row=0, column=0, columnspan=2, sticky="w",
                                   padx=16, pady=(14, 8))
        fields = [("检测阈值（σ）", "thr"), ("轨迹最短帧数", "min_len"),
                  ("宽度判据下限", "min_frac_wide"), ("背景窗（列）", "bg_w"),
                  ("时间积分帧数", "t_smooth"), ("允许断帧", "max_gap")]
        vars_ = {}
        for r, (lab, key) in enumerate(fields, start=1):
            tk.Label(w, text=lab, bg=CARD, fg=INK, font=FONT).grid(
                row=r, column=0, sticky="w", padx=(18, 10), pady=5)
            v = tk.StringVar(value=str(getattr(self.params, key)))
            vars_[key] = v
            ttk.Entry(w, textvariable=v, width=14).grid(
                row=r, column=1, sticky="e", padx=(0, 18), pady=5)
        tk.Label(w, text="宽度判据填 0 可关闭伪迹自动剔除", bg=CARD, fg=MUTED,
                 font=FONT_S).grid(row=len(fields) + 1, column=0, columnspan=2,
                                   sticky="w", padx=18, pady=(4, 10))

        def ok():
            d = {}
            for k, v in vars_.items():
                try:
                    d[k] = float(v.get()) if k in ("thr", "min_frac_wide") else int(float(v.get()))
                except ValueError:
                    messagebox.showerror("参数错误", f"{k} 需要填数字", parent=w)
                    return
            self.params = self.params.copy(**d)
            self.preset_var.set("自定义")
            self._log(f"参数已更新：{self.params.label()}")
            w.destroy()

        bf = tk.Frame(w, bg=CARD)
        bf.grid(row=len(fields) + 2, column=0, columnspan=2, pady=(0, 14))
        ttk.Button(bf, text="确定", style="Accent.TButton", command=ok).pack(side="left", padx=6)
        ttk.Button(bf, text="取消", style="Ghost.TButton", command=w.destroy).pack(side="left")

    # ------------------------------------------------------------ 运行
    def start(self):
        if self.thread and self.thread.is_alive():
            return
        if not self.datasets:
            messagebox.showinfo("没有数据", "先添加包含 npz 的文件夹。")
            return

        out = None
        if self.out_root is not None:
            out = self.out_root

        # U-Net 判据：勾上才把权重写进参数（参数指纹会变，缓存自动失效重算）
        if self.unet_var.get():
            ck = self._find_ckpt()
            if ck is None:
                messagebox.showwarning(
                    "没有权重",
                    "勾了「U-Net 判据」，但没找到 best_unet.pt。\n\n"
                    "先到「模型训练」页训练一次，或把权重放到 输出目录\\models\\ 下。")
                self.unet_var.set(False)
                self.params = self.params.copy(unet_ckpt="")
            else:
                self.params = self.params.copy(unet_ckpt=str(ck))
        else:
            self.params = self.params.copy(unet_ckpt="")

        self.batch = Batch(self.params, out, use_cache=True, do_render=True)
        self.batch.prepare(self.inputs)
        self.out_root = self.batch.out_root
        self._sync_unet_state()
        if self.export_var.get():
            # 放在输出目录下，和成图、输出报告一起拷走就行
            self.batch.export_dir = self.out_root / "训练数据"

        self.results = []
        self.btn_start.config(state="disabled")
        self.btn_dir.config(state="disabled")
        self.btn_file.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.btn_open.config(state="normal")
        self.pb["value"] = 0
        self.pct.config(text="")
        self.status.config(text=f"输出目录：{self.out_root}", fg=MUTED)
        self.nb.select(1)
        self._log("=" * 46)
        self._log(f"开始处理 {len(self.datasets)} 组数据")
        self._log(f"参数：{self.params.label()}", "dim")
        self._log(f"输出：{self.out_root}", "dim")
        if self.export_var.get():
            self._log(f"训练数据：{self.out_root / '训练数据'}（本次忽略缓存重算）", "dim")

        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        try:
            self.batch.run(on_event=lambda k, d: self.q.put((k, d)))
        except Exception as e:
            self.q.put(("fatal", {"msg": f"{type(e).__name__}: {e}"}))

    def stop(self):
        if self.batch:
            self.batch.cancel()
            self.btn_stop.config(state="disabled")
            self.status.config(text="正在停止（当前数据组跑完就停）…", fg=AMBER)

    def open_out(self):
        if self.out_root and Path(self.out_root).exists():
            os.startfile(str(self.out_root))

    # ------------------------------------------------------------ 事件
    def _poll(self):
        try:
            while True:
                kind, d = self.q.get_nowait()
                self._handle(kind, d)
        except queue.Empty:
            pass
        self.after(120, self._poll)

    def _handle(self, kind, d):
        if kind == "start":
            n = d.get("n_datasets", 0)
            self.pb["maximum"] = max(n, 1)
            self._log(f"共 {n} 组待处理")

        elif kind == "parallel":
            self._log(f"并行：{d['workers']} 个进程跑 {d['n_task']} 组"
                      f"（各组输出目录独立，结果与串行完全一致）", "dim")

        elif kind == "dataset_start":
            i = d["i"]
            if self.tree.exists(str(i)):
                self.tree.item(str(i), values=(self.tree.item(str(i))["values"][0],
                                               self.tree.item(str(i))["values"][1],
                                               "处理中"), tags=("run",))
                self.tree.see(str(i))
            self._log(f"[{i+1}/{d['total']}] {d['name']}")

        elif kind == "dataset_case":
            self.status.config(text=f"{d['name']} · {d['case']}", fg=ACCENT)

        elif kind == "dataset_done":
            i, r = d["i"], d["result"]
            self.results.append(r)
            if self.tree.exists(str(i)):
                if r.error:
                    st, tag = "失败", ("bad",)
                elif r.cached:
                    st, tag = "缓存", ("ok",)
                else:
                    st, tag = f"{r.n_tracks} 条", ("ok",)
                vals = list(self.tree.item(str(i))["values"])
                vals[2] = st
                self.tree.item(str(i), values=vals, tags=tag)
            # 并行时完成顺序是乱的，进度按"已完成组数"走，不能按 i+1
            k = d.get("n_done", i + 1)
            self.pb["value"] = k
            pct = k / max(d.get("total", len(self.datasets)), 1)
            self.pct.config(text=f"{pct:.0%}")
            if r.error:
                self._log(f"  [失败] {r.error}", "err")
            else:
                n_bad = sum(1 for a in r.anomalies() if a["level"] == "严重")
                vs = r.verify_summary()
                extra = ""
                if vs.get("has_ref"):
                    extra = (f"　数量一致 {vs['n_ok'] / max(vs['n_cases'], 1):.1%}"
                             f"（{vs['n_ok']}/{vs['n_cases']} 阵，"
                             f"潜艇跟住 {vs['hit_sub']}/{vs['ref_sub']}）")
                msg = (f"  {len(r.cases)} 阵 / {r.n_tracks} 条轨迹 / "
                       f"{r.elapsed:.1f}s" + extra
                       + (f"  严重异常 {n_bad}" if n_bad else ""))
                self._log(msg, "err" if n_bad else "ok")
                # 挂了模型就把模型的动效说清楚：补了几个峰、剔了几条线
                if self.params.unet_ckpt:
                    na = sum(getattr(c, "n_unet_add", 0) for c in r.cases)
                    nd = sum(getattr(c, "n_unet_drop", 0) for c in r.cases)
                    self._log(f"    U-Net：补峰 {na} · 判为假轨迹剔除 {nd}", "dim")

        elif kind == "review_msg":
            if "rc" in d:
                rc = d["rc"]
                if rc == 0:
                    self._log("复核进程已结束；保存过的改动回本界面点「开始处理」即可刷新", "dim")
                else:
                    self._log(f"复核进程异常退出（代码 {rc}），原因见上面几行日志", "err")
            else:
                self._log("  " + d["text"], "dim")

        elif kind == "done":
            self._on_done(d)

        elif kind == "fatal":
            self._log(f"[异常终止] {d.get('msg')}", "err")
            self._finish_ui()

    def _on_done(self, d):
        self._finish_ui()
        self.results = d.get("results", self.results)
        xlsx = d.get("xlsx")
        sec = d.get("elapsed", 0)
        n_trk = sum(r.n_tracks for r in self.results)
        n_bad = sum(sum(1 for a in r.anomalies() if a["level"] == "严重") for r in self.results)
        tot_cases = sum(s["n_cases"] for s in
                        (r.verify_summary() for r in self.results) if s.get("has_ref"))
        tot_ok = sum(s["n_ok"] for s in
                     (r.verify_summary() for r in self.results) if s.get("has_ref"))
        self.pb["value"] = self.pb["maximum"]
        self.pct.config(text="100%")
        vs_txt = (f" / 数量一致 {tot_ok / tot_cases:.1%}（{tot_ok}/{tot_cases} 阵）"
                  if tot_cases else "")
        self.status.config(
            text=f"完成：{len(self.results)} 组 / {n_trk} 条轨迹{vs_txt} / "
                 f"严重异常 {n_bad} / 耗时 {sec:.0f}s", fg=GREEN if not n_bad else AMBER)
        self._log("-" * 46, "dim")
        self._log(f"全部完成，耗时 {sec:.0f}s", "ok")
        if xlsx:
            self._log(f"输出报告：{xlsx}", "ok")
        if d.get("export"):
            self._log(d["export"], "ok")
        if d.get("cancelled"):
            self._log("已按停止请求提前结束", "warn")
        for r in self.results:
            for it in r.issues:
                if it["level"] == "error":
                    self._log(f"  {r.name}: {it['text']}", "err")

        # 自动选第一组有图的结果
        for i, r in enumerate(self.results):
            if r.cases and any(c.png for c in r.cases):
                self.tree.selection_set(str(i))
                self.tree.see(str(i))
                break
        self.nb.select(0)
        # 处理完把输出目录挂到「模型训练」页，那边不用再手选
        try:
            self.unet.on_batch_done()
        except Exception:
            pass

    def _finish_ui(self):
        self.btn_start.config(state="normal")
        self.btn_dir.config(state="normal")
        self.btn_file.config(state="normal")
        self.btn_stop.config(state="disabled")

    # ------------------------------------------------------------ 预览
    def _on_select(self, _evt=None):
        sel = self.tree.selection()
        if not sel:
            return
        i = int(sel[0])
        if i >= len(self.results):
            self.btn_review.config(state="disabled")
            return
        self._cur_ds = i
        r = self.results[i]
        cases = [c for c in r.cases if c.png]
        if not cases:
            self.btn_review.config(state="disabled")
            self.case_cb.config(values=[])
            self.case_var.set("—")
            self._img = None
            self._placeholder("这组没有成图" + (f"\n{r.error}" if r.error else ""))
            self.pv_info.config(text="无成图", fg=MUTED)
            return
        self.btn_review.config(state="normal")
        names = [f"{c.name} · {c.n_final} 条" for c in cases]
        self.case_cb.config(values=names)
        self.case_var.set(names[0])
        self._load_current()

    def _current_case(self):
        if self._cur_ds < 0 or self._cur_ds >= len(self.results):
            return None
        r = self.results[self._cur_ds]
        cases = [c for c in r.cases if c.png]
        if not cases:
            return None
        k = self.case_cb.current()
        return cases[k if 0 <= k < len(cases) else 0]

    def _load_current(self):
        c = self._current_case()
        if not c:
            return
        try:
            self._img = Image.open(c.png)
        except Exception as e:
            self.pv_info.config(text=f"图片打不开：{e}", fg=AMBER)
            return
        parts = [f"{c.n_t}×{c.n_ang}", f"{c.n_final} 条轨迹", f"画法 {c.mode}"]
        if c.n_auto:
            parts.append(f"自动剔 {c.n_auto}")
        if c.n_ghost:
            parts.append(f"伴生剔 {c.n_ghost}")
        if c.n_manual:
            parts.append(f"人工删 {c.n_manual}")
        v = c.verify
        fg = MUTED
        if v:
            comp = f"潜{v['ref_sub']} 渔{v.get('ref_fishing', 0)}"
            if v.get("ref_surface"):
                comp += f" 舰{v['ref_surface']}"
            if v.get("ref_other"):
                comp += f" 其他{v['ref_other']}"
            parts.append(f"参考 {v['ref_total']}（{comp}）→ 检出 {v['det_total']} 条"
                         f"·{v['verdict']}")
            fg = GREEN if v.get("count_ok") else AMBER
        self.pv_info.config(text=" · ".join(parts), fg=fg)
        self._fit()

    def _fit(self):
        if self._img is None:
            return
        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)
        self._zoom = min(cw / self._img.width, ch / self._img.height)
        self._redraw()

    def _zoom_to(self, z):
        self._zoom = z
        self._redraw()

    def _on_wheel(self, e):
        if self._img is None:
            return
        f = 1.12 if e.delta > 0 else 1 / 1.12
        self._zoom = max(0.1, min(6.0, self._zoom * f))
        self._redraw()

    def _on_canvas_resize(self, _e=None):
        if self._img is None:
            self._placeholder()
        else:
            self._redraw()

    def _placeholder(self, text=None):
        """空态：居中给一句人话，而不是留一大片黑。"""
        self.canvas.delete("hint")
        cw = self.canvas.winfo_width() or 600
        ch = self.canvas.winfo_height() or 400
        body = text or ("① 添加数据　→　② 开始处理　→　③ 点左侧结果查看\n\n"
                        "滚轮缩放　·　切下拉框换阵")
        self.canvas.create_text(cw // 2, ch // 2, text=body, fill="#6B7683",
                                font=("Microsoft YaHei UI", 10), justify="center",
                                tags="hint")

    def _redraw(self):
        if self._img is None:
            self._placeholder()
            return
        w = max(1, int(self._img.width * self._zoom))
        h = max(1, int(self._img.height * self._zoom))
        im = self._img.resize((w, h), Image.LANCZOS) if (w, h) != self._img.size else self._img
        self._photo = ImageTk.PhotoImage(im)
        self.canvas.delete("img")
        self.canvas.create_image(self.canvas.winfo_width() // 2,
                                 self.canvas.winfo_height() // 2,
                                 image=self._photo, tags="img")
        self.canvas.delete("hint")

    # ------------------------------------------------------------ 复核
    def review_current(self):
        c = self._current_case()
        if not c or self._cur_ds < 0:
            messagebox.showinfo("没有可复核的结果", "先跑完一组数据。")
            return
        r = self.results[self._cur_ds]
        ds = next((d for d in self.datasets if d.name == r.name), None)
        if ds is None or ds.spectrum is None:
            messagebox.showinfo("无法复核", "这一组是截图输入，没有原始 npz 可复核。")
            return
        if not messagebox.askokcancel(
                "人工复核",
                "将打开复核窗口（独立进程，不影响当前界面）。\n\n"
                "· 左键点线 = 删除，再点 = 恢复\n"
                "· s 保存并重出图，q 放弃\n\n"
                "继续？"):
            return
        root = Path(__file__).resolve().parents[2]     # 项目根：-m 必须在这里起
        cmd = [sys.executable, "-m", "sonar.app", str(ds.spectrum),
               "--review", "--out", r.out_dir]
        try:
            # 把子进程输出接回来：复核窗口弹不出来时，日志里要能看见原因，
            # 否则 pythonw 没有控制台，点了确定就像没反应。
            proc = subprocess.Popen(
                cmd, cwd=str(root),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            messagebox.showerror("启动失败", str(e))
            return
        self._log("已启动复核窗口（独立进程，日志见下方）", "warn")
        threading.Thread(target=self._watch_review, args=(proc,), daemon=True).start()

    def _watch_review(self, proc):
        """复核进程的输出来一行为一条日志，结束后记一行退出码。"""
        try:
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    self.q.put(("review_msg", {"text": line}))
        except Exception as e:
            self.q.put(("review_msg", {"text": f"读取复核进程输出失败：{e}"}))
        finally:
            try:
                self.q.put(("review_msg", {"rc": proc.wait()}))
            except Exception:
                pass

    # ------------------------------------------------------------ 日志
    def _log(self, text, tag=None):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag or ())
        self.log.see("end")
        self.log.configure(state="disabled")

    def _on_export_toggle(self, *_):
        """勾选/取消时提示一句：这个开关只对下一次开始处理生效。"""
        if self.export_var.get():
            self._log("已勾选「同时导出训练数据」：点『开始处理』后，"
                      "训练数据会写在 输出目录\\训练数据\\ 里", "dim")
        else:
            self._log("已取消导出训练数据", "dim")

    # ------------------------------------------------------------ U-Net 判据
    def _ckpt_candidates(self) -> list[Path]:
        """权重可能放的位置，按可信度排序。"""
        out = []
        if getattr(self, "unet_ckpt", None):
            out.append(Path(self.unet_ckpt))
        if self.out_root:
            out.append(Path(self.out_root) / "models" / "best_unet.pt")
        out.append(Path.cwd() / "models" / "best_unet.pt")
        out.append(Path.home() / "Desktop" / "UNet训练" / "models" / "best_unet.pt")
        return out

    def _find_ckpt(self) -> Path | None:
        for p in self._ckpt_candidates():
            try:
                if p.is_file():
                    return p
            except OSError:
                continue
        return None

    def _sync_unet_state(self):
        """没有权重就把开关置灰，避免勾了跑起来才发现没模型。"""
        ck = self._find_ckpt()
        if ck is None:
            self.unet_var.set(False)
            self.unet_chk.config(state="disabled", fg="#B0B6BE")
        else:
            self.unet_chk.config(state="normal", fg=MUTED)

    def _on_unet_toggle(self):
        ck = self._find_ckpt()
        if self.unet_var.get():
            if ck is None:
                self.unet_var.set(False)
                self._log("没找到权重 best_unet.pt：先到「模型训练」页训练，"
                          "或把权重放进 输出目录\\models\\", "warn")
                return
            self._log(f"已启用 U-Net 判据（补漏检 + 压多报）：{ck}", "dim")
            self._log("  每个阵多一次整图推理，耗时约 2~3 倍；"
                      "结果不受影响时可随时取消勾选", "dim")
        else:
            self._log("已关闭 U-Net 判据，回到纯规则", "dim")


def run(initial: list[str] | None = None):
    app = App(initial)
    app.mainloop()
