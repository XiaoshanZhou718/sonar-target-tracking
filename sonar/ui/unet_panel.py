# -*- coding: utf-8 -*-
"""
模型训练页 —— 导出训练数据、训练、出图、打包，四步都在主界面这一页。

一页四件事
    ① 导出训练数据   跑 sonar.cli --export-train（已有就跳过）
    ② 训练           跑 train_unet.py，按轮数出进度
    ③ 生成预测图     跑 train_unet.py --predict，改阈值不用重训
    ④ 打包           训练数据 + 权重 + 预测图 + 检测图 + 输出报告 → 一个 zip（存到桌面）

线程模型与主窗口一致：子进程在后台线程读输出，行文本经 queue 回主线程写日志，
tkinter 控件只在主线程碰。
"""
from __future__ import annotations

import csv
import json
import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .theme import (ACCENT, AMBER, BG, CARD, FONT, FONT_B, FONT_MONO, FONT_S,
                    GREEN, INK, LINE, MUTED, RED)
from ..bundle import bundle, desktop_dir, scan

ROOT = Path(__file__).resolve().parents[2]


def _py_exe() -> str:
    """界面可能用 pythonw 启动，子进程要 python.exe 才有正常的 stdio。"""
    exe = Path(sys.executable)
    if exe.name.lower().startswith("pythonw"):
        cand = exe.with_name("python.exe")
        if cand.exists():
            return str(cand)
    return str(exe)


def _mb(n: float) -> str:
    return f"{n:.1f} MB" if n < 1024 else f"{n / 1024:.2f} GB"


class UnetPanel(tk.Frame):
    def __init__(self, master, app):
        super().__init__(master, bg=BG)
        self.app = app
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        self.data_dir: Path | None = None
        self.models_dir: Path | None = None
        self._chain: list[str] = []
        self._btns: list[ttk.Button] = []
        self._build()
        self.after(120, self._poll)

    # ---------------------------------------------------------------- 外观
    def _card(self, title: str, sub: str = "") -> tk.Frame:
        box = tk.Frame(self, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        box.pack(fill="x", padx=14, pady=(8, 0))
        head = tk.Frame(box, bg=CARD)
        head.pack(fill="x", padx=14, pady=(9, 0))
        tk.Label(head, text=title, bg=CARD, fg=INK, font=FONT_B).pack(side="left")
        if sub:
            tk.Label(head, text=sub, bg=CARD, fg=MUTED, font=FONT_S).pack(
                side="left", padx=(8, 0), pady=(1, 0))
        return box

    def _path_row(self, box: tk.Frame, label: str, var: tk.StringVar,
                  buttons: list[tuple[str, object, int]]) -> None:
        """一行「标签 + 只读路径 + 右侧按钮」。按钮先 pack，长路径才挤不掉它们。"""
        row = tk.Frame(box, bg=CARD)
        row.pack(fill="x", padx=14, pady=(6, 0))
        tk.Label(row, text=label, bg=CARD, fg=MUTED, font=FONT_S,
                 width=7, anchor="w").pack(side="left")
        for text, cmd, width in reversed(buttons):
            b = ttk.Button(row, text=text, style="Ghost.TButton", width=width, command=cmd)
            b.pack(side="right", padx=(6, 0))
            self._btns.append(b)
        e = ttk.Entry(row, textvariable=var, state="readonly")
        e.pack(side="left", fill="x", expand=True)

    def _step(self, box: tk.Frame, no: int, title: str, desc: str,
              ctrl_spec, btn_text: str, cmd) -> tk.Label:
        """一行步骤。ctrl_spec = (标签, StringVar, 宽度) 或 None。

        控件必须建在 top 里再 pack —— 跨父容器 pack 会直接抛 TclError。
        """
        wrap = tk.Frame(box, bg=CARD)
        wrap.pack(fill="x", padx=14, pady=(4, 4))

        top = tk.Frame(wrap, bg=CARD)
        top.pack(fill="x")

        badge = tk.Label(top, text=str(no), bg=ACCENT, fg="white", font=FONT_B,
                         width=2, padx=2, pady=1)
        badge.pack(side="left", padx=(0, 10))

        b = ttk.Button(top, text=btn_text, style="Accent.TButton", width=13, command=cmd)
        b.pack(side="right")
        self._btns.append(b)
        if ctrl_spec:
            label, var, width = ctrl_spec
            holder = tk.Frame(top, bg=CARD)
            holder.pack(side="right", padx=(0, 8))
            e = ttk.Entry(holder, textvariable=var, width=width, justify="center")
            e.pack(side="right")
            tk.Label(holder, text=label, bg=CARD, fg=MUTED, font=FONT_S).pack(
                side="right", padx=(0, 4))

        txt = tk.Frame(top, bg=CARD)
        txt.pack(side="left", fill="x", expand=True)
        tk.Label(txt, text=title, bg=CARD, fg=INK, font=FONT_B, anchor="w").pack(fill="x")
        tk.Label(txt, text=desc, bg=CARD, fg=MUTED, font=FONT_S,
                 anchor="w", justify="left").pack(fill="x")

        st = tk.Label(wrap, text="—", bg=CARD, fg=MUTED, font=FONT_S, anchor="w")
        st.pack(fill="x", padx=(32, 0), pady=(1, 0))
        return st

    def _build(self):
        # ---------- 数据与模型 ----------
        top = self._card("训练数据与模型", "训练数据 = 处理时勾选导出，或点这里补导")
        self.data_var = tk.StringVar(value="（未选择：先跑一次处理，再点「用本次输出」）")
        self._path_row(top, "训练数据", self.data_var,
                       [("选择…", self.pick_data, 8), ("用本次输出", self.use_current, 11)])

        self.model_var = tk.StringVar(value="（随训练数据自动定位：上一级的 models）")
        self._path_row(top, "模型目录", self.model_var,
                       [("打开", self.open_models, 6)])
        tk.Frame(top, bg=CARD, height=8).pack()

        # ---------- 四步 ----------
        flow = self._card("训练流程", "① 导出 → ② 训练 → ③ 出图 → ④ 打包")
        # 挂在卡片标题行右侧（head 是 _card 的第一个子控件）：
        # 用 place 绝对定位在字体/缩放变化时会歪，pack 靠右永远贴边。
        head = flow.winfo_children()[0]
        self.btn_all = ttk.Button(head, text="一键跑完", style="Accent.TButton",
                                  width=11, command=self.run_all)
        self.btn_all.pack(side="right", padx=(0, 2))
        self._btns.append(self.btn_all)

        self.epochs_var = tk.StringVar(value="30")
        self.thr_var = tk.StringVar(value="0.8")

        self.st_export = self._step(
            flow, 1, "导出训练数据",
            "每阵一个 npz（X/S/mask/轨迹）+ 索引清单；已有可跳过",
            None, "导出", self.do_export)
        self._divider(flow)
        self.st_train = self._step(
            flow, 2, "训练模型",
            "按「阵」留验证集，连续 10 轮不涨自动早停；CPU 约 3 分钟/轮（44 阵）",
            ("轮数", self.epochs_var, 5), "开始训练", self.do_train)
        self._divider(flow)
        self.st_pred = self._step(
            flow, 3, "生成预测图",
            "每个阵一张四联图：输入 / 真值 / 概率 / 对错；改阈值不用重训",
            ("阈值", self.thr_var, 5), "出图", self.do_predict)
        self._divider(flow)
        self.st_pack = self._step(
            flow, 4, "打包产物",
            "训练数据 + 权重 + 预测图 + 检测图 + 输出报告 → 一个 zip，存到桌面",
            None, "打包", self.do_bundle)
        tk.Frame(flow, bg=CARD, height=8).pack()

        # ---------- 进度 ----------
        # 必须先于日志区 pack，且用 side="bottom" 贴底：
        # pack 按调用顺序分配空间，若最后才放它，前面撑满后它会被挤出可视区。
        pf = tk.Frame(self, bg=BG)
        pf.pack(side="bottom", fill="x", padx=14, pady=(8, 10))
        self.pb = ttk.Progressbar(pf, mode="determinate", maximum=100)
        self.pb.pack(fill="x")
        row = tk.Frame(pf, bg=BG)
        row.pack(fill="x", pady=(6, 0))
        self.status = tk.Label(row, text="就绪", bg=BG, fg=MUTED, font=FONT_S, anchor="w")
        self.status.pack(side="left")
        self.pct = tk.Label(row, text="", bg=BG, fg=ACCENT, font=FONT_B)
        self.pct.pack(side="right")

        # ---------- 日志 ----------
        lg = tk.Frame(self, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        lg.pack(fill="both", expand=True, padx=14, pady=(8, 0))
        lh = tk.Frame(lg, bg=CARD)
        lh.pack(fill="x", padx=14, pady=(8, 2))
        tk.Label(lh, text="运行输出", bg=CARD, fg=INK, font=FONT_B).pack(side="left")
        ttk.Button(lh, text="清空", style="Ghost.TButton", width=6,
                   command=self.clear_log).pack(side="right")
        ttk.Button(lh, text="打开输出目录", style="Ghost.TButton", width=13,
                   command=self.open_out).pack(side="right", padx=(0, 6))

        self.log = tk.Text(lg, bg="#101418", fg="#D6DEE8", insertbackground="white",
                           font=FONT_MONO, relief="flat", padx=12, pady=8,
                           wrap="word", state="disabled", height=5)
        sb = ttk.Scrollbar(lg, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True, padx=(10, 0), pady=(0, 10))
        self.log.tag_configure("ok", foreground="#7EE787")
        self.log.tag_configure("warn", foreground="#E3B341")
        self.log.tag_configure("err", foreground="#FF7B72")
        self.log.tag_configure("dim", foreground="#8B949E")

        self._refresh()

    def _divider(self, parent):
        tk.Frame(parent, bg=LINE, height=1).pack(fill="x", padx=14)

    # ---------------------------------------------------------------- 路径
    @property
    def out_root(self) -> Path | None:
        return Path(self.app.out_root) if self.app.out_root else None

    def pick_data(self):
        d = filedialog.askdirectory(title="选择「训练数据」文件夹（里面有 manifest.json）")
        if not d:
            return
        p = Path(d)
        if not (p / "manifest.json").exists():
            # 拖进来的常是上一层（分析输出_xxx），往下找一层
            cands = [c for c in p.iterdir() if c.is_dir() and (c / "manifest.json").exists()]
            pref = [c for c in cands if c.name == "训练数据"]
            if pref:
                p = pref[0]
            elif len(cands) == 1:
                p = cands[0]
            elif cands:
                names = "、".join(c.name for c in cands[:6])
                messagebox.showinfo("选哪个", f"这个目录下面有好几份训练数据：\n{names}\n\n请直接选其中一个。")
                return
            else:
                messagebox.showwarning("不是训练数据",
                                       "这个目录里没有 manifest.json，也不是它的上一层。\n"
                                       "训练数据由第 1 步「导出」生成。")
                return
        self.set_data(p)

    def use_current(self):
        if not self.out_root:
            messagebox.showinfo("还没有输出", "先在上面点「开始处理」，跑完再用本次输出。")
            return
        self.set_data(self.out_root / "训练数据")

    def set_data(self, p: Path):
        self.data_dir = Path(p)
        self.models_dir = self.data_dir.parent / "models"
        self.data_var.set(str(self.data_dir))
        self.model_var.set(str(self.models_dir))
        self._refresh()
        self._log(f"训练数据：{self.data_dir}", "dim")

    def open_models(self):
        if self.models_dir and self.models_dir.exists():
            os.startfile(str(self.models_dir))
        else:
            messagebox.showinfo("还没有模型目录", "训练一次之后才会出现。")

    def open_out(self):
        p = self.out_root
        if p and p.exists():
            os.startfile(str(p))
        else:
            messagebox.showinfo("还没有输出", "先跑一次处理。")

    def on_batch_done(self):
        """主界面处理完成时回调：没手选过就自动挂上本次输出。"""
        if not self.out_root:
            return
        if self.data_dir is None:
            self.set_data(self.out_root / "训练数据")
        else:
            self._refresh()

    # ---------------------------------------------------------------- 状态
    def _refresh(self):
        """按磁盘现状刷新四步的状态文字与按钮可用性。"""
        d = self.data_dir
        has_data = bool(d and (d / "manifest.json").exists())
        has_ckpt = bool(self.models_dir and (self.models_dir / "best_unet.pt").exists())

        if has_data:
            try:
                m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                src = "/".join(sorted({str(i.get("mask_source")) for i in m.get("items", [])})) or "?"
                mb = m.get("total_bytes", 0) / 2 ** 20
                txt = f"已就绪：{m.get('n_items', 0)} 阵 / {_mb(mb)} / 标签 {src}"
                if m.get("n_failed"):
                    txt += f" / 失败 {m['n_failed']}"
                self.st_export.config(text=txt, fg=GREEN if not m.get("n_failed") else AMBER)
            except Exception as e:
                self.st_export.config(text=f"索引读不了：{e}", fg=RED)
        elif d:
            self.st_export.config(text="还没有导出：点右侧「导出」", fg=AMBER)
        else:
            self.st_export.config(text="先选训练数据目录", fg=MUTED)

        if has_ckpt:
            self.st_train.config(text=self._train_summary(), fg=GREEN)
            n = len(list((self.models_dir / "预测图").rglob("*.png"))) if \
                (self.models_dir / "预测图").exists() else 0
            # 状态行只有一行宽度，完整路径会顶出卡片；路径在上面的「模型目录」已给
            self.st_pred.config(
                text=(f"已有 {n} 张预测图（在 模型目录\\预测图）" if n
                      else "还没出图：点右侧「出图」"), fg=GREEN if n else AMBER)
        else:
            self.st_train.config(text="还没有权重：训练一次", fg=MUTED)
            self.st_pred.config(text="需要先训练出权重", fg=MUTED)

        info = scan(self.out_root) if self.out_root else {"exists": False}
        if info.get("exists"):
            parts = [f"{info['npz']} npz", f"{info['models'] and '权重' or '无权重'}",
                     f"{info['pred']} 预测图", f"{info['figs']} 检测图"]
            self.st_pack.config(text="可打包：" + " / ".join(p for p in parts if p),
                                fg=GREEN)
        else:
            self.st_pack.config(text="还没有输出目录", fg=MUTED)

        state = "disabled" if self.busy else "normal"
        for b in self._btns:
            b.config(state=state)

    def _train_summary(self) -> str:
        log = self.models_dir / "train_log.csv"
        if not log.exists():
            return "有权重，但没有训练日志"
        try:
            rows = list(csv.DictReader(open(log, encoding="utf-8-sig")))
            if not rows:
                return "训练日志是空的"
            best = max(rows, key=lambda r: float(r.get("iou") or 0))
            return (f"最优 IoU {float(best['iou']):.3f}（第 {best['epoch']} 轮）"
                    f" · P {float(best['precision']):.3f} · R {float(best['recall']):.3f}")
        except Exception:
            return "训练日志读不了"

    # ---------------------------------------------------------------- 任务
    def _need_data(self) -> bool:
        if not self.data_dir:
            messagebox.showinfo("没有训练数据", "先选训练数据目录，或在第 1 步导出。")
            return False
        return True

    def do_export(self):
        self._launch("export")

    def do_train(self):
        self._launch("train")

    def do_predict(self):
        self._launch("predict")

    def do_bundle(self):
        self._launch("bundle")

    def run_all(self):
        """一键：没训练数据就先导，然后训练 → 出图 → 打包。"""
        chain = ["train", "predict", "bundle"]
        if not (self.data_dir and (self.data_dir / "manifest.json").exists()):
            chain.insert(0, "export")
        self._launch(chain[0], chain=chain[1:])

    def _launch(self, name: str, chain: list[str] | None = None):
        if self.busy:
            return
        self._chain = list(chain or [])
        try:
            self._start(name)
        except Exception as e:
            self._log(f"[无法开始] {e}", "err")
            self._chain = []

    def _start(self, name: str):
        if name in ("export", "train", "predict") and not self._need_data():
            raise RuntimeError("没有训练数据")
        if name == "export":
            if not self.out_root:
                raise RuntimeError("还没有输出目录，先点「开始处理」")
            if not getattr(self.app, "inputs", None):
                raise RuntimeError("导出要先有原始数据：左上角「添加文件夹」选一批数据再处理一次")
        if name == "bundle" and not self.out_root:
            raise RuntimeError("还没有输出目录，先点「开始处理」")

        self._busy_on(name)
        if name == "bundle":
            threading.Thread(target=self._worker_bundle, daemon=True).start()
            return

        cmd = self._cmd(name)
        self._log("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), "dim")
        threading.Thread(target=self._worker, args=(name, cmd), daemon=True).start()

    def _cmd(self, name: str) -> list[str]:
        py = _py_exe()
        if name == "export":
            inputs = [str(p) for p in getattr(self.app, "inputs", [])]
            return [py, "-u", "-m", "sonar.cli", *inputs,
                    "--out", str(self.out_root), "--export-train", "auto",
                    "--mask-source", "truth", "--no-render"]
        if name == "train":
            return [py, "-u", "train_unet.py", str(self.data_dir),
                    "--out", str(self.models_dir), "--epochs", self._int(self.epochs_var, 30),
                    "--patience", "10"]
        if name == "predict":
            thr = self._float(self.thr_var, 0.8)
            return [py, "-u", "train_unet.py", str(self.data_dir),
                    "--out", str(self.models_dir), "--predict", "auto",
                    "--thr", thr, "--predict-out", str(self.models_dir / "预测图")]
        raise RuntimeError(f"未知任务 {name}")

    @staticmethod
    def _int(var: tk.StringVar, default: int) -> str:
        try:
            v = int(float(var.get()))
            return str(max(1, v))
        except Exception:
            var.set(str(default))
            return str(default)

    @staticmethod
    def _float(var: tk.StringVar, default: float) -> str:
        try:
            v = float(var.get())
            if not 0.0 < v < 1.0:
                raise ValueError
            return f"{v:g}"
        except Exception:
            var.set(f"{default:g}")
            return f"{default:g}"

    # ---------------------------------------------------------------- 线程
    def _worker(self, name: str, cmd: list[str]):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            self.q.put(("line", name, f"[启动失败] {e}"))
            self.q.put(("end", name, 1))
            return
        try:
            for line in proc.stdout:
                self.q.put(("line", name, line.rstrip()))
        except Exception as e:
            self.q.put(("line", name, f"[读取输出失败] {e}"))
        finally:
            try:
                self.q.put(("end", name, proc.wait()))
            except Exception:
                self.q.put(("end", name, 1))

    def _worker_bundle(self):
        try:
            # 训练数据/模型可能不在输出目录里（手选过桌面上的旧目录），补进去
            inc = []
            if self.data_dir:
                inc.append((self.data_dir, "训练数据"))
            if self.models_dir:
                inc.append((self.models_dir, "models"))
            p = bundle(self.out_root, include=inc)
            # 说清落在哪：默认是桌面，桌面不可用时才退回输出目录旁边
            desk = desktop_dir()
            where = "桌面" if desk and p.parent == desk else str(p.parent)
            self.q.put(("line", "bundle", f"打包完成，已存到{where}："))
            self.q.put(("line", "bundle", f"  {p}"))
            self.q.put(("line", "bundle", f"体积 {_mb(p.stat().st_size / 2 ** 20)}"))
            self.q.put(("end", "bundle", 0))
        except Exception as e:
            self.q.put(("line", "bundle", f"[打包失败] {e}"))
            self.q.put(("end", "bundle", 1))

    # ---------------------------------------------------------------- 事件
    def _busy_on(self, name: str):
        self.busy = True
        self._refresh()
        for b in self._btns:
            b.config(state="disabled")
        label = {"export": "导出训练数据", "train": "训练中",
                 "predict": "生成预测图", "bundle": "打包中"}[name]
        self.status.config(text=f"{label} …", fg=ACCENT)
        self.pct.config(text="")
        if name == "train":
            self.pb.config(mode="determinate", maximum=int(self.epochs_var.get() or 30), value=0)
        else:
            self.pb.config(mode="indeterminate")
            self.pb.start(12)

    def _busy_off(self):
        self.busy = False
        try:
            self.pb.stop()
        except Exception:
            pass
        self.pb.config(mode="determinate", value=100)
        self._refresh()

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                self._handle(*item)
        except queue.Empty:
            pass
        self.after(120, self._poll)

    def _handle(self, kind: str, name: str, payload):
        if kind == "line":
            self._log(payload, self._tag_of(payload))
            self._progress(name, payload)
            return

        # end
        rc = int(payload)
        self._busy_off()
        label = {"export": "导出", "train": "训练", "predict": "出图",
                 "bundle": "打包"}.get(name, name)
        if rc == 0:
            self._log(f"[{name}] 完成", "ok")
            self.pct.config(text="100%")
            self.status.config(text=f"{label}完成", fg=GREEN)
            # 刚导出完就把这份数据挂上，省得用户再去点「用本次输出」
            if name == "export" and self.out_root:
                d = self.out_root / "训练数据"
                if (d / "manifest.json").exists() and self.data_dir != d:
                    self.set_data(d)
        else:
            self._log(f"[{name}] 退出码 {rc}，看上面几行报错", "err")
            self._chain = []
            self.status.config(text=f"{label}失败（退出码 {rc}）", fg=RED)
            return

        if self._chain:
            nxt = self._chain.pop(0)
            self.after(250, lambda: self._launch(nxt, chain=self._chain))

    def _progress(self, name: str, line: str):
        if name == "train":
            # 管道里 tqdm 自动静默，只有每轮那行 "epoch  15　loss …"，
            # 所以总数取界面上的轮数，不依赖行内是否带 "/30"。
            m = re.search(r"epoch\s+(\d+)", line)
            if m:
                ep = int(m.group(1))
                tot = max(int(self.epochs_var.get() or 30), ep)
                self.pb.config(maximum=tot, value=ep)
                self.pct.config(text=f"{ep}/{tot}")
                self.status.config(text=f"训练第 {ep}/{tot} 轮", fg=ACCENT)
                return
            m = re.search(r"最优 IoU ([\d.]+)（第 (\d+) 轮）", line)
            if m:
                self.status.config(text=f"最优 IoU {m.group(1)}（第 {m.group(2)} 轮）", fg=GREEN)
        elif name == "predict":
            if "IoU" in line and "→" in line:
                self.status.config(text=line.strip()[:70], fg=ACCENT)
        elif name == "export":
            if "训练数据：" in line:
                self.status.config(text=line.strip(), fg=ACCENT)

    @staticmethod
    def _tag_of(line: str) -> str:
        low = line.lower()
        if any(k in line for k in ("失败", "[错误]", "error", "Traceback", "退出码")):
            return "err"
        if any(k in low for k in ("warn", "注意", "提前停")) or "!" in line[:3]:
            return "warn"
        if any(k in line for k in ("完成", "最优", "已存")):
            return "ok"
        if line.startswith("$") or line.startswith("  "):
            return "dim"
        return ""

    # ---------------------------------------------------------------- 日志
    def _log(self, text: str, tag: str = ""):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag or ())
        self.log.see("end")
        self.log.configure(state="disabled")

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
