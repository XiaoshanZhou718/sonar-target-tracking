# -*- coding: utf-8 -*-
"""
review —— 人工复核：鼠标点一下就能删掉误识别的轨迹（也能点回来）

设计要点
    1. 只做"删/恢复"，不让人画线 —— 保证图上每条线都来自算法，人是做减法而不是做加法。
    2. 结果存成 JSON（和 npz 同目录、同名前缀），下次跑同一份数据会自动套用，
       不用每次重做。
    3. 匹配用"帧数 + 方位中位数"做签名，不依赖列表顺序，
       改了阈值重跑、轨迹顺序变了也能对上。

用法
    from sonar.review import TrackReviewer, load_corrections, save_corrections, apply_corrections
    rv = TrackReviewer("阵3", X, S, tracks, labels, corr_path=..., case_key="阵3")
    deleted = rv.show()      # 返回被删掉的轨迹序号集合
"""
from __future__ import annotations

import json
import os

import numpy as np

# ---------------------------------------------------------------- 校正文件读写

def load_corrections(path):
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (ValueError, OSError):
            return {}
    return {}


def save_corrections(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def track_sig(tr, n_ang=720):
    """轨迹签名：帧数 + 起止时间 + 方位中位数（环形）"""
    c = np.asarray(tr["c"], float)
    # 取环形均值，避免跨 0/720 时中位数失真
    ang = c / n_ang * 2 * np.pi
    mu = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)
    cm = mu / (2 * np.pi) * n_ang
    return dict(n=int(len(c)), t0=int(tr["t"][0]), t1=int(tr["t"][-1]), cm=round(float(cm), 1))


def _circ(a, b, n_ang):
    d = abs((a - b) % n_ang)
    return min(d, n_ang - d)


def match_sig(sig, ref, n_ang=720, tol_c=8.0, tol_n=3):
    return abs(sig["n"] - ref["n"]) <= tol_n and _circ(sig["cm"], ref["cm"], n_ang) <= tol_c


def apply_corrections(tracks, drop_sigs, n_ang=720):
    """把人工标记为"误识别"的轨迹去掉（签名匹配），返回 (保留, 被删)"""
    if not drop_sigs:
        return list(tracks), []
    keep, gone = [], []
    for tr in tracks:
        sig = track_sig(tr, n_ang)
        (gone if any(match_sig(sig, d, n_ang) for d in drop_sigs) else keep).append(tr)
    return keep, gone


# ---------------------------------------------------------------- 交互式复核

COLORS = ["#ff5bd0", "#7dff5a", "#5ad1ff", "#ffe75a", "#ff9a5a",
          "#c08bff", "#5affc8", "#ff6b6b", "#9fd0ff", "#f0f0f0"]


def _track_px(ax, tr):
    return ax.transData.transform(np.column_stack([np.asarray(tr["c"], float),
                                                   np.asarray(tr["t"], float)]))


class TrackReviewer:
    """
    弹出窗口，用鼠标点线条来删除/恢复。
        左键点线条   切换"删除 / 恢复"
        z            撤销上一次操作
        s            保存校正并退出（保存后才写 JSON）
        q / Esc      放弃本次修改退出
    """

    def __init__(self, name, X, S, tracks, labels, corr_path=None, case_key=None,
                 npz_key=None, pick_px=18):
        self.name, self.X, self.S = name, X, S
        self.tracks, self.labels = list(tracks), list(labels)
        self.corr_path, self.case_key, self.npz_key = corr_path, case_key, npz_key
        self.pick_px = pick_px
        self.deleted = set()
        self.history = []
        self.saved = False
        self.last_msg = ""          # 最近一次点击命中了哪条，显示在窗口底部，防点错

    # ---------- 距离判定
    def _pick(self, event):
        if event.inaxes is None or event.xdata is None:
            return None
        best, bestd = None, self.pick_px
        for i, tr in enumerate(self.tracks):
            if len(tr["t"]) == 0:
                continue
            pts = _track_px(self.ax, tr)
            d = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y).min()
            if d < bestd:
                best, bestd = i, d
        return best

    # ---------- 绘制
    def _draw(self):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("black")
        # ax.clear() 不会清掉 figure 级文字，重绘前必须先移除，否则每点一次就叠一层
        for t in list(self.fig.texts):
            t.remove()
        n_t, n_ang = self.X.shape
        lab_items = []
        for i, tr in enumerate(self.tracks):
            c = COLORS[i % len(COLORS)]
            if i in self.deleted:
                ax.plot(tr["c"], tr["t"], color="#6a6f74", lw=1.3, ls=(0, (3, 3)), zorder=3)
                k = len(tr["t"]) // 2
                ax.plot([tr["c"][k]], [tr["t"][k]], ls="none", marker="x", ms=10,
                        mew=2.0, color="#ff6b6b", zorder=7)
            else:
                short = len(tr["t"]) / n_t < 0.5
                lwi = 2.4 if short else 2.0
                ax.plot(tr["c"], tr["t"], color=c, lw=lwi, solid_capstyle="round", zorder=5)
                if short:
                    ax.plot([tr["c"][0], tr["c"][-1]], [tr["t"][0], tr["t"][-1]], ls="none",
                            marker="o", ms=5, mfc=c, mec="white", mew=0.9, zorder=6)
                k = int(np.argmax(tr["t"]))
                # 标签挂在轨迹末端上方；末端已到图顶时往下 clamp，否则会被裁掉看不见
                y_lab = min(tr["t"][k] + 5, n_t - 9)
                lab_items.append([float(tr["c"][k]), float(y_lab), self.labels[i], c])

        # 标签避让：靠得太近的往下错开，避免"水面舰2""渔船3"叠成一团
        lab_items.sort(key=lambda t: t[0])
        placed = []
        for x, y, txt, c in lab_items:
            while any(abs(x - px) < 34 and abs(y - py) < 9 for px, py in placed) and y > 14:
                y -= 9.0
            placed.append((x, y))
            ax.text(x, y, txt, color=c, fontsize=8, weight="bold", ha="center",
                    va="bottom", zorder=7, clip_on=True,
                    bbox=dict(boxstyle="round,pad=0.18", fc="black", ec=c, lw=0.7, alpha=0.6))
        ax.set_xlim(0, n_ang); ax.set_ylim(0, n_t)
        ticks = np.arange(0, n_ang + 1, 90)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{int((90 - t / 2) % 360)}°" for t in ticks], fontsize=8.5)
        ax.tick_params(colors="#dddddd", labelsize=8.5)
        ax.grid(color="w", alpha=0.10, lw=0.4)
        for s in ax.spines.values():
            s.set_color("#555555")
        ax.set_xlabel("方位角（0.5°/列，列 0 = 90°）", color="#dddddd", fontsize=9)
        ax.set_ylabel("时间 / s", color="#dddddd", fontsize=9)

        n_del = len(self.deleted)
        gone = "、".join(self.labels[i] for i in sorted(self.deleted))
        if len(gone) > 26:
            gone = gone[:24] + "…"
        self.fig.suptitle(
            f"{self.name}　人工复核：共 {len(self.tracks)} 条 → 保留 {len(self.tracks) - n_del} 条"
            + (f"　[已删：{gone}]" if n_del else ""),
            fontsize=12.5, y=0.972)

        # 第一行：左操作速记 / 右状态回显
        self.fig.text(0.012, 0.078,
                      "左键点线条 = 删除 / 恢复　　z = 撤销　　q = 放弃本阵",
                      ha="left", fontsize=9.5, color="#444444")
        if self.last_msg:
            self.fig.text(0.988, 0.078, self.last_msg, ha="right", fontsize=9.5,
                          weight="bold",
                          color="#c92a2a" if "删除" in self.last_msg else "#2b8a3e")
        else:
            self.fig.text(0.988, 0.078, "密集区先用工具栏放大，再点线更准", ha="right",
                          fontsize=9.0, color="#888888")

        # 第二行：最容易漏掉的那一步，单独用红字强调
        self.fig.text(0.5, 0.030,
                      "改完必须按  s  保存并重出图　·　直接点窗口右上角关闭 = 放弃本次修改",
                      ha="center", fontsize=10.5, weight="bold", color="#c92a2a")
        self.fig.canvas.draw_idle()

    # ---------- 事件
    def _on_click(self, event):
        i = self._pick(event)
        if i is None:
            return                     # 点空白不当成操作，保留上一条提示
        self.history.append(set(self.deleted))
        if i in self.deleted:
            self.deleted.discard(i)
            self.last_msg = f"已恢复：{self.labels[i]}"
        else:
            self.deleted.add(i)
            self.last_msg = f"已删除：{self.labels[i]}（按 z 可撤销）"
        self._draw()

    def _on_key(self, event):
        if event.key == "z":
            if self.history:
                self.deleted = self.history.pop()
                self._draw()
        elif event.key == "s":
            self._save()
            self.saved = True
            import matplotlib.pyplot as plt
            plt.close(self.fig)
        elif event.key in ("q", "escape"):
            self.deleted = set()
            self.saved = False
            import matplotlib.pyplot as plt
            plt.close(self.fig)

    def _save(self):
        if not self.corr_path:
            return
        data = load_corrections(self.corr_path)
        ds = data.setdefault(self.npz_key or "unknown", {})
        ds[self.case_key] = {"drop": [track_sig(self.tracks[i], self.X.shape[1])
                                      for i in sorted(self.deleted)]}
        save_corrections(self.corr_path, data)

    def show(self):
        import matplotlib
        import matplotlib.pyplot as plt

        # 白名单判断：不能用 "agg" in backend —— 交互后端 tkagg 里也含 agg，
        # 那样会把正常可交互的情况全判死。
        raw = str(matplotlib.get_backend()).lower()
        name = raw.split("://")[-1]
        gui = ("tkagg", "qtagg", "qt5agg", "qtcairo", "qt5cairo", "wxagg", "wx",
               "gtk3agg", "gtk3cairo", "gtk4agg", "gtk4cairo", "macosx",
               "nbagg", "webagg", "ipympl")
        if not raw.startswith("module://") and name not in gui:
            print("！复核窗口没能打开：matplotlib 当前后端是 %s（无界面），画不出可点的窗口。\n"
                  "  这条命令本身已跑完并出图，只是没有交互界面。\n"
                  "  处理办法：从「命令提示符 / Anaconda Prompt」直接运行 python -m sonar.app ...，\n"
                  "  或在 PyCharm 里把 Settings → Tools → Python Scientific 的\n"
                  "  「Show plots in tool window」关掉后再运行。" % raw)
            return set()
        self.fig, self.ax = plt.subplots(figsize=(11, 7.2), dpi=110)
        self.fig.subplots_adjust(left=0.085, right=0.985, top=0.905, bottom=0.165)
        self._draw()
        try:
            # 窗口标题写成「阵1 人工复核」，任务栏里能认出是哪一阵，
            # 否则一堆窗口全叫 Figure 1
            self.fig.canvas.manager.set_window_title(f"{self.case_key} 人工复核")
        except Exception:
            pass
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        plt.show()
        return self.deleted if self.saved else set()
