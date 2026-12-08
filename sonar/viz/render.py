# -*- coding: utf-8 -*-
"""
viz.render —— 三栏图：原始强度 → 显著度 → 轨迹

按拥挤程度自动选画法（判据：轨迹两两最小间距的 p10）
    稀疏 gap > 30px      → wide   ：加粗 + 白描边 + 末端标签
    密集 4 < gap <= 30px → rail   ：细线 + 高对比配色 + 分道标注，不加粗
    重叠 gap <= 4px      → facet  ：细线总览 + 拥挤区段放大开窗

这一层只负责"把数组画成图"，不做任何检测判断。
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib

# 批处理在后台线程里画图，碰 Tk 会随机卡死，所以默认用无界面后端。
# 人工复核要弹交互窗口，入口在导入本模块前把 SONAR_INTERACTIVE 置 1。
if os.environ.get("SONAR_INTERACTIVE") != "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import rcParams

from .. import core as sc

# 每批只标定一次的版式边距：{栏数: dict(left/right/bottom/top/wspace/hspace)}
_LAYOUT_CACHE: dict[int, dict] = {}

# 中文字体按平台依次回退：Windows 上没有 SimHei 就用雅黑，macOS 用苹方，
# Linux / 容器里用 Noto 或文泉驿（Docker 镜像装的是 fonts-wqy-zenhei）。
# matplotlib 3.6+ 支持按字符逐个回退，所以这个列表里的字体不必全部存在。
rcParams["font.sans-serif"] = [
    "SimHei",              # Windows
    "Microsoft YaHei",     # Windows 备选
    "PingFang SC",         # macOS
    "Heiti SC",            # macOS 旧版
    "Noto Sans CJK SC",    # Linux
    "WenQuanYi Zen Hei",   # Linux / 容器
    "DejaVu Sans",         # 兜底，无中文但不报错
]
rcParams["axes.unicode_minus"] = False

COLORS = ["#ff4d4d", "#ffd93d", "#4dff88", "#4dd2ff", "#ff8adf", "#c9a0ff", "#ffa04d"]
MODE_CN = {"wide": "稀疏 → 加粗凸显", "rail": "密集 → 分道/高对比", "facet": "重叠 → 分区放大"}
MODE_CN_3 = {"wide": "稀疏 → 加粗凸显", "rail": "密集 → 分道/高对比",
             "facet": "重叠 → 细线分色"}


def decide(tracks, n_ang=720):
    """按拥挤度选画法，返回 (mode, info)"""
    p10, gmin, cross = sc.crowding(tracks, n_ang)
    if p10 > 30:
        mode = "wide"          # 间距够大，加粗最直观
    elif p10 > 8:
        mode = "rail"          # 加粗会碰在一起，改走细线+高对比+分道标注
    else:
        mode = "facet"         # 再近就只能靠放大把间距拉开
    info = dict(gap_p10=p10, gap_min=gmin, crossed=cross, n_track=len(tracks))
    return mode, info


def theta_of_col(col):
    return np.mod(90.0 - np.asarray(col) / 2.0, 360.0)


def _axis(ax, n_ang, n_t, ylabel="时间 / s"):
    ax.set_xlim(0, n_ang); ax.set_ylim(0, n_t)
    ticks = np.arange(0, n_ang + 1, 90)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{theta_of_col(c):.0f}°" for c in ticks], fontsize=8)
    ax.set_xlabel("方位角（0.5°/列，列 0 = 90°）", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)


def _name_tracks(tracks, truth_col, names, n_ang=720):
    """给轨迹配上目标名（靠真值最近邻投票），配不上的叫 T${i}"""
    labels = []
    for i, tr in enumerate(tracks):
        best, bestd = None, 1e9
        for j, nm in enumerate(names):
            d = sc._circ_dist(tr["c"], truth_col[tr["t"], j], n_ang)
            md = np.median(d)
            if md < bestd:
                best, bestd = nm, md
        labels.append(best if bestd < 3.0 else f"T{i + 1}")
    return labels


def _roll_crop(X, tracks, center_col, half_w, row_range, n_ang):
    """把方位滚到中间再裁窗口，避免跨 0/719 断掉；返回的轨迹坐标已换算到裁剪窗口内"""
    shift = (int(round(center_col)) - n_ang // 2) % n_ang
    Xr = np.roll(X, -shift, axis=1)
    x0 = n_ang // 2 - half_w
    r0, r1 = row_range
    sub = Xr[r0:r1, x0:x0 + 2 * half_w]
    out = []
    for tr in tracks:
        c = ((tr["c"] - shift) % n_ang) - x0          # 关键：减去窗口左边界，落到窗口坐标系
        m = (tr["t"] >= r0) & (tr["t"] < r1)
        out.append(((tr["t"][m] - r0), c[m]))
    return sub, out


def plot_case(name, X, S, tracks, truth_col, names, out_path, mode=None, meta=None,
              max_panels=4, unresolved=None):
    """画三联图（重叠情形默认加第 4 幅放大图；max_panels=3 时强制只画三栏）"""
    n_t, n_ang = X.shape
    if mode is None:
        mode, info = decide(tracks, n_ang)
    else:
        info = decide(tracks, n_ang)[1]
        info["forced_by"] = "manual"

    labels = _name_tracks(tracks, truth_col, names, n_ang) if truth_col is not None else \
             [f"T{i+1}" for i in range(len(tracks))]
    n_panel = 4 if (mode == "facet" and max_panels >= 4) else 3
    fig, axes = plt.subplots(n_panel, 1, figsize=(13.5, 3.3 * n_panel), dpi=130)
    # 复用上一次标定好的边距：必须在 fig.colorbar() 之前设好，
    # 因为 colorbar 是按住当时那个轴的框来定位的。
    pars = _LAYOUT_CACHE.get(n_panel)
    if pars is not None:
        fig.subplots_adjust(**pars)

    # ---- ① 原始强度图 ----
    ax = axes[0]
    vmin, vmax = np.percentile(X, 2), np.percentile(X, 99.6)
    im = ax.imshow(X, cmap="jet", aspect="auto", origin="lower",
                   extent=[0, n_ang, 0, n_t], vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title("① 原始强度图（与原始数据同一画法）：弱目标被强目标的色标挤没了", fontsize=11)
    _axis(ax, n_ang, n_t)
    fig.colorbar(im, ax=ax, pad=0.008, label="dB")

    # ---- ② 显著度图（σ 单位，log 压缩）----
    ax = axes[1]
    Slog = np.log10(np.clip(S, 1.0, None))
    im = ax.imshow(Slog, cmap="inferno", aspect="auto", origin="lower",
                   extent=[0, n_ang, 0, n_t], vmin=0, vmax=max(3.0, np.percentile(Slog, 99.9)),
                   interpolation="nearest")
    ax.set_title("② 测线显著度图（背景抑制 + σ 归一，log10 压缩）：0.2 dB 的潜5 也点亮了", fontsize=11)
    _axis(ax, n_ang, n_t)
    fig.colorbar(im, ax=ax, pad=0.008, label="log10(σ)")

    # ---- ③ 轨迹图 ----
    ax = axes[2]
    ax.set_facecolor("black")
    # 未能提取的真值目标：灰虚线画出其真实位置，说明"不是漏检，是不可分辨"
    for seg in (unresolved or []):
        cols, t0, t1 = seg["cols"], seg["t0"], seg["t1"]
        ax.plot(cols, np.arange(t0, t1 + 1), color="#767d82", lw=1.3,
                ls=(0, (1.0, 2.6)), zorder=1)
        if seg.get("label"):
            km = (t1 - t0) // 2
            ax.text(cols[km] + 8, t0 + km, seg["label"], color="#e6e9eb", fontsize=7.4,
                    rotation=90, ha="left", va="center", zorder=6, clip_on=True,
                    bbox=dict(boxstyle="round,pad=0.14", fc="black", ec="none", alpha=0.6))
    if unresolved:
        ax.text(0.012, 0.035, "灰色点线 = 该目标未能提取，仅示真值位置",
                transform=ax.transAxes, fontsize=7.6, color="#d5d9dc", zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="#5a6166", lw=0.6,
                          alpha=0.85))
    lw = 3.0 if mode == "wide" else 1.1
    items = []
    for i, tr in enumerate(tracks):
        frac = len(tr["t"]) / n_t
        short = frac < 0.5                        # 只在少数帧出现的轨迹：加粗 + 端点圆圈，别让它缩成一个点
        c = COLORS[i % len(COLORS)]
        lwi = max(lw, 2.2) if short else lw
        ax.plot(tr["c"], tr["t"], color=c, lw=lwi, ls="-", solid_capstyle="round",
                zorder=5,
                path_effects=[pe.withStroke(linewidth=lwi + 1.6, foreground="white")])
        if short:
            ax.plot([tr["c"][0], tr["c"][-1]], [tr["t"][0], tr["t"][-1]], ls="none",
                    marker="o", ms=5.0, mfc=c, mec="white", mew=0.9, zorder=6)
            # 短轨迹的标签塞不进拥挤区，用引线甩到左下方的空白处
            ax.annotate(f"{labels[i]} {len(tr['t'])}帧", xy=(tr["c"][0], tr["t"][0]),
                        xytext=(tr["c"][0] - 34, tr["t"][0] - 20),
                        fontsize=8, color=c, weight="bold", ha="right", va="center",
                        zorder=8, clip_on=True,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.9,
                                        shrinkA=1, shrinkB=3),
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec=c, lw=0.7,
                                  alpha=0.78),
                        path_effects=[pe.withStroke(linewidth=1.4, foreground="black")])
        else:
            k = int(np.argmax(tr["t"]))
            items.append((tr["c"][k], labels[i], c))
    _place_labels(ax, items, n_t, n_ang)
    mode_cn = MODE_CN[mode] if n_panel == 4 else MODE_CN_3[mode]
    ax.set_title(f"③ 轨迹提取（{len(tracks)} 条）　[{mode_cn}]　"
                 f"最小间距 p10={info['gap_p10']:.1f}px　（带帧数=部分时段可分辨）", fontsize=11)
    _axis(ax, n_ang, n_t)
    ax.grid(color="w", alpha=0.12, lw=0.4)

    # ---- ④ 拥挤区放大（仅 facet 且允许四栏时）----
    if n_panel == 4:
        ax = axes[3]
        k0, c0 = _worst_pair(tracks, n_ang)
        half_w = _zoom_half_width(tracks, k0, n_ang)
        r0 = max(int(k0) - 25, 0); r1 = min(int(k0) + 35, n_t)
        # 在总览图上用虚线框出放大区段（填充色会盖住内容，改成两条界线）
        axes[2].axhline(r0, color="#7dff5a", lw=0.9, ls="--", alpha=0.8)
        axes[2].axhline(r1, color="#7dff5a", lw=0.9, ls="--", alpha=0.8)

        sub, subtr = _roll_crop(X, tracks, c0, half_w, (r0, r1), n_ang)
        ax.imshow(sub, cmap="jet", aspect="auto", origin="lower",
                  extent=[0, sub.shape[1], r0, r1], vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xlim(0, sub.shape[1]); ax.set_ylim(r0, r1)
        for i, (tt, cc) in enumerate(subtr):
            if len(tt) == 0:
                continue
            ax.plot(cc, tt + r0, color=COLORS[i % len(COLORS)], lw=2.6,
                    path_effects=[pe.withStroke(linewidth=4.0, foreground="white")])
            ax.text(cc[-1], r1 - (r1 - r0) * (0.05 + 0.09 * (i % 4)), labels[i],
                    color=COLORS[i % len(COLORS)], fontsize=9, weight="bold", ha="center",
                    va="top", clip_on=True, zorder=9,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="black")])
        ax.set_title(f"④ 拥挤区段放大（时间 {r0}-{r1}s，方位 ≈±{half_w/2*0.5:.0f}°）："
                     f"放大后间距拉开，再加粗就清楚了", fontsize=11)
        ax.set_xlabel("方位列（窗口内相对坐标）", fontsize=9)
        ax.set_ylabel("时间 / s", fontsize=9)

    fig.suptitle(f"{name}　测线显著度与轨迹提取", fontsize=14, y=0.995)
    # 版式：tight_layout() 每张图都要把所有轴、所有文字重新排一遍（实测 ~150 ms），
    # savefig(bbox_inches="tight") 再为了量裁剪范围整画一遍（~70 ms）。
    # 但三栏/四栏的边距其实是稳定的（字体、标题高度、刻度宽度每次都一样），
    # 所以每批里只用第一张图跑一次 tight_layout，把结论记进 _LAYOUT_CACHE，
    # 后面的图在加 colorbar 之前（见上方 subplots 后那几行）直接套用。
    if pars is None:
        fig.tight_layout()
        sp = fig.subplotpars
        _LAYOUT_CACHE[n_panel] = dict(left=sp.left, right=sp.right, bottom=sp.bottom,
                                      top=sp.top, wspace=sp.wspace, hspace=sp.hspace)

    # 各栏横轴必须等宽，否则同一方位列在上下两栏里不落在同一条竖线上，没法对着看：
    # ①② 右侧挂了 colorbar，轴框被切掉一块；③（以及 facet 的④）没有 colorbar，
    # 会一直顶到最右边，比上面多伸出一截。这里把后几栏统一收成前两栏中较窄的那个宽度，
    # 左边界保持不动 —— 空出来的那块正好是 colorbar 的位置。
    _w = min(axes[0].get_position().width, axes[1].get_position().width)
    for _ax in axes[2:]:
        _p = _ax.get_position()
        if abs(_p.width - _w) > 1e-6:
            _ax.set_position([_p.x0, _p.y0, _w, _p.height])

    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return mode, info, labels


def _place_labels(ax, items, n_t, n_ang, fontsize=8, w_scale=1.0):
    """
    分层避让放标签：按 x 排序，每层记录已占用的 x 区间，
    找到第一个不撞层的放上去。相邻轨迹的标签就不会叠在一起。
    items: [(x, text, color)]
    w_scale: 面板变小时文字相对变宽，按比例放大占位估算
    """
    levels = [0.955, 0.875, 0.795, 0.715, 0.635, 0.555]
    occupied = [[] for _ in levels]
    for x, text, color in sorted(items, key=lambda t: t[0]):
        w = (9.5 * len(text) + 10) * w_scale    # 估算标签占的方位列宽（含底色框）
        lo, hi = x - w / 2, x + w / 2
        for L, yf in enumerate(levels):
            if all(hi < a or lo > b for a, b in occupied[L]):
                occupied[L].append((lo, hi))
                ax.text(x, n_t * yf, text, color=color, fontsize=fontsize, ha="center",
                        va="top", weight="bold", clip_on=True, zorder=9,
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec=color,
                                  lw=0.7, alpha=0.72),
                        path_effects=[pe.withStroke(linewidth=1.4, foreground="black")])
                break


def _worst_pair(tracks, n_ang):
    """找出间距最小的一对轨迹所在的帧与位置，用于决定放大窗口"""
    best = (1e9, 0, 0)
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            common = np.intersect1d(a["t"], b["t"])
            if len(common) == 0:
                continue
            ca = np.interp(common, a["t"], a["c"])
            cb = np.interp(common, b["t"], b["c"])
            d = sc._circ_dist(ca, cb, n_ang)
            m = int(np.argmin(d))
            if d[m] < best[0]:
                best = (float(d[m]), int(common[m]), float((ca[m] + cb[m]) / 2))
    return best[1], best[2]


def _zoom_half_width(tracks, k0, n_ang, lo=18, hi=55):
    """按该时刻附近所有轨迹的分布宽度，自动定放大窗口的半宽"""
    cols = []
    for tr in tracks:
        m = np.abs(tr["t"] - k0) <= 20
        if m.any():
            cols.extend(tr["c"][m])
    if not cols:
        return lo
    cols = np.asarray(cols)
    ref = np.median(cols)
    spread = np.percentile(sc._circ_dist(cols, ref, n_ang), 90)
    return int(np.clip(spread + 12, lo, hi))


# 公开别名：外部脚本不必再用下划线开头的私有函数
name_tracks = _name_tracks
