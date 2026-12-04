# -*- coding: utf-8 -*-
"""
core.filtering —— 伪轨迹剔除

关联出来的线不都是目标。这里有四道筛子，从上到下越来越严：
    filter_tracks        单列尖峰（宽度恒为 1 列）—— 量化台阶、旁瓣残余
    suppress_ghosts      伴生脊线（与强轨迹保持恒定间距、跟着一起走）
    filter_wide_clutter  宽混响脊（又宽又淡，横跨十几列）
    最后剩下的才是目标轨迹。

判据阈值全部有实测依据，注释里写了实测分布，改动前先看那些数字。
"""
from __future__ import annotations

import numpy as np


def ridge_width(S, k, c, ratio=0.55, max_w=15):
    """
    单帧、单峰的脊线半高全宽（列数），环形搜索。
    返回 1 表示能量只集中在一列上。
    """
    n = S.shape[1]
    row = S[k]
    ci = int(round(c)) % n
    half = row[ci] * ratio
    w = 1
    for d in range(1, max_w + 1):
        if row[(ci - d) % n] > half:
            w += 1
        else:
            break
    for d in range(1, max_w + 1):
        if row[(ci + d) % n] > half:
            w += 1
        else:
            break
    return w


def track_quality(S, tr, ratio=0.55):
    """
    轨迹级"脊线品质"：真实目标的回波宽度受阵列波束宽度限制，
    不会窄到只剩一列；而伪轨迹（单列尖峰、量化台阶、旁瓣残余）恒为 1 列。
    返回 dict(width_med, frac_wide, contrast)
    """
    ws = np.array([ridge_width(S, int(k), float(c), ratio)
                   for k, c in zip(tr["t"], tr["c"])], dtype=float)
    cs = []
    n = S.shape[1]
    for k, c in zip(tr["t"], tr["c"]):
        ci = int(round(c)) % n
        row = S[int(k)]
        side = np.concatenate([row[(ci - np.arange(6, 21)) % n],
                               row[(ci + np.arange(6, 21)) % n]])
        cs.append(row[ci] - np.median(side))
    return {
        "width_med": float(np.median(ws)),
        "frac_wide": float((ws >= 2).mean()),
        "contrast": float(np.median(cs)),
    }


def filter_tracks(tracks, S, min_frac_wide=0.6, ratio=0.55):
    """
    按脊线宽度剔除伪轨迹。
    判据：该轨迹在"宽度 >= 2 列"的帧上所占比例 >= min_frac_wide。
    实测真实目标 0.87~1.00、伪轨迹 0.22~0.41，阈值 0.6 分离干净。
    返回 (保留的轨迹, 被剔除的轨迹列表)；被剔除的轨迹带上 quality 字段便于复核。
    """
    kept, dropped = [], []
    for tr in tracks:
        q = track_quality(S, tr, ratio)
        tr["quality"] = q
        (kept if q["frac_wide"] >= min_frac_wide else dropped).append(tr)
    return kept, dropped


def suppress_ghosts(tracks, n_ang=720, flat=1.2, min_off=4.0, max_off=30.0,
                    min_common=40):
    """
    剔除"伴生脊线"：与某条更强轨迹保持恒定方位差、跟着它一起走的细线。

    来源是旁瓣/多途/栅瓣 —— 真实目标换一个方位，它的旁瓣也换同样的量，
    所以两条线在图上永远平行，间距是个常数。

    三条判据缺一不可
        间距标准差 <= flat      真目标之间的标准差实测 2~280 列，伴生线 0.1~0.9 列
        间距在 4~30 列之间       旁瓣只出现在主瓣附近的几个波束宽度内；
                                 两个真目标也可以碰巧平行，但间距往往几十上百列
        共同帧 >= min_common    只有几十帧重叠时，两条直线的标准差天然就小，不能作数

    从最强的一条往下审，凡与"已认可"的轨迹平行者判为伴生，
    避免两条线互相判死（强的留下才合理，旁瓣不可能比主瓣强）。
    """
    pool = [t for t in tracks if len(t.get("t", [])) > 0]
    if len(pool) < 2:
        return list(tracks), []
    order = sorted(range(len(pool)),
                   key=lambda i: float(pool[i].get("quality", {}).get("contrast", 0)),
                   reverse=True)
    accepted: list[int] = []
    ghosts: list[int] = []
    for i in order:
        ti = np.asarray(pool[i]["t"])
        ci = np.asarray(pool[i]["c"], float)
        is_ghost = False
        for k in accepted:
            common = np.intersect1d(ti, np.asarray(pool[k]["t"]))
            if len(common) < min_common:
                continue
            ck = np.asarray(pool[k]["c"], float)
            d = np.interp(common, ti, ci) - np.interp(common, pool[k]["t"], ck)
            d = (d + n_ang / 2) % n_ang - n_ang / 2      # 圆周差分
            m = float(np.mean(d))
            off = min(abs(m), n_ang - abs(m))            # 720 列是闭环，351 列其实就是 9 列
            r = d - m
            r = (r + n_ang / 2) % n_ang - n_ang / 2
            if np.std(r) <= flat and min_off <= off <= max_off:
                is_ghost = True
                pool[i]["ghost_of"] = k
                break
        (ghosts if is_ghost else accepted).append(i)

    keep = [pool[i] for i in sorted(accepted)]      # 保持原始顺序，图上标签才稳定
    drop = [pool[i] for i in sorted(ghosts)]
    return keep, drop


def filter_wide_clutter(tracks, max_w=8.0, max_con=20.0):
    """
    剔除"宽混响脊"：又宽又淡、横跨十几列的那类脊线。

    实测（11 组 × 4 阵，129 条真轨迹 / 37 条假轨迹）
        真目标  宽度中位 2~5 列（1~2.5°），对比度中位 328
        混响脊  宽度中位 14~19 列（7~10°），对比度 3~16
    判据：宽度 >= max_w 列，且 0 < 对比度 <= max_con。

    为什么把 对比度<=0 排除在外
        负对比度是"谷底伪峰"，这类线往往是弱目标的碎片（实测老数据里
        潜艇4 的 45 帧片段就是 -20.7），剔了会把真目标一起带走。
        这里宁可放过，只处理"略高于背景、又特别宽"的混响脊。
        同理老数据里一条 14 列宽、对比度 26.3 的真轨迹也不会被误伤。

    返回 (保留, 剔除)
    """
    if max_w <= 0:
        return list(tracks), []
    keep, drop = [], []
    for tr in tracks:
        q = tr.get("quality", {}) or {}
        w = float(q.get("width_med", 0))
        con = float(q.get("contrast", 0))
        (drop if (w >= max_w and 0.0 < con <= max_con) else keep).append(tr)
    return keep, drop
