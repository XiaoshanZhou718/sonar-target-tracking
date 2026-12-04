# -*- coding: utf-8 -*-
"""
core.evaluate —— 拿真值对账

    evaluate             每条轨迹盖住了目标多少帧（命中率）、偏差多大
    crowding             轨迹之间挤不挤（决定图上用哪种画法）
    uncovered_segments   哪个目标整段没提取出来（图上据实标注，不画假线）
"""
from __future__ import annotations

import numpy as np

from .track import _circ_dist


def evaluate(tracks, truth_col, names, tol=2.0, n_ang=720):
    """
    用真值点位算：每个目标有多少帧被轨迹覆盖（命中率），以及偏差中位数。
    返回 [(目标名, 命中率, 偏差中位px, 帧数)]
    """
    rows = []
    T = truth_col.shape[0]
    all_t = np.concatenate([tr["t"] for tr in tracks]) if tracks else np.empty(0)
    all_c = np.concatenate([tr["c"] for tr in tracks]) if tracks else np.empty(0)

    for j, nm in enumerate(names):
        hit = 0; errs = []
        for k in range(T):
            if len(all_t) == 0:
                break
            sel = all_c[all_t == k]
            if len(sel) == 0:
                continue
            d = _circ_dist(sel, truth_col[k, j], n_ang)
            if d.min() <= tol:
                hit += 1; errs.append(d.min())
        rows.append((nm, hit / T, float(np.median(errs)) if errs else float("nan"), T))
    return rows


def crowding(tracks, n_ang=720):
    """
    拥挤度：任意两条轨迹在共同帧上的最小间距的 p10（用于自动选画法）
    返回 (p10_px, 全局最小_px, 是否交叉)
    """
    if len(tracks) < 2:
        return float("inf"), float("inf"), False
    mins = []
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            common = np.intersect1d(a["t"], b["t"])
            if len(common) == 0:
                continue
            ca = np.interp(common, a["t"], a["c"])
            cb = np.interp(common, b["t"], b["c"])
            d = _circ_dist(ca, cb, n_ang)
            mins.append(d.min())
    if not mins:
        return float("inf"), float("inf"), False
    mins = np.asarray(mins)
    return float(np.percentile(mins, 10)), float(mins.min()), bool((mins < 1.0).any())


def uncovered_segments(tracks, truth_col, names, n_ang=720, tol=2.0,
                       min_recall=0.5, min_seg=4):
    """
    找出"没提取出来"的真值目标，并把其中没有任何轨迹覆盖的帧段切出来。

    用途：图上不能画一条假的轨迹，但可以如实标出真值位置 ——
          这样看图的人知道是"目标不可分辨"，而不是"算法在这里犯懒"。
    返回 [{'name', 'recall', 'segments': [(t0, t1, cols)], ...}]
    """
    if truth_col is None:
        return []
    n_t = truth_col.shape[0]
    out = []
    for nm, rec, err, T in evaluate(tracks, truth_col, names, tol=tol, n_ang=n_ang):
        if rec >= min_recall:
            continue
        j = names.index(nm)
        cov = np.zeros(n_t, bool)
        for tr in tracks:
            for tt, cc in zip(tr["t"], tr["c"]):
                if _circ_dist(np.array([cc]), truth_col[int(tt), j], n_ang)[0] <= tol:
                    cov[int(tt)] = True
        segs, s = [], None
        for t in range(n_t):
            if not cov[t] and s is None:
                s = t
            if cov[t] and s is not None:
                segs.append((s, t - 1)); s = None
        if s is not None:
            segs.append((s, n_t - 1))
        segs = [sg for sg in segs if sg[1] - sg[0] >= min_seg]
        if not segs:
            continue
        longest = max(segs, key=lambda sg: sg[1] - sg[0])
        out.append(dict(name=nm, recall=rec, err=err,
                        segments=[(a, b, truth_col[a:b + 1, j]) for a, b in segs],
                        longest=longest))
    return out
