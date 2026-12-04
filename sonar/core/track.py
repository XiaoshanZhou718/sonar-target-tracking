# -*- coding: utf-8 -*-
"""
core.track —— 轨迹关联

把逐帧的孤立峰串成轨迹：环形最近邻 + 速度预测，允许短暂断帧。
方位是 0~360° 闭合的，所以"719 列到 1 列"实际只走了 2 列，
这里所有距离、位移都必须按环形算，否则会在接缝处断成两条轨迹。
"""
from __future__ import annotations

import numpy as np


def _circ_dist(a, b, n):
    d = np.abs(np.asarray(a) - np.asarray(b)) % n
    return np.minimum(d, n - d)


def _circ_delta(new, old, n):
    """带符号的环形最短位移，避免 719->1 被算成 -718"""
    d = (np.asarray(new) - np.asarray(old)) % n
    return np.where(d > n / 2, d - n, d)


def link_tracks(peaks, n_ang, gate=5.0, max_gap=12, min_len=40, merge_tol=2.0):
    """
    环形最近邻 + 速度预测，把逐帧峰串成轨迹。
    gate: 每帧允许的最大位移(px)；max_gap: 允许连续断几帧；min_len: 最短轨迹长度
    返回 [{'t': [...], 'c': [...], 's': [...]}]
    """
    tracks = []
    active = []

    for k, (cols, scores) in enumerate(peaks):
        used = np.zeros(len(cols), dtype=bool)

        # 1) 先给已有轨迹接续（按"离预测位置最近"贪心）
        for tr in active:
            if tr["gap"] > max_gap:
                continue
            pred = (tr["c"][-1] + tr["v"]) % n_ang
            d = _circ_dist(pred, cols, n_ang)
            if len(d) == 0:
                continue
            d = np.where(used, np.inf, d)
            j = int(np.argmin(d))
            if d[j] <= gate:
                prev = tr["c"][-1]
                tr["c"].append(cols[j]); tr["s"].append(scores[j]); tr["t"].append(k)
                tr["v"] = 0.7 * tr["v"] + 0.3 * _circ_delta(cols[j], prev, n_ang)
                tr["gap"] = 0
                used[j] = True
            else:
                tr["gap"] += 1

        # 2) 剩下的峰开新轨迹
        for j in np.where(~used)[0]:
            tr = {"t": [k], "c": [float(cols[j])], "s": [float(scores[j])], "v": 0.0, "gap": 0}
            tracks.append(tr); active.append(tr)

        active = [t for t in active if t["gap"] <= max_gap]

    # 过滤短轨迹 + 合并重复
    tracks = [t for t in tracks if len(t["t"]) >= min_len]
    tracks.sort(key=lambda t: -len(t["t"]))
    kept = []
    for tr in tracks:
        dup = False
        for kt in kept:
            common = set(tr["t"]) & set(kt["t"])
            if len(common) > 0.5 * len(tr["t"]):
                a = np.array([tr["c"][tr["t"].index(k)] for k in common])
                b = np.array([kt["c"][kt["t"].index(k)] for k in common])
                if np.median(_circ_dist(a, b, n_ang)) < merge_tol:
                    dup = True
                    break
        if not dup:
            kept.append(tr)

    for tr in kept:
        tr["t"] = np.asarray(tr["t"]); tr["c"] = np.asarray(tr["c"]); tr["s"] = np.asarray(tr["s"])
    return kept
