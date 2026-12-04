# -*- coding: utf-8 -*-
"""
core.detect —— 逐帧峰检测

在显著度图上逐行找局部极大，再用抛物线插值把峰位细化到亚像素。
输出是"每帧一堆孤立点"，还没成线——串成轨迹是 track 的事。
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def _subpixel(y, idx):
    """抛物线插值，把峰位从整像素细化到 ~0.1px"""
    out = np.zeros(len(idx), dtype=np.float64)
    for j, p in enumerate(idx):
        if 0 < p < len(y) - 1:
            a, b, c = y[p - 1], y[p], y[p + 1]
            den = a - 2 * b + c
            if abs(den) > 1e-12:
                out[j] = np.clip(0.5 * (a - c) / den, -0.5, 0.5)
    return out


def detect_peaks(S, thr=8.0, min_sep=3):
    """
    逐行找局部极大。返回 list（长度 = 行数），每项 = (cols(亚像素), scores)
    """
    peaks = []
    for k in range(S.shape[0]):
        idx, _ = find_peaks(S[k], height=thr, distance=min_sep)
        if len(idx) == 0:
            peaks.append((np.empty(0), np.empty(0)))
            continue
        off = _subpixel(S[k], idx)
        cols = (idx + off) % S.shape[1]
        peaks.append((cols, S[k, idx]))
    return peaks
