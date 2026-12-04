# -*- coding: utf-8 -*-
"""
core.preprocess —— 显著度图：背景抑制 + σ 归一

这是整条流水线的第一步，也是"弱目标能不能看见"的关键：
0.2 dB 的弱脊线在原始 dB 图里被 9 dB 的强目标挤成一个颜色，
但换成"相对本行噪声的倍数"之后，两者能同屏可见。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def saliency(X, bg_w=81, t_smooth=3, floor_ratio=0.5):
    """
    A1 背景抑制：沿方位做宽中值滤波当背景，减掉
    A2 σ 归一：用每行的 MAD 估噪声，把残差换算成 σ 单位
    这样 0.2 dB 的弱脊线（σ≈0.013 dB）也能到 15σ 量级，与 9 dB 的强目标同屏可见

    返回 S(σ), R(残差 dB), sig(每行噪声)
    """
    bg = ndimage.median_filter(X, size=(1, bg_w), mode="nearest")
    R = X - bg

    med = np.median(R, axis=1, keepdims=True)
    sig = 1.4826 * np.median(np.abs(R - med), axis=1, keepdims=True)
    floor = float(np.median(sig)) * floor_ratio
    sig = np.maximum(sig, floor if floor > 0 else 1e-9)

    S = np.clip(R, 0, None) / sig
    if t_smooth and t_smooth > 1:
        S = ndimage.uniform_filter1d(S, size=t_smooth, axis=0, mode="nearest")
    return S, R, sig[:, 0]
