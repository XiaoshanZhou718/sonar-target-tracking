# -*- coding: utf-8 -*-
"""
core.preprocess —— 显著度图：背景抑制 + σ 归一

这是整条流水线的第一步，也是"弱目标能不能看见"的关键：
0.2 dB 的弱脊线在原始 dB 图里被 9 dB 的强目标挤成一个颜色，
但换成"相对本行噪声的倍数"之后，两者能同屏可见。

关于多线程
    方位向宽中值滤波占了单阵计算量的一半（300×720、81 列窗实测 142 ms）。
    滤波只沿 axis=1 做，行与行互不影响，所以按行切成几块丢线程池，
    scipy 的 C 内核会释放 GIL，实测 6 线程 38 ms、结果与整块单线程逐位相同。
    块边界不会改变任何一个像素的值（mode="nearest" 只在 axis=1 生效），
    所以这是纯粹的加速，不碰算法口径。
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

# 0 = 自动（按核数给 4 个）；批量多进程时由 batch 层下调，避免 N×M 超订
_MEDIAN_THREADS = 0


def set_median_threads(n: int) -> None:
    """线程预算。批量开 W 个进程时调用 set_median_threads(max(1, 核数//W))。"""
    global _MEDIAN_THREADS
    _MEDIAN_THREADS = max(0, int(n))


def median_threads() -> int:
    if _MEDIAN_THREADS > 0:
        return _MEDIAN_THREADS
    return max(1, min(4, (os.cpu_count() or 1) // 2))


def _background(X, bg_w: int):
    """
    沿方位（axis=1）的宽中值滤波，按行分块并行；结果与不分块逐位相同。
    """
    n_row = X.shape[0]
    nw = median_threads()
    # 块太小线程开销反而更贵；行数少或窗口窄时直接单线程
    if nw <= 1 or n_row < 4 * nw or bg_w < 8:
        return ndimage.median_filter(X, size=(1, bg_w), mode="nearest")

    chunks = np.array_split(np.arange(n_row), nw)

    def run(rows):
        return ndimage.median_filter(np.ascontiguousarray(X[rows]),
                                     size=(1, bg_w), mode="nearest")

    with ThreadPoolExecutor(max_workers=nw) as ex:
        parts = list(ex.map(run, chunks))
    return np.vstack(parts)


def saliency(X, bg_w=81, t_smooth=3, floor_ratio=0.5):
    """
    A1 背景抑制：沿方位做宽中值滤波当背景，减掉
    A2 σ 归一：用每行的 MAD 估噪声，把残差换算成 σ 单位
    这样 0.2 dB 的弱脊线（σ≈0.013 dB）也能到 15σ 量级，与 9 dB 的强目标同屏可见

    返回 S(σ), R(残差 dB), sig(每行噪声)
    """
    bg = _background(X, bg_w)
    R = X - bg

    med = np.median(R, axis=1, keepdims=True)
    sig = 1.4826 * np.median(np.abs(R - med), axis=1, keepdims=True)
    floor = float(np.median(sig)) * floor_ratio
    sig = np.maximum(sig, floor if floor > 0 else 1e-9)

    S = np.clip(R, 0, None) / sig
    if t_smooth and t_smooth > 1:
        S = ndimage.uniform_filter1d(S, size=t_smooth, axis=0, mode="nearest")
    return S, R, sig[:, 0]
