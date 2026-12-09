# -*- coding: utf-8 -*-
"""
U-Net 输入构造 —— 训练与推理必须走同一份，否则喂进去的分布对不上。

为什么单独抽一个模块
    train_unet.py（离线训练）和 sonar/unet_guard.py（主流程推理）都要把
    (T, A) 的显著度图变成 (C, T, A) 的网络输入。两处各写一份，改一处忘另一处
    就会出现"训练用 3 通道、推理用 1 通道"这种静默错位，指标掉一大截还查不出原因。

通道含义
    s  显著度本身（逐行 σ 倍数，log 压缩）
    p  时间积分后的显著度 —— 一条脊线能撑住十几帧是真目标，
       一两帧就散的是杂波。单看 s 两者一模一样，加了 p 才分得开
    r  残差 z 分数（保留 s 里被 clip 掉的谷）
"""
from __future__ import annotations

import numpy as np


def build_input(S, X, sig, channels: str) -> np.ndarray:
    """
    (T, A) 显著度 → (C, T, A) float32。

    S        显著度图，已是 σ 倍数
    X        原始强度（只有 channels 含 r 时才用，可为 None）
    sig      每行噪声尺度（只有 channels 含 r 时才用）
    channels 形如 "s"、"s,p"、"s,r"
    """
    S = np.asarray(S, dtype=np.float32)
    # log 压缩：直接把 0~900σ 线性喂给网络，弱目标会被压成 0.02，等于白给
    ch = [np.log10(np.clip(S, 1.0, None)) / 3.0]

    if "p" in channels:
        from scipy.ndimage import uniform_filter
        # 时间窗 15 帧、方位窗 5 列：目标约 0.3 列/帧漂移，15 帧漂 5 列刚好盖住；
        # 方位轴是环形的用 wrap，时间轴用 nearest
        P = uniform_filter(S, size=(15, 5), mode=("nearest", "wrap"))
        ch.append(np.log10(np.clip(P, 1.0, None)) / 3.0)

    if "r" in channels and X is not None:
        X = np.asarray(X, dtype=np.float32)
        # 残差 z 分数：保留 S 里被 clip 掉的负残差（谷），量级压到和上面接近
        R = X - np.median(X, axis=1, keepdims=True)
        s = np.maximum(np.asarray(sig, dtype=np.float32), 1e-9)[:, None]
        ch.append(np.clip(R / s, -6.0, 60.0) / 20.0)

    return np.stack(ch).astype(np.float32)
