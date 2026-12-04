# -*- coding: utf-8 -*-
"""
core.readers —— 输入读取与反解

    load_npz_dataset  读 spectrum_terrain.npz  -> ({阵号: X(dB)}, meta)
    load_truth        读 bearing_truth.npz     -> ({阵号: png_col}, 目标名)
    load_labels       读 mask_labels.npz       -> ({阵号: 0/1 mask})
    decode_png        jet 热图 PNG 反解成相对强度

数据约定（已用 bearing_truth 反推验证）
    X 形状 (时间, 方位)，单位 dB；行 = 时间(block_dur 秒/行)，列 = 方位(angle_step 度/列)
    列坐标与方位角：col = (180 - 2θ) mod 720  <=>  θ = (90 - col/2) mod 360
    所有涉及列的运算都按环形（circular）处理，因为方位是 0~360° 闭合的
"""
from __future__ import annotations

import re

import numpy as np


def load_npz_dataset(path):
    """读取 spectrum_terrain.npz -> ({阵号: X(dB)}, meta)"""
    d = np.load(path)
    cases = {}
    for k in d.files:
        m = re.fullmatch(r"spectrum_阵(\d+)", k)
        if m:
            cases[int(m.group(1))] = d[k].astype(np.float64)
    meta = {
        "angle_step": float(d["angle_step"]) if "angle_step" in d.files else 0.5,
        "block_dur": float(d["block_dur"]) if "block_dur" in d.files else 1.0,
    }
    return cases, meta


def load_truth(path):
    """读取 bearing_truth.npz -> ({阵号: png_col (T,N)}, 目标名列表)"""
    d = np.load(path)
    names = [str(x) for x in d["names"]]
    truth = {}
    for k in d.files:
        m = re.fullmatch(r"png_col_阵(\d+)", k)
        if m:
            truth[int(m.group(1))] = d[k].astype(np.float64)
    return truth, names


def load_labels(path):
    """读取 mask_labels.npz -> {阵号: 0/1 mask}"""
    d = np.load(path)
    out = {}
    for k in d.files:
        m = re.fullmatch(r"labels_阵(\d+)", k)
        if m:
            out[int(m.group(1))] = d[k].astype(np.uint8)
    return out


def decode_png(path):
    """
    把 jet 热图 PNG 反解成相对强度（0~1）。
    返回 (X, color_err, saturated)
        X          相对强度，形状 (T, A)，行序与原始数组一致
        color_err  每个像素到最近 jet 色的距离（0~441），用于判断是不是 jet 渲染
        saturated  是否落在色表两端（信息已丢失）
    """
    from PIL import Image
    from matplotlib import colormaps

    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    lut = (colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)

    flat = a.reshape(-1, 3)
    idx = np.empty(len(flat), np.uint8)
    err = np.empty(len(flat), np.float32)
    for s in range(0, len(flat), 20000):                    # 分块，免得爆内存
        blk = flat[s:s + 20000]
        d = ((blk[:, None, :] - lut[None, :, :]) ** 2).sum(-1)
        idx[s:s + 20000] = d.argmin(1)
        err[s:s + 20000] = np.sqrt(d.min(1))

    X = (idx.reshape(a.shape[:2]).astype(np.float64)) / 255.0
    return X, err.reshape(a.shape[:2]), (idx.reshape(a.shape[:2]) <= 1) | (idx.reshape(a.shape[:2]) >= 254)
