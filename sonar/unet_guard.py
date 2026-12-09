# -*- coding: utf-8 -*-
"""
U-Net 接入层 —— 把分割概率当成主流程的一道"模型判据"。

两种用法（可单独用，也可同时用）

    pre  补漏检
        规则检测在固定阈值 6σ 上工作，弱目标压根过不了线，后面再怎么处理也救
        不回来。模型看的是"这一片像素长得像不像目标轨迹"，不看绝对强度，所以
        在模型确信的位置把阈值降下来再检一遍，把规则漏掉的弱峰补进去。
        只增不减：原有峰一个不动，模型只负责"加"。

    post 压多报
        一条轨迹逐帧采样，看有多少帧落在模型认为"有目标"的区域里。覆盖率太低
        说明这条线模型不认识——多半是杂波拼出来的假轨迹，剔掉。
        只减不增：原有轨迹要么留、要么删，不新建。

为什么不用"模型直接出轨迹"
    mask 是像素级的，两条轨迹交叉时连成一片，还得再写一套连通域+关联；而现有
    的 link_tracks 已经处理了断帧、门限、交叉，成熟得多。模型只做它擅长的那一
    件事（判断某块像素像不像目标），把"成线"留给规则，是这里最省事的组合。

代价
    每个阵多一次整图前向（CPU 上约 0.6~1.2 s）。模型按权重路径缓存在进程内，
    并行跑批时每个子进程各加载一份，不重复读盘。
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .unet_input import build_input

PAD = 32                      # resnet 骨干下采样 5 次，输入边长必须能被 32 整除

_CACHE: dict[str, tuple] = {}
_LOCK = threading.Lock()


def _load(ckpt) -> tuple:
    """按权重路径缓存模型。同一进程里多个阵共用一份，避免反复读 55 MB。"""
    key = str(Path(ckpt).resolve())
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
        import torch
        import segmentation_models_pytorch as smp

        if not Path(key).exists():
            raise FileNotFoundError(f"权重不存在：{key}")
        ck = torch.load(key, map_location="cpu", weights_only=False)
        ch = ck.get("channels", "s")
        model = smp.Unet(encoder_name="resnet18", encoder_weights=None,
                         in_channels=len(str(ch).split(",")), classes=1,
                         activation=None)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        _CACHE[key] = (model, str(ch))
        return _CACHE[key]


def prob_map(ckpt, S, X, sig) -> np.ndarray:
    """整图推理 → (T, A) 的目标概率，0~1。补边到 32 的倍数，前向完裁回原尺寸。"""
    import torch

    model, ch = _load(ckpt)
    x = build_input(S, X, sig, ch)
    t, a = x.shape[1], x.shape[2]
    pt, pa = (-t) % PAD, (-a) % PAD
    if pt or pa:
        x = np.pad(x, ((0, 0), (0, pt), (0, pa)), mode="edge")
    with torch.no_grad():
        logit = model(torch.from_numpy(x[None]))
        prob = torch.sigmoid(logit)[0, 0, :t, :a].numpy()
    return prob.astype(np.float32)


# ------------------------------------------------------------------ 峰级：补漏检

def _prob_at(prob_row: np.ndarray, col: float) -> float:
    """
    取该列 ±1 的最大概率。

    脊线本身 2 列宽，模型边界也可能差一列；只看单点会因为半像素偏移把真目标
    判成背景，±1 取最大是最省事的容错。
    """
    A = prob_row.shape[0]
    c0 = int(round(col)) % A
    return float(max(prob_row[(c0 + d) % A] for d in (-1, 0, 1)))


def add_peaks(S, peaks, prob, thr_low: float, min_sep: int, prob_thr: float):
    """
    在模型确信的位置用低阈值再检一遍，把规则漏掉的弱峰补进来。

    返回 (peaks, n_added)。原有峰顺序与内容都不变，新增的按列插入排序。
    """
    from .core.detect import detect_peaks

    low = detect_peaks(S, thr=thr_low, min_sep=min_sep)
    A = S.shape[1]
    out = []
    n_added = 0

    for k, (cols, scores) in enumerate(peaks):
        cand_c = list(cols)
        cand_s = list(scores)
        added_here = 0

        for c, s in zip(*low[k]):
            if _prob_at(prob[k], c) < prob_thr:
                continue                      # 模型也不认，多半是杂波
            if cand_c:
                d = np.abs(((np.asarray(cand_c) - c + A / 2) % A) - A / 2)
                if d.min() < min_sep:
                    continue                  # 旁边已经有一个峰了，别重复
            cand_c.append(float(c))
            cand_s.append(float(s))
            added_here += 1
            n_added += 1

        if added_here:
            order = np.argsort(cand_c)
            out.append((np.asarray(cand_c)[order], np.asarray(cand_s)[order]))
        else:
            out.append((cols, scores))
    return out, n_added


# ------------------------------------------------------------------ 轨迹级：压多报

def track_coverage(tr: dict, prob: np.ndarray, thr: float) -> tuple[float, float]:
    """
    一条轨迹的"模型认可度"：(命中帧占比, 平均概率)。

    逐帧取轨迹所在列 ±1 的最大概率，超过 thr 记一帧命中。
    """
    t = np.asarray(tr["t"], dtype=int)
    c = np.round(np.asarray(tr["c"], dtype=float)).astype(int)
    A = prob.shape[1]
    c = c % A
    t = np.clip(t, 0, prob.shape[0] - 1)

    vals = np.maximum.reduce([prob[t, (c + d) % A] for d in (-1, 0, 1)])
    hit = float((vals >= thr).mean())
    return hit, float(vals.mean())


def filter_tracks(tracks, prob, thr: float, cov: float):
    """
    丢掉模型认可度不足的轨迹。返回 (保留, 丢弃)。

    cov 是命中帧占比的门槛。给 0.5 的意思是"这条线一半以上的帧模型都认"，
    太松等于没过滤，太紧会把被遮挡的碎片轨迹误杀。
    """
    keep, drop = [], []
    for tr in tracks:
        hit, _ = track_coverage(tr, prob, thr)
        (keep if hit >= cov else drop).append(tr)
    return keep, drop
