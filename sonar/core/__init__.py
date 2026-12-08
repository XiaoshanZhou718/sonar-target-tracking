# -*- coding: utf-8 -*-
"""
core —— 算法层：从"一张 dB 图"到"若干条轨迹"

    readers     读 npz / 反解 png
    preprocess  背景抑制 + σ 归一，得到显著度图
    detect      逐帧峰检测（含亚像素）
    track       环形关联成轨迹
    filtering   四道剔除：单列尖峰、伴生脊线、宽混响脊
    evaluate    拿真值算命中率、拥挤度、未覆盖段

这一层不碰文件、不碰界面、不写输出报告，输入 numpy 数组，输出字典和数组。
所以它可以被单独 curl 出来测试，也可以被 batch / app / ui 任意一方复用。

用法
    from sonar.core import saliency, detect_peaks, link_tracks
    # 或者保留老写法：
    from sonar import core as sc
    sc.saliency(X)
"""
from __future__ import annotations

# 读取
from .readers import decode_png, load_labels, load_npz_dataset, load_truth

# 预处理
from .preprocess import saliency

# 峰检测
from .detect import _subpixel, detect_peaks

# 轨迹关联
from .track import _circ_delta, _circ_dist, link_tracks

# 伪轨迹剔除
from .filtering import (filter_tracks, filter_wide_clutter, ridge_width,
                        suppress_ghosts, track_quality)

# 评估
from .evaluate import crowding, evaluate, uncovered_segments

__all__ = [
    # 读取
    "load_npz_dataset", "load_truth", "load_labels", "decode_png",
    # 预处理 / 检测 / 关联
    "saliency", "detect_peaks", "_subpixel", "link_tracks",
    # 环形工具（viz 也要用）
    "_circ_dist", "_circ_delta",
    # 剔除
    "filter_tracks", "suppress_ghosts", "filter_wide_clutter",
    "ridge_width", "track_quality",
    # 评估
    "evaluate", "crowding", "uncovered_segments",
]
