# -*- coding: utf-8 -*-
"""
viz —— 渲染层

    render.plot_case   画三栏（重叠时四栏）图
    render.decide      按拥挤度选画法
    render.name_tracks 给轨迹配目标名

入口层统一这样用
    from sonar import viz as sv
    sv.plot_case(...)
"""
from __future__ import annotations

from .render import (COLORS, MODE_CN, MODE_CN_3, decide, name_tracks, plot_case,
                     theta_of_col)

__all__ = ["plot_case", "decide", "name_tracks", "theta_of_col",
           "COLORS", "MODE_CN", "MODE_CN_3"]
