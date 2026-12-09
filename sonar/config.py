# -*- coding: utf-8 -*-
"""参数集与预设：一处定义，CLI / 批处理 / 界面共用同一份。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields

# 算法或核对口径的版本号。改了 sonar/core / sonar/viz / sonar/verify 里任何
# 影响结果的逻辑，就把这个数 +1 —— 旧缓存会自动失效，不会被当成"已算过"复用。
CACHE_VERSION = 4


@dataclass
class Params:
    """算法参数。改这里的默认值会影响所有入口。"""
    thr: float = 6.0            # 检测阈值（σ）
    min_sep: int = 3            # 峰间最小间隔（列）
    bg_w: int = 81              # 背景估计窗口（列，中值滤波）
    t_smooth: int = 5           # 时间积分帧数
    gate: float = 5.0           # 单帧最大位移（列）
    max_gap: int = 12           # 允许连续断帧数
    min_len: int = 40           # 轨迹最短帧数
    min_frac_wide: float = 0.6  # 伪迹剔除：宽>=2列的帧占比下限，0=关闭
    ghost_flat: float = 1.2     # 伴生脊线剔除：与强轨迹间距的标准差上限（列），0=关闭
    max_width: float = 8.0      # 宽混响脊剔除：宽度上限（列），0=关闭
    max_width_con: float = 20.0  # 宽混响脊剔除：仅当对比度在 (0, 此值] 才剔
    mode: str | None = None     # 强制画法 wide/rail/facet，None=自动

    # ---- U-Net 模型判据（unet_ckpt 为空 = 不启用，结果与纯规则完全一致）----
    # 默认值就是 44 阵实测定下来的工作点：数量对 34/44 → 38/44，像素 acc 0.912 → 0.954
    unet_ckpt: str = ""         # 权重路径，如 models/best_unet.pt
    unet_mode: str = "both"     # pre=补漏检 / post=压多报 / both=两者都做
    unet_thr: float = 0.8       # 概率阈值：判"这块像素像目标"（0.5 太松，虚警压不住）
    unet_cov: float = 0.6       # post 用：轨迹命中帧占比下限
    unet_thr_low: float = 4.0   # pre 用：在模型确信处重新检测的低阈值（σ）

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in valid})

    def copy(self, **kw) -> "Params":
        d = self.as_dict()
        d.update(kw)
        return Params.from_dict(d)

    def fingerprint(self) -> str:
        """参数指纹：影响轨迹结果的字段 + 逻辑版本，用于缓存失效判断。"""
        d = self.as_dict()
        d.pop("mode", None)
        # 没挂模型时，这几个字段对结果毫无影响 —— 剔掉，免得让旧缓存白白失效
        if not d.get("unet_ckpt"):
            for k in ("unet_ckpt", "unet_mode", "unet_thr", "unet_cov", "unet_thr_low"):
                d.pop(k, None)
        d["_logic"] = CACHE_VERSION
        raw = json.dumps(d, sort_keys=True)
        return hashlib.md5(raw.encode()).hexdigest()[:8]

    def label(self) -> str:
        """一句话描述主要参数，写进报告和界面。"""
        base = (f"thr={self.thr}σ · 背景窗 {self.bg_w} · 平滑 {self.t_smooth} 帧 · "
                f"门限 {self.gate:g} · 最短 {self.min_len} 帧 · 宽度判据 {self.min_frac_wide} · "
                f"伴生剔除 {self.ghost_flat:g}")
        if self.unet_ckpt:
            base += f" · U-Net {self.unet_mode}（p≥{self.unet_thr:g}）"
        return base


# 预设：界面下拉框直接读这里；键是界面显示名
PRESETS: dict[str, dict] = {
    "标准（默认）": {},
    # 弱目标优先：放宽检出，同时关掉两道"剔除"闸，宁可多报也别漏
    "高灵敏（弱目标优先）": dict(thr=4.5, min_len=30, min_frac_wide=0.5, max_gap=16,
                        ghost_flat=0, max_width=0),
    # 宁缺勿滥：抬高阈值与最短长度，两道剔除闸都开
    "低误报（宁缺勿滥）": dict(thr=8.0, min_len=60, min_frac_wide=0.7,
                       ghost_flat=1.2, max_width=8, max_width_con=20),
    # 碎片多：目标频繁被遮挡、轨迹被切碎的场景
    "短时目标（碎片多）": dict(thr=5.5, min_len=18, max_gap=20),
}

# PNG 截图专用：只有 8 bit，量化台阶会造假脊线，阈值与最短长度都要抬高
PNG_SCALE = dict(thr=1.5, min_len=1.5)


def preset_params(name: str) -> Params:
    return Params.from_dict(PRESETS.get(name, {}))


def for_png(p: Params) -> Params:
    """把参数换算成适合 PNG 反解图的版本。"""
    return p.copy(thr=p.thr * PNG_SCALE["thr"],
                  min_len=max(1, int(p.min_len * PNG_SCALE["min_len"])))
