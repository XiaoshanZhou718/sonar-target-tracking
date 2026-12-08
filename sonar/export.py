# -*- coding: utf-8 -*-
"""
export —— 把计算过程中的中间数组落成"训练数据包"

为什么需要
    现在一个阵算完，只留下 PNG 和 JSON；模型训练要的东西（原始 dB 图、
    显著度图、像素级标签、轨迹）算完就丢了。要凑训练集只能重跑一遍，
    而且拿不到像素级标签。本模块在计算链路里把这几样截下来存盘。

一个阵 = 一个 npz
    X          (T, A) float16   原始强度（dB；PNG 输入则是反解的相对强度）
    S          (T, A) float16   显著度（σ 单位）—— 模型主输入
    sig        (T,)   float32   每行噪声 σ，重算归一化时要用
    mask       (T, A) uint8     像素级标签 1=目标所在波束 0=背景
    truth_col  (T, N) float32   真值列号，NaN = 该帧没有这个目标
    t/c/s      (M,)             系统输出的 M 条轨迹，按 trk_ptr 切分
    trk_ptr    (M+1,) int32     第 i 条轨迹占 [ptr[i], ptr[i+1])
    trk_label  (M,)  <U..       轨迹名，与 names 里的目标对应
    names      (N,)  <U..       目标名
    meta       ()    <U..       JSON：角度步长、参数、掩膜来源、耗时

    不用 savez 的 object 数组存轨迹，是因为 object 需要 allow_pickle=True
    才能读回来，训练脚本里默认关掉它更安全；展平 + 指针是等价的。

数据集 = 一份 manifest.json
    每写一个 npz 追加一条记录（文件、形状、目标数、轨迹数、字节数），
    训练脚本只读 manifest 就能建索引，不需要遍历解压每个文件。

掩膜来源（优先级）
    labels  数据包自带 labels_阵N（仿真方按可分辨性标的，最可信）
    truth   由 truth_col 现算：以真值列为中心，沿该行取半高全宽标 1
    none    无真值（例如只有 PNG 截图），mask 全 0，只能当无标注数据用
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

MANIFEST_VERSION = 1


def _safe(name: str) -> str:
    bad = '\\/:*?"<>|'
    return "".join("_" if ch in bad else ch for ch in str(name))[:60] or "case"


def mask_from_truth(S, truth_col, max_w=2, ratio=0.55, min_sigma=3.0):
    """
    没有像素级标签时，用真值列现算一个：先把真值列对到最近的那个真实峰
    （真值来自画图坐标，与数组列可能差半列到两列），再沿该行取半高全宽标 1。

    两个保护
        · 对齐：只在 ±2 列内找峰，避免真值落在谷底时把整行都标成目标
        · 门限：峰值低于 min_sigma 说明该帧目标本来就被淹没，
          不标（与仿真方 "不可分辨就不给标签" 的口径一致，免得教模型学噪声）
    """
    T, A = S.shape
    out = np.zeros((T, A), np.uint8)
    if truth_col is None:
        return out
    for j in range(truth_col.shape[1]):
        for k in range(T):
            v = truth_col[k, j]
            if not np.isfinite(v):
                continue
            ci = int(round(v)) % A
            # 对齐到 ±2 列内的最高点
            cand = [(ci + d) % A for d in (-2, -1, 0, 1, 2)]
            cp = max(cand, key=lambda q: S[k, q])
            peak = float(S[k, cp])
            if peak < min_sigma:
                continue
            half = peak * ratio
            w = 1
            for d in range(1, max_w + 1):
                if S[k, (cp - d) % A] > half:
                    w += 1
                else:
                    break
            for d in range(1, max_w + 1):
                if S[k, (cp + d) % A] > half:
                    w += 1
                else:
                    break
            out[k, cp] = 1
            for d in range(1, w // 2 + 1):
                out[k, (cp - d) % A] = 1
                out[k, (cp + d) % A] = 1
    return out


def _flat_tracks(tracks, labels):
    """把轨迹列表展平成一维数组 + 指针，避开 object dtype。"""
    t_parts, c_parts, s_parts, ptr = [], [], [], [0]
    for tr in tracks or []:
        t = np.asarray(tr.get("t", []), dtype=np.int32)
        c = np.asarray(tr.get("c", []), dtype=np.float32)
        s = np.asarray(tr.get("s", np.zeros(len(t))), dtype=np.float32)
        n = min(len(t), len(c), len(s))
        t_parts.append(t[:n]); c_parts.append(c[:n]); s_parts.append(s[:n])
        ptr.append(ptr[-1] + n)

    def _cat(parts, dt):
        parts = [p for p in parts if len(p)]
        return np.concatenate(parts).astype(dt) if parts else np.empty(0, dt)

    names = [str(x) for x in (labels or [])]
    n_trk = len(tracks or [])
    if len(names) < n_trk:
        names += [f"T{i + 1}" for i in range(len(names), n_trk)]
    return (_cat(t_parts, np.int32), _cat(c_parts, np.float32), _cat(s_parts, np.float32),
            np.asarray(ptr, np.int32),
            np.asarray(names[:n_trk], dtype="<U32") if n_trk else np.empty(0, "<U1"))


class TrainDump:
    """
    一个实例管一整批的导出。add() 每阵调一次，close() 写 manifest。

    幂等：同一个 (数据集, 阵) 重复导出会直接覆盖，不会产生 _1 _2 副本。
    """

    def __init__(self, root, dtype="float16", compress=False, mask_source="auto"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype)
        self.compress = bool(compress)
        self.mask_source = mask_source
        self.items: list[dict] = []
        self.failed: list[dict] = []
        self._dirs: dict[str, str] = {}      # 子目录名 → 数据集 key，防同名覆盖
        self.t0 = time.time()

    def _subdir(self, dataset: str, dataset_key: str) -> Path:
        """
        子目录名 = 分组名；万一同名但其实是两份不同数据，再加 key 前 8 位区分。

        为什么必须防：一批里十几个包都叫 spectrum_terrain.npz 是常态，
        光靠 stem 当目录名，后一组的 阵1.npz 会把前一组的覆盖掉，
        manifest 里写着 40 多项，磁盘上却只剩最后 4 个文件。
        """
        base = _safe(dataset)
        key = dataset_key or dataset
        got = self._dirs.get(base)
        if got is None:
            self._dirs[base] = key
        elif got != key:
            base = f"{base}_{_safe(key)[:8]}"
            self._dirs.setdefault(base, key)
        return self.root / base

    # ---------------------------------------------------------------- 写单阵
    def add(self, *, dataset: str, case: str, X, S, sig=None, mask=None,
            truth_col=None, names=None, tracks=None, labels=None,
            angle_step=0.5, block_dur=1.0, params=None, dataset_key="",
            elapsed=0.0) -> Path | None:
        """落一个阵。任何异常都只记录不抛，导出不能拖垮主流程。"""
        try:
            sub = self._subdir(dataset, dataset_key)
            sub.mkdir(parents=True, exist_ok=True)
            fn = sub / f"{_safe(case)}.npz"

            src = "labels"
            if mask is not None and np.shape(mask) != np.shape(X):
                mask = None          # 标签与强度图对不上，宁可现算也不存错位的 mask
            if self.mask_source == "truth" and truth_col is not None:
                # 强制用真值表现算：labels_阵N 实测有 45% 的阵混进了杂波标注
                # （实测 25% 的标注像素与真值对不上），拿来训练会让模型学会"全报"
                mask = None
            if mask is None:
                mask = mask_from_truth(S, truth_col)
                src = "truth" if truth_col is not None else "none"
            mask = np.ascontiguousarray(mask.astype(np.uint8, copy=False))

            # float16 上限 65504；显著度是 σ 单位，遇到极安静的阵会飙得很高，
            # 溢出会变 inf 把整份数据毁掉，所以超量程就自动退回 float32。
            dt = self.dtype
            if dt == np.dtype(np.float16):
                mx = max(float(np.nanmax(S)) if np.size(S) else 0.0,
                         float(np.nanmax(np.abs(X))) if np.size(X) else 0.0)
                if not np.isfinite(mx) or mx > 60000:
                    dt = np.dtype(np.float32)

            t, c, s, ptr, trk_label = _flat_tracks(tracks, labels)
            meta = {
                "dataset": dataset, "case": case, "dataset_key": dataset_key,
                "angle_step": float(angle_step), "block_dur": float(block_dur),
                "shape": list(X.shape), "mask_source": src,
                "names": [str(x) for x in (names or [])],
                "params": dict(params or {}),
                "elapsed": round(float(elapsed), 3),
            }
            arrays = {  # 保持顺序稳定，方便肉眼 diff
                "X": X.astype(dt, copy=False),
                "S": S.astype(dt, copy=False),
                "sig": (np.asarray(sig, np.float32).ravel() if sig is not None
                        else np.zeros(X.shape[0], np.float32)),
                "mask": mask,
                "truth_col": (np.asarray(truth_col, np.float32) if truth_col is not None
                              else np.full((X.shape[0], 0), np.nan, np.float32)),
                "t": t, "c": c, "s": s, "trk_ptr": ptr, "trk_label": trk_label,
                "names": np.asarray([str(x) for x in (names or [])], dtype="<U32")
                if names else np.empty(0, "<U1"),
                "meta": np.array(json.dumps(meta, ensure_ascii=False)),
            }
            (np.savez_compressed if self.compress else np.savez)(fn, **arrays)

            self.items.append({
                "file": str(fn.relative_to(self.root)).replace("\\", "/"),
                "dataset": dataset, "case": case,
                "shape": list(X.shape), "angle_step": float(angle_step),
                "dtype": str(dt),
                "n_targets": int(len(names or [])),
                "n_tracks": int(len(tracks or [])),
                "mask_source": src,
                "mask_positive": int(mask.sum()),
                "bytes": fn.stat().st_size,
            })
            return fn
        except Exception as e:
            self.failed.append({"dataset": dataset, "case": case,
                                "error": f"{type(e).__name__}: {e}"})
            return None

    # ---------------------------------------------------------------- 收尾
    def close(self, params=None) -> Path:
        man = {
            "version": MANIFEST_VERSION,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "root": str(self.root),
            "dtype": str(self.dtype),
            "compressed": self.compress,
            "params": dict(params or {}),
            "n_items": len(self.items),
            "total_bytes": int(sum(i["bytes"] for i in self.items)),
            "n_failed": len(self.failed),
            "failed": self.failed,
            "items": self.items,
        }
        p = self.root / "manifest.json"
        p.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def summary(self) -> str:
        n = len(self.items)
        mb = sum(i["bytes"] for i in self.items) / 1024 ** 2
        line = f"训练数据：{n} 个阵 / {mb:.1f} MB → {self.root}"
        if self.failed:
            line += f"（{len(self.failed)} 个阵失败）"
        return line
