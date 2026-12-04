# -*- coding: utf-8 -*-
"""
接入层 —— 把"用户丢进来的文件夹"变成结构化的数据集列表。

职责边界
    1. 发现：递归找出所有 npz / png，按所在目录成组
    2. 配对：靠 npz 里的键名判断角色（spectrum / truth / labels），不依赖文件名
    3. 体检：读之前先查形状、量程、坏列、NaN，把问题在跑之前暴露出来
    4. 缓存键：文件内容指纹 + 算法参数指纹，决定能不能跳过重算
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 输出目录/中间产物要排除，否则会把上次的成图当成输入。
# 只匹配"明确的"输出目录名：用 ^ 锚定开头，避免把用户自己的
# 「_20261119数据」「结果汇总」这类正常目录误判掉。
_SKIP_DIR = re.compile(r"^(输出|分析输出|output|results?|_cache|\.cache|\.sonar_cache)", re.I)
_SKIP_PNG = re.compile(r"(分析|对比|原理|总览|轨迹|标签|渲染|示例|缩略)", re.I)
# 数据包自带的"阵N.png / 阵N_mask.png"是生成方画的预览图，
# 有 npz 时它们不是输入，混进来会被当成待反解的截图。
_ARRAY_PNG = re.compile(r"^阵\d+(_mask|_label)?$", re.I)
SCENARIO_NAME = "scenario.json"
_ROLE_KEYS = {
    "spectrum": re.compile(r"^spectrum_阵\d+$"),
    "truth": re.compile(r"^(png_col|bearing_math)_阵\d+$"),
    "labels": re.compile(r"^labels_阵\d+$"),
}


@dataclass
class Dataset:
    """一组可独立处理的输入（通常是一个目录下的 spectrum + truth + labels）。"""
    root: Path
    spectrum: Path | None = None
    truth: Path | None = None
    labels: Path | None = None
    scenario: Path | None = None      # 仿真场景文件，提供"应该有几艘"的参考答案
    pngs: list[Path] = field(default_factory=list)
    ref: dict | None = None           # 由 scenario 折算，见 verify.scene_ref

    @property
    def name(self) -> str:
        return self.spectrum.stem if self.spectrum else (self.pngs[0].stem if self.pngs else self.root.name)

    @property
    def kind(self) -> str:
        if self.spectrum and self.pngs:
            return "mixed"
        return "npz" if self.spectrum else "png"

    def key(self) -> str:
        """稳定标识：路径 + 各文件 (大小, mtime)，换机器/改名都会变，符合预期。"""
        parts = [str(self.root.resolve())]
        for p in [self.spectrum, self.truth, self.labels, self.scenario, *self.pngs]:
            if p and p.exists():
                st = p.stat()
                parts.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
        return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def describe(self) -> str:
        bits = []
        if self.spectrum:
            bits.append("强度")
        if self.truth:
            bits.append("真值")
        if self.labels:
            bits.append("标签")
        if self.scenario:
            bits.append("场景")
        if self.pngs:
            bits.append(f"{len(self.pngs)}图")
        return "+".join(bits)


def _npz_role(path: Path) -> set[str]:
    """只读 npz 目录（惰性加载，不读数组本体），判断它能提供哪些角色。"""
    try:
        with np.load(path, allow_pickle=False) as d:
            keys = list(d.files)
    except Exception:
        return set()
    roles = set()
    for role, pat in _ROLE_KEYS.items():
        if any(pat.match(k) for k in keys):
            roles.add(role)
    return roles


def discover(roots, recursive: bool = True) -> tuple[list[Dataset], list[str]]:
    """
    扫描输入（文件或文件夹），返回 (数据集列表, 告警列表)。
    一个目录 = 一个数据集；同目录同角色的多个 npz 取文件名最"正式"的那个。
    """
    roots = [Path(r) for r in (roots if isinstance(roots, (list, tuple)) else [roots])]
    dirs: dict[Path, list[Path]] = {}
    warnings: list[str] = []
    single_pngs: list[Path] = []

    for r in roots:
        if not r.exists():
            warnings.append(f"路径不存在：{r}")
            continue
        if r.is_file():
            if r.suffix.lower() == ".npz":
                # 单文件输入时，同目录的"真值/标签"要一起带上，
                # 否则只给一个 spectrum.npz 就会算不出命中率。
                roles = _npz_role(r)
                files = [r]
                if "spectrum" in roles:
                    for q in sorted(r.parent.glob("*.npz")):
                        if q.resolve() != r.resolve() and (_npz_role(q) & {"truth", "labels"}):
                            files.append(q)
                dirs.setdefault(r.parent, []).extend(files)
            elif r.suffix.lower() in (".png", ".jpg", ".jpeg"):
                single_pngs.append(r)
            continue
        it = r.rglob("*") if recursive else r.glob("*")
        for p in it:
            try:
                mid = p.relative_to(r).parts[:-1]
            except ValueError:
                mid = ()
            if any(_SKIP_DIR.match(part) for part in mid):
                continue
            if p.suffix.lower() == ".npz":
                dirs.setdefault(p.parent, []).append(p)
            elif p.suffix.lower() in (".png", ".jpg", ".jpeg") and not _SKIP_PNG.search(p.name):
                single_pngs.append(p)

    out: list[Dataset] = []
    for d, files in sorted(dirs.items()):
        by_role: dict[str, list[Path]] = {}
        for f in sorted(files):
            for role in _npz_role(f) or {"spectrum"}:
                by_role.setdefault(role, []).append(f)
        spectrum = _pick(by_role.get("spectrum", []))
        if spectrum is None:
            warnings.append(f"{d}：找到 npz 但里面没有 spectrum_阵N，已跳过")
            continue
        ds = Dataset(root=d, spectrum=spectrum,
                     truth=_pick(by_role.get("truth", [])),
                     labels=_pick(by_role.get("labels", [])))
        scn = d / SCENARIO_NAME
        if scn.exists():
            ds.scenario = scn
            try:
                from . import verify as verify_mod
                ds.ref = verify_mod.scene_ref(verify_mod.load_scenario(scn))
            except Exception:
                ds.ref = None
        # 同目录的截图也归到这一组（PNG 作为补充输入）
        ds.pngs = [p for p in single_pngs if p.parent == d]
        if ds.spectrum is not None:
            # 有原始强度时，数据包自带的"阵N.png"只是预览图，不能当输入
            ds.pngs = [p for p in ds.pngs if not _ARRAY_PNG.match(p.stem)]
        single_pngs = [p for p in single_pngs if p.parent != d]
        out.append(ds)

    # 剩下的截图单独成组，每个一张（它们互不相关，混在一起会串味）
    for p in single_pngs:
        out.append(Dataset(root=p.parent, pngs=[p]))

    return out, warnings


def _pick(cands: list[Path]) -> Path | None:
    """同名角色有多个时，优先文件名更"标准"的（含 terrain / truth / label）。"""
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    def score(p: Path) -> tuple:
        n = p.name.lower()
        return (0 if any(w in n for w in ("terrain", "truth", "label")) else 1, len(n))
    return sorted(cands, key=score)[0]


# ------------------------------------------------------------------ 体检

def inspect(ds: Dataset) -> dict:
    """
    跑之前先看数据。返回
        {"ok": bool, "issues": [{"level","text"}], "cases": {阵号: {...}}, "meta": {...}}
    level: "error" 会中止该数据集；"warn" 只提示。
    """
    res = {"ok": True, "issues": [], "cases": {}, "meta": {}}

    def bad(text):
        res["issues"].append({"level": "error", "text": text})
        res["ok"] = False

    def warn(text):
        res["issues"].append({"level": "warn", "text": text})

    if ds.spectrum is None:
        if ds.pngs:
            warn("只有截图输入：将按 jet 色表反解，精度低于原始 npz")
            return res
        bad("没有可用的强度数据")
        return res

    try:
        with np.load(ds.spectrum, allow_pickle=False) as d:
            keys = [k for k in d.files if re.match(r"^spectrum_阵\d+$", k)]
            meta = {"angle_step": float(d["angle_step"]) if "angle_step" in d.files else 0.5,
                    "block_dur": float(d["block_dur"]) if "block_dur" in d.files else 1.0}
            if not keys:
                bad(f"{ds.spectrum.name} 里没有 spectrum_阵N 数组")
                return res
            shapes = set()
            for k in sorted(keys):
                X = np.asarray(d[k])
                idx = int(re.search(r"阵(\d+)", k).group(1))
                info = {"shape": tuple(X.shape), "dtype": str(X.dtype)}
                n_bad = int((~np.isfinite(X)).sum())
                if n_bad:
                    warn(f"阵{idx} 有 {n_bad} 个 NaN/Inf，将按 0 处理")
                if X.ndim != 2:
                    bad(f"阵{idx} 维度是 {X.ndim}，应为 2（时间×方位）")
                    continue
                med = float(np.median(X[np.isfinite(X)])) if np.isfinite(X).any() else 0.0
                p1, p99 = (float(np.percentile(X[np.isfinite(X)], q)) for q in (1, 99))
                info.update(median_db=round(med, 2), p1=round(p1, 2), p99=round(p99, 2))
                # 判断量纲：dB 值通常跨负数；0~1 是归一化后的；全为正且跨度大的是线性幅度
                if p1 >= -0.05 and p99 <= 1.6:
                    warn(f"阵{idx} 取值范围 {p1:.2f}~{p99:.2f}，是归一化数据而非 dB；"
                         f"若来自原始幅度，σ 归一会失真")
                elif p1 >= 0 and p99 > 20:
                    warn(f"阵{idx} 全为正值且跨度到 {p99:.0f}，像是线性幅度；"
                         f"建议先取 20lg 再处理")
                # 坏列：整列几乎没有起伏（死阵元/量化台阶）
                col_std = np.nanstd(X, axis=0)
                dead = float(np.mean(col_std < 1e-9))
                if dead > 0.02:
                    warn(f"阵{idx} 有 {dead:.0%} 的列几乎无起伏（疑似死阵元或量化）")
                shapes.add(tuple(X.shape))
                res["cases"][idx] = info
            if len(shapes) > 1:
                warn(f"各阵形状不一致：{sorted(shapes)}")
            res["meta"] = meta
    except Exception as e:
        bad(f"读取 {ds.spectrum.name} 失败：{type(e).__name__}: {e}")
        return res

    if ds.truth:
        try:
            with np.load(ds.truth, allow_pickle=False) as d:
                tkeys = [k for k in d.files if re.match(r"^png_col_阵\d+$", k)]
                n_t = d["names"].shape[0] if "names" in d.files else 0
                res["meta"]["n_targets"] = n_t
                for k in tkeys:
                    idx = int(re.search(r"阵(\d+)", k).group(1))
                    arr = np.asarray(d[k])
                    if idx in res["cases"] and arr.shape[0] != res["cases"][idx]["shape"][0]:
                        bad(f"真值 {k} 有 {arr.shape[0]} 帧，与强度图 {res['cases'][idx]['shape'][0]} 帧不一致")
                missing = set(res["cases"]) - {int(re.search(r"阵(\d+)", k).group(1)) for k in tkeys}
                if missing:
                    warn(f"阵 {sorted(missing)} 没有真值，这些阵只出自检结果、不算命中率")
        except Exception as e:
            warn(f"真值文件读不了（将按无真值处理）：{type(e).__name__}: {e}")
    else:
        warn("没有真值文件：不计算命中率，只做无参考自检")

    # 有场景文件时，把"应该有几艘"写进体检结果，报告层直接引用
    if ds.ref:
        res["meta"]["ref_total"] = ds.ref["total"]
        res["meta"]["ref_sub"] = ds.ref["n_sub"]
        res["meta"]["ref_ship"] = ds.ref["n_ship"]
        res["meta"]["ref_by_type"] = ds.ref["by_type"]
        n_t = res["meta"].get("n_targets")
        if n_t and n_t != ds.ref["total"]:
            warn(f"场景文件有 {ds.ref['total']} 个目标，真值文件却有 {n_t} 列，"
                 f"数量核对按场景文件为准")
        if not ds.truth:
            warn(f"有场景文件（{ds.ref['total']} 艘）但没有目标真值，只能核对数量、无法定位")

    return res
