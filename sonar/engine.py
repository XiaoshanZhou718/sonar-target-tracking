# -*- coding: utf-8 -*-
"""
引擎层 —— 一个数据集进，一份结构化结果出。

设计要点
    · 只做计算，不打印、不弹窗、不写 Excel；进度通过回调抛给上层
    · 每个阵的结果是纯数据（可 JSON 化），界面、报告、复核都读同一份
    · 单阵失败不影响同组其他阵；异常收进 issues 而不是抛出
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import core as sc
from . import unet_guard as ug
from . import verify as verify_mod
from . import viz as sv
from .config import Params, for_png
from .review import apply_corrections, load_corrections


# ------------------------------------------------------------------ 结果模型

@dataclass
class CaseResult:
    name: str
    idx: int
    n_t: int = 0
    n_ang: int = 0
    n_linked: int = 0          # 关联出的轨迹条数
    n_auto: int = 0            # 自动剔除（伪迹）条数
    n_ghost: int = 0           # 伴生脊线剔除条数
    n_clutter: int = 0         # 宽混响脊剔除条数
    n_unet_add: int = 0        # U-Net 补回的峰（pre）
    n_unet_drop: int = 0       # U-Net 判为假轨迹剔除条数（post）
    n_manual: int = 0          # 人工删除条数
    n_final: int = 0           # 最终出图条数
    peaks_per_frame: float = 0.0
    noise_sigma: float = 0.0
    mode: str = ""
    gap_p10: float = 0.0
    png: str | None = None
    tracks: list = field(default_factory=list)     # [{t, c, quality}]
    labels: list = field(default_factory=list)
    metrics: list = field(default_factory=list)    # [{target, recall, err_px, n_frame}]
    verify: dict | None = None                     # 数量核对结果，见 sonar/verify.py
    warnings: list = field(default_factory=list)
    elapsed: float = 0.0

    # ---- 序列化 ----
    def to_dict(self) -> dict:
        return {
            "name": self.name, "idx": self.idx, "n_t": self.n_t, "n_ang": self.n_ang,
            "n_linked": self.n_linked, "n_auto": self.n_auto,
            "n_ghost": self.n_ghost, "n_clutter": self.n_clutter,
            "n_unet_add": self.n_unet_add, "n_unet_drop": self.n_unet_drop,
            "n_manual": self.n_manual, "n_final": self.n_final,
            "peaks_per_frame": round(self.peaks_per_frame, 2),
            "noise_sigma": self.noise_sigma,
            "mode": self.mode, "gap_p10": round(self.gap_p10, 2),
            "png": self.png, "tracks": self.tracks, "labels": self.labels,
            "metrics": self.metrics, "verify": self.verify, "warnings": self.warnings,
            "elapsed": round(self.elapsed, 2),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CaseResult":
        c = cls(name=d["name"], idx=d.get("idx", 0))
        for k, v in d.items():
            if hasattr(c, k):
                setattr(c, k, v)
        return c


@dataclass
class DatasetResult:
    key: str
    name: str
    root: str
    params: dict = field(default_factory=dict)
    health: dict = field(default_factory=dict)
    cases: list = field(default_factory=list)      # [CaseResult]
    issues: list = field(default_factory=list)     # [{level, text}]
    elapsed: float = 0.0
    cached: bool = False
    out_dir: str = ""
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "key": self.key, "name": self.name, "root": self.root,
            "params": self.params, "health": self.health,
            "cases": [c.to_dict() for c in self.cases],
            "issues": self.issues, "elapsed": round(self.elapsed, 2),
            "out_dir": self.out_dir, "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetResult":
        r = cls(key=d["key"], name=d["name"], root=d["root"])
        r.params = d.get("params", {})
        r.health = d.get("health", {})
        r.cases = [CaseResult.from_dict(c) for c in d.get("cases", [])]
        r.issues = d.get("issues", [])
        r.elapsed = d.get("elapsed", 0.0)
        r.out_dir = d.get("out_dir", "")
        r.error = d.get("error")
        return r

    @property
    def n_targets(self) -> int:
        return sum(len(c.metrics) for c in self.cases)

    @property
    def n_tracks(self) -> int:
        return sum(c.n_final for c in self.cases)

    def verify_summary(self) -> dict:
        """本组的数量核对汇总（无场景参考时 has_ref=False）。"""
        return verify_mod.summarize([self])

    def anomalies(self) -> list[dict]:
        """汇总本数据集的异常。报告层只负责排版，判定逻辑留在这里。"""
        out = []
        for c in self.cases:
            T = max(c.n_t, 1)
            v = c.verify
            if v:
                # 数量核对不过 —— 这是交付时最先被问到的一条
                if not v["count_ok"]:
                    level = "严重" if v["count_diff"] < 0 else "提示"
                    comp = (f"潜艇 {v['ref_sub']} / 渔船 {v.get('ref_fishing', 0)}"
                            f" / 水面舰 {v.get('ref_surface', 0)}")
                    if v.get("ref_other"):
                        comp += f" / 其他 {v['ref_other']}"
                    out.append(dict(
                        case=c.name, target="—", kind="数量不符", level=level,
                        detail=(f"参考 {v['ref_total']} 艘（{comp}），"
                                f"检出 {v['det_total']} 条，{v['verdict']}"),
                        advice="看「数量核对」表逐目标定位，或复核窗口核对轨迹"))
                if v["n_fp"]:
                    out.append(dict(
                        case=c.name, target="—", kind="虚警轨迹", level="提示",
                        detail=f"{v['n_fp']} 条轨迹对不上任何真值（覆盖率 < 30%）",
                        advice="复核窗口点掉这些轨迹，或在参数里提高宽度判据"))
                if v["sub_recall"] is not None and v["sub_recall"] < 1.0:
                    missed = [t["name"] for t in v["targets"]
                              if t["type"] == "submarine" and not t["hit"]]
                    out.append(dict(
                        case=c.name, target="、".join(missed) or "—",
                        kind="潜艇未跟住", level="严重",
                        detail=f"潜艇召回 {v['hit_sub']}/{v['ref_sub']}，"
                               f"漏掉 {len(missed)} 艘",
                        advice="与强目标同波束/交叉吞并，需提高方位分辨率或多假设跟踪"))
            for m in c.metrics:
                rec = m.get("recall")
                if rec is None:
                    continue
                if rec < 0.5:
                    kind = "交叉吞并" if rec < 0.2 and c.n_linked else "漏检"
                    out.append(dict(
                        case=c.name, target=m["target"], kind=kind, level="严重",
                        detail=f"命中率 {rec:.0%}，偏差 {_fmt_err(m.get('err_px'))}",
                        advice="与邻目标同波束/交叉，需多假设跟踪或提高方位分辨率"))
                elif rec < 0.85:
                    out.append(dict(
                        case=c.name, target=m["target"], kind="部分可分辨", level="提示",
                        detail=f"命中率 {rec:.0%}，仅部分时段可提取",
                        advice="画面上已标注为部分轨迹，报告中按实际帧数说明"))
            for i, tr in enumerate(c.tracks):
                n = len(tr.get("t", []))
                if n < 0.4 * T:
                    lab = c.labels[i] if i < len(c.labels) else f"T{i+1}"
                    out.append(dict(
                        case=c.name, target=lab, kind="碎片轨迹", level="提示",
                        detail=f"仅 {n}/{T} 帧（{n/T:.0%}），其余时段被强目标掩盖",
                        advice="保留为部分轨迹，勿当作完整航迹使用"))
            if c.n_auto and c.n_auto >= max(1, c.n_final):
                out.append(dict(
                    case=c.name, target="—", kind="剔除比例偏高", level="提示",
                    detail=f"自动剔除 {c.n_auto} 条 / 保留 {c.n_final} 条",
                    advice="建议在复核窗口检查是否误杀，或下调宽度判据"))
            if not c.metrics:
                out.append(dict(
                    case=c.name, target="—", kind="无真值未评估", level="提示",
                    detail=f"输出 {c.n_final} 条轨迹，未计算命中率",
                    advice="无真值时仅能自检连续性，结论中不得引用精度指标"))
        for it in self.issues:
            if it.get("level") == "error":
                out.append(dict(case="—", target="—", kind="数据异常", level="严重",
                                detail=it["text"], advice="修复输入后重跑"))
        return out


def _fmt_err(v) -> str:
    try:
        f = float(v)
        return "—" if f != f else f"{f:.2f}px"
    except (TypeError, ValueError):
        return "—"


# ------------------------------------------------------------------ 单阵处理

def _slim(tr: dict) -> dict:
    """轨迹转 JSON 友好格式，只留报告与复核需要的字段。

    s 是每一帧的显著度（σ），报告里不用它，但复核窗口要靠它判断
    "这条线是真的还是在噪声里漂"，所以一并留下（压到 2 位小数省体积）。
    """
    q = tr.get("quality", {}) or {}
    t = [int(x) for x in tr["t"]]
    s = tr.get("s")
    return {
        "t": t,
        "c": [round(float(x), 3) for x in tr["c"]],
        "s": [round(float(x), 2) for x in np.asarray(s, float)[:len(t)]] if s is not None else [],
        "quality": {"width_med": round(float(q.get("width_med", 0)), 2),
                    "frac_wide": round(float(q.get("frac_wide", 0)), 3),
                    "contrast": round(float(q.get("contrast", 0)), 2)},
    }


def _process_case(name: str, idx: int, X: np.ndarray, truth_col, names, p: Params,
                  corr_drop: list, out_png: Path | None, do_render: bool,
                  progress=None, ref: dict | None = None,
                  mask_px=None, dump=None, dataset: str = "", dataset_key: str = "",
                  angle_step: float = 0.5, block_dur: float = 1.0) -> CaseResult:
    t0 = time.time()
    cr = CaseResult(name=name, idx=idx, n_t=X.shape[0], n_ang=X.shape[1])

    S, R, sig = sc.saliency(X, bg_w=p.bg_w, t_smooth=p.t_smooth)
    cr.noise_sigma = float(np.median(sig))

    # 模型概率：只算一次，pre（补峰）和 post（筛轨迹）共用
    prob = None
    if p.unet_ckpt:
        try:
            prob = ug.prob_map(p.unet_ckpt, S, X, sig)
        except Exception as e:
            # 模型挂了不能连累主流程：退回纯规则，把原因记进警告
            cr.warnings.append(f"U-Net 推理失败，本次退回纯规则：{e}")

    peaks = sc.detect_peaks(S, thr=p.thr, min_sep=p.min_sep)
    if prob is not None and p.unet_mode in ("pre", "both"):
        peaks, cr.n_unet_add = ug.add_peaks(
            S, peaks, prob, thr_low=p.unet_thr_low,
            min_sep=p.min_sep, prob_thr=p.unet_thr)
    cr.peaks_per_frame = float(np.mean([len(q[0]) for q in peaks])) if peaks else 0.0

    linked = sc.link_tracks(peaks, X.shape[1], gate=p.gate,
                            max_gap=p.max_gap, min_len=p.min_len)
    cr.n_linked = len(linked)

    tracks, auto_drop = (sc.filter_tracks(linked, S, min_frac_wide=p.min_frac_wide)
                         if p.min_frac_wide > 0 else (linked, []))
    cr.n_auto = len(auto_drop)

    # 伴生脊线：旁瓣/多途造出的"平行幽灵"，不剔掉就会虚报艘数
    if p.ghost_flat > 0:
        tracks, ghost_drop = sc.suppress_ghosts(tracks, X.shape[1], flat=p.ghost_flat)
    else:
        ghost_drop = []
    cr.n_ghost = len(ghost_drop)

    # 宽混响脊：又宽又淡，不是目标
    tracks, clutter_drop = sc.filter_wide_clutter(
        tracks, max_w=p.max_width, max_con=p.max_width_con)
    cr.n_clutter = len(clutter_drop)

    # 模型判据：模型不认的轨迹当假线剔掉（放在规则剔除之后、人工修正之前，
    # 这样报告里的"自动剔除"计数仍然是规则系统的口径）
    if prob is not None and p.unet_mode in ("post", "both"):
        tracks, unet_drop = ug.filter_tracks(tracks, prob, p.unet_thr, p.unet_cov)
        cr.n_unet_drop = len(unet_drop)

    tracks, manual_drop = apply_corrections(tracks, corr_drop or [], X.shape[1])
    cr.n_manual = len(manual_drop)
    cr.n_final = len(tracks)

    labels = (sv.name_tracks(tracks, truth_col, names, X.shape[1])
              if truth_col is not None and names else [f"T{i+1}" for i in range(len(tracks))])
    cr.labels = labels
    cr.tracks = [_slim(t) for t in tracks]

    if truth_col is not None and names:
        for nm, rec, err, nfr in sc.evaluate(tracks, truth_col, names, n_ang=X.shape[1]):
            cr.metrics.append({"target": nm, "recall": round(float(rec), 4),
                               "err_px": (None if err != err else round(float(err), 3)),
                               "n_frame": int(nfr)})

    # 数量核对：拿 scenario 的"应该几艘"跟系统数出来的比
    if ref:
        try:
            cr.verify = verify_mod.verify_case(tracks, truth_col, names, ref,
                                               n_ang=X.shape[1])
        except Exception as e:
            cr.warnings.append(f"数量核对失败：{type(e).__name__}: {e}")

    # 无参考自检：轨迹覆盖率、平均显著度
    if not cr.metrics and tracks:
        cov = np.zeros(X.shape[0], bool)
        for t in tracks:
            cov[np.asarray(t["t"], int)] = True
        cr.warnings.append(f"无真值；轨迹覆盖 {cov.mean():.0%} 的帧，"
                           f"{len(tracks)} 条，平均显著度 "
                           f"{np.mean([np.mean([S[k, int(round(c)) % X.shape[1]] for k, c in zip(t['t'], t['c'])]) for t in tracks]):.1f}σ")

    mode = p.mode or sv.decide(tracks, X.shape[1])[0]
    cr.mode = mode

    if do_render and out_png is not None:
        unresolved = []
        if truth_col is not None and names:
            for u in sc.uncovered_segments(tracks, truth_col, names, n_ang=X.shape[1]):
                for a, b, cols in u["segments"]:
                    unresolved.append(dict(cols=cols, t0=a, t1=b,
                                           label=(u["name"] + " 真值"
                                                  if (a, b) == u["longest"] else None)))
        mode2, info, labels2 = sv.plot_case(name, X, S, tracks, truth_col, names,
                                            str(out_png), mode=mode, max_panels=3,
                                            unresolved=unresolved)
        cr.mode = mode2
        cr.gap_p10 = float(info.get("gap_p10", 0.0))
        if labels2:
            cr.labels = labels2
        cr.png = str(out_png)
    else:
        cr.gap_p10 = float(sc.crowding(tracks, X.shape[1])[0])

    if progress:
        progress(1.0, f"{name}：{cr.n_final} 条轨迹")

    cr.elapsed = time.time() - t0

    # 训练数据落盘放在最后：此时 tracks 已过完四道剔除和人工校正，
    # 存下来的就是"系统最终认可的东西"，不会把已剔除的伪轨迹当成标签。
    if dump is not None:
        dump.add(dataset=dataset or name, case=name, X=X, S=S, sig=sig,
                 mask=mask_px, truth_col=truth_col, names=names,
                 tracks=tracks, labels=cr.labels,
                 angle_step=angle_step, block_dur=block_dur,
                 params=p.as_dict(), dataset_key=dataset_key, elapsed=cr.elapsed)

    return cr


# ------------------------------------------------------------------ 数据集处理

def process_dataset(ds, p: Params, out_dir: Path, do_render: bool = True,
                    progress=None, dump=None) -> DatasetResult:
    """
    跑一个数据集。progress(done, total, stage, msg) 由上层决定怎么显示；
    这里只保证 stage ∈ {load, case, render, done}，不会中断。

    dump 给一个 sonar.export.TrainDump 时，额外把每个阵的 X/S/mask/轨迹
    存成训练数据包（见 sonar/export.py）。不给就完全不产生额外开销。
    """
    from . import data as data_mod

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 训练数据包里的分组名：用输出子目录名，和成图目录保持一致。
    # 不能直接用 ds.name —— 同一批里十几个包都叫 spectrum_terrain.npz 是常态，
    # 拿 stem 当目录名会让后一组的 阵1.npz 覆盖掉前一组的（batch._dir_for 已去重）。
    ds_label = out_dir.name or ds.name
    res = DatasetResult(key=ds.key(), name=ds.name, root=str(ds.root),
                        params=p.as_dict(), out_dir=str(out_dir))

    health = data_mod.inspect(ds)
    res.health = health
    res.issues = list(health.get("issues", []))
    if not health.get("ok", True):
        res.error = "；".join(i["text"] for i in health["issues"] if i["level"] == "error")
        res.elapsed = time.time() - t0
        return res

    corr = load_corrections(str(out_dir / "校正记录.json")) if (out_dir / "校正记录.json").exists() else {}
    drops = corr.get(ds.name, {})

    def tick(done, total, stage, msg):
        if progress:
            progress(done, total, stage, msg)

    # ---------- npz ----------
    if ds.spectrum is not None:
        cases, meta = sc.load_npz_dataset(str(ds.spectrum))
        truth, names = (sc.load_truth(str(ds.truth)) if ds.truth else ({}, []))
        # 像素级标签（仿真方按可分辨性标的）；没有就由真值列现算，见 export.mask_from_truth
        px_labels = sc.load_labels(str(ds.labels)) if ds.labels else {}
        idxs = sorted(cases)
        total = len(idxs) + len(ds.pngs)
        tick(0, total, "load", f"{ds.name}：{len(idxs)} 个阵，{meta['angle_step']}°/列")

        for n, i in enumerate(idxs):
            name = f"阵{i}"
            X = cases[i]
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            tick(n, total, "case", f"{name} 处理中（{X.shape[0]}×{X.shape[1]}）")
            try:
                cr = _process_case(name, i, X, truth.get(i), names, p,
                                   drops.get(name, {}).get("drop", []),
                                   out_dir / f"{name}.png", do_render,
                                   progress=lambda f, m: None, ref=ds.ref,
                                   mask_px=px_labels.get(i), dump=dump,
                                   dataset=ds_label, dataset_key=ds.key(),
                                   angle_step=meta.get("angle_step", 0.5),
                                   block_dur=meta.get("block_dur", 1.0))
                res.cases.append(cr)
                tick(n + 1, total, "render", f"{name} 完成：{cr.n_final} 条")
            except Exception as e:
                res.issues.append({"level": "error",
                                   "text": f"{name} 失败：{type(e).__name__}: {e}"})

    # ---------- png ----------
    base = len(res.cases)
    pp = for_png(p)
    for n, pg in enumerate(ds.pngs):
        name = pg.stem if ds.spectrum is None else f"{pg.stem}"
        tick(base + n, base + len(ds.pngs), "case", f"{name} 反解中")
        try:
            Xr, err, sat = sc.decode_png(str(pg))
            if np.median(err) > 40:
                res.issues.append({"level": "warn",
                                   "text": f"{name}：色表误差 {np.median(err):.0f}/441，"
                                           f"不是 jet 渲染，已跳过"})
                continue
            from scipy import ndimage
            X = ndimage.gaussian_filter(Xr, sigma=(1.0, 1.2)) * 30.0
            cr = _process_case(name if ds.spectrum is None else f"{name}(png)",
                               900 + n, X, None, [], pp,
                               drops.get(name, {}).get("drop", []),
                               out_dir / f"{name}.png", do_render,
                               mask_px=None, dump=dump,
                               dataset=ds_label, dataset_key=ds.key())
            cr.warnings.append(f"PNG 输入：色表误差 {np.median(err):.1f}，"
                               f"饱和 {sat.mean():.1%}，精度低于原始 npz")
            res.cases.append(cr)
            tick(base + n + 1, base + len(ds.pngs), "render", f"{name} 完成")
        except Exception as e:
            res.issues.append({"level": "error", "text": f"{name} 反解失败：{e}"})

    res.elapsed = time.time() - t0
    tick(1, 1, "done", f"{ds.name}：{len(res.cases)} 个阵，耗时 {res.elapsed:.1f}s")
    return res


# ------------------------------------------------------------------ 缓存

class ResultCache:
    """以 数据指纹 + 参数指纹 为键，避免重复计算（批量重跑时省最多时间）。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str, fp: str) -> Path:
        return self.root / f"{key}_{fp}.json"

    def get(self, key: str, fp: str) -> DatasetResult | None:
        p = self.path(key, fp)
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            r = DatasetResult.from_dict(d)
            if r.error:
                return None
            # 成图被人删了就不能算命中缓存，否则界面会显示"无图"
            if any(c.png and not Path(c.png).exists() for c in r.cases):
                return None
            r.cached = True
            return r
        except Exception:
            return None

    def put(self, res: DatasetResult) -> None:
        fp = Params.from_dict(res.params).fingerprint()
        try:
            self.path(res.key, fp).write_text(
                json.dumps(res.to_dict(), ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
