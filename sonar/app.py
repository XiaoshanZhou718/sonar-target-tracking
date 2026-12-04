# -*- coding: utf-8 -*-
"""
app —— 声呐弱目标轨迹提取：单批入口，跑完出图 + 出报告 + 可人工复核

用法（在项目根目录执行）
    python -m sonar.app 数据.npz                 # 直接出图出报告
    python -m sonar.app 数据.npz --review        # 先出图，再逐阵人工复核
    python -m sonar.app 某文件夹                  # 文件夹里的 npz / png 全跑
    python -m sonar.app 截图.png                  # 同事发来的 jet 热图，反解后同样处理
    python -m sonar.app 数据.npz --review-only   # 只做人工复核，不重算

产物（默认在 输出_<文件名>/ 下）
    阵1.png / 阵2.png ...        三栏图：原始强度 → 显著度 → 轨迹
    report.csv                   每个目标的命中率、偏差、画法
    校正记录.json                 人工删除过的轨迹，下次自动套用

参数都有默认值，一般不用动。--help 看全部。
"""
from __future__ import annotations

import argparse
import csv
import glob
import logging
import os
import re
import sys

# 人工复核要弹交互窗口，而 viz 默认把后端切成 Agg（批处理要无界面）。
# 这件事必须赶在 import viz 之前决定，导入后再改就晚了。
if any(a.split("=")[0] in ("--review", "--review-only") for a in sys.argv[1:]):
    os.environ.setdefault("SONAR_INTERACTIVE", "1")

# SimHei 没有 bold 字重，matplotlib 每次都会刷一行 findfont 警告；
# 画面已经回退到常规字重，不影响出图，这里只把日志静音。
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import numpy as np

from . import core as sc
from . import viz as sv
from .review import (apply_corrections, load_corrections, save_corrections,
                          TrackReviewer)

DEFAULTS = dict(thr=6.0, min_sep=3, bg_w=81, t_smooth=5,
                gate=5.0, max_gap=12, min_len=40, min_frac_wide=0.6)


# ------------------------------------------------------------------ 输入收集

def collect(path):
    """把输入拆成 (npz, 真值npz, 标签npz, png 列表)"""
    if os.path.isdir(path):
        ds = os.path.join(path, "spectrum_terrain.npz")
        tp = os.path.join(path, "bearing_truth.npz")
        lp = os.path.join(path, "mask_labels.npz")
        pngs = [p for p in sorted(glob.glob(os.path.join(path, "*.png")))
                if not re.search(r"(分析|对比|原理|总览|轨迹|标签|渲染)", os.path.basename(p))]
        return (ds if os.path.exists(ds) else None,
                tp if os.path.exists(tp) else None,
                lp if os.path.exists(lp) else None,
                pngs)
    low = path.lower()
    if low.endswith(".npz"):
        d = os.path.dirname(os.path.abspath(path))
        tp = os.path.join(d, "bearing_truth.npz")
        lp = os.path.join(d, "mask_labels.npz")
        return (path,
                tp if os.path.exists(tp) and os.path.abspath(tp) != os.path.abspath(path) else None,
                lp if os.path.exists(lp) else None, [])
    if low.endswith((".png", ".jpg", ".jpeg")):
        return None, None, None, [path]
    raise SystemExit(f"不认识的输入：{path}（要给 .npz、.png 或文件夹）")


# ------------------------------------------------------------------ 单阵处理

def run_case(name, X, S, sig, truth_col, names, args, corr, npz_key):
    """跑完一阵：检出 → 关联 → 自动剔除 → 套用人工校正；返回 (tracks, 统计)"""
    peaks = sc.detect_peaks(S, thr=args.thr, min_sep=args.min_sep)
    linked = sc.link_tracks(peaks, X.shape[1], gate=args.gate,
                            max_gap=args.max_gap, min_len=args.min_len)
    tracks, auto_drop = sc.filter_tracks(linked, S, min_frac_wide=args.min_frac_wide)

    # 与 sonar 包保持同一套剔除顺序，否则复核窗口里的轨迹条数会和界面不一致
    from sonar.config import Params
    _p = Params(thr=args.thr, min_sep=args.min_sep, gate=args.gate,
                max_gap=args.max_gap, min_len=args.min_len,
                min_frac_wide=args.min_frac_wide)
    tracks, ghost_drop = sc.suppress_ghosts(tracks, X.shape[1], flat=_p.ghost_flat)
    tracks, clutter_drop = sc.filter_wide_clutter(
        tracks, max_w=_p.max_width, max_con=_p.max_width_con)

    drop_sigs = corr.get(npz_key, {}).get(name, {}).get("drop", [])
    tracks, manual_drop = apply_corrections(tracks, drop_sigs, X.shape[1])

    stats = dict(n_linked=len(linked), n_auto=len(auto_drop) + len(ghost_drop) + len(clutter_drop),
                 n_manual=len(manual_drop),
                 n_final=len(tracks), peaks_per_frame=float(np.mean([len(p[0]) for p in peaks])))
    return tracks, stats, auto_drop + ghost_drop + clutter_drop


def build_unresolved(tracks, truth_col, names, n_ang):
    """转成 viz.plot_case 需要的格式"""
    out = []
    for u in sc.uncovered_segments(tracks, truth_col, names, n_ang=n_ang):
        for a, b, cols in u["segments"]:
            out.append(dict(cols=cols, t0=a, t1=b,
                            label=(u["name"] + " 真值"
                                   if (a, b) == u["longest"] else None)))
    return out


def render(name, X, S, tracks, truth_col, names, out_png, args, unresolved=None):
    mode, info = sv.decide(tracks, X.shape[1])
    if args.mode:
        mode = args.mode
    mode, info, labels = sv.plot_case(name, X, S, tracks, truth_col, names, out_png,
                                      mode=mode, max_panels=3, unresolved=unresolved)
    return mode, info, labels


# ------------------------------------------------------------------ 主流程

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="声呐弱目标轨迹提取：背景抑制 + σ归一 + 脊线宽度剔除伪轨迹 + 可人工复核",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="npz 文件 / png 截图 / 文件夹")
    ap.add_argument("--out", default=None, help="输出目录（默认 输出_<输入名>）")
    ap.add_argument("--review", action="store_true", help="出图后逐阵弹出人工复核窗口")
    ap.add_argument("--review-only", action="store_true", help="只做人工复核（复用已有轨迹与校正）")
    ap.add_argument("--mode", default=None, choices=["wide", "rail", "facet"], help="强制画法")
    ap.add_argument("--thr", type=float, default=DEFAULTS["thr"], help="检测阈值（σ）")
    ap.add_argument("--min_sep", type=int, default=DEFAULTS["min_sep"], help="峰间最小间隔（列）")
    ap.add_argument("--bg_w", type=int, default=DEFAULTS["bg_w"], help="背景估计窗口（列）")
    ap.add_argument("--t_smooth", type=int, default=DEFAULTS["t_smooth"], help="时间积分帧数")
    ap.add_argument("--gate", type=float, default=DEFAULTS["gate"], help="单帧最大位移（列）")
    ap.add_argument("--max_gap", type=int, default=DEFAULTS["max_gap"], help="允许连续断帧数")
    ap.add_argument("--min_len", type=int, default=DEFAULTS["min_len"], help="轨迹最短帧数")
    ap.add_argument("--min_frac_wide", type=float, default=DEFAULTS["min_frac_wide"],
                    help="伪轨迹剔除：脊线宽≥2列帧占比下限，0=关闭")
    args = ap.parse_args(argv)

    ds, truth_p, label_p, pngs = collect(args.input)
    if args.out:
        out_dir = args.out
    else:
        ap_ = os.path.abspath(args.input)
        if os.path.isdir(ap_):
            out_dir = os.path.join(ap_, "输出")
        else:
            stem = os.path.splitext(os.path.basename(ap_))[0] or "结果"
            out_dir = os.path.join(os.path.dirname(ap_), f"输出_{stem}")
    os.makedirs(out_dir, exist_ok=True)
    corr_path = os.path.join(out_dir, "校正记录.json")
    npz_key = os.path.basename(ds) if ds else os.path.basename(args.input)

    print(f"输入：{os.path.abspath(args.input)}")
    print(f"输出：{os.path.abspath(out_dir)}\n")

    rows = []

    # ---------------- npz 分支 ----------------
    if ds:
        cases, meta = sc.load_npz_dataset(ds)
        truth, names = (sc.load_truth(truth_p) if truth_p else ({}, []))
        corr = load_corrections(corr_path)

        for i in sorted(cases):
            name = f"阵{i}"
            X = cases[i]
            print(f"[{name}] {X.shape[0]}×{X.shape[1]}  "
                  f"步进 {meta['angle_step']}°/列  {meta['block_dur']}s/帧")
            S, R, sig = sc.saliency(X, bg_w=args.bg_w, t_smooth=args.t_smooth)
            tracks, stats, _ = run_case(name, X, S, sig, truth.get(i), names, args, corr, npz_key)
            print(f"  噪声 σ≈{np.median(sig):.4f} dB   峰/帧 {stats['peaks_per_frame']:.1f}   "
                  f"轨迹 {stats['n_linked']} → 自动剔除 {stats['n_auto']} → "
                  f"人工删除 {stats['n_manual']} → 出图 {stats['n_final']} 条")

            if args.review or args.review_only:
                labels = sv.name_tracks(tracks, truth.get(i), names, X.shape[1]) \
                    if truth.get(i) is not None else [f"T{k+1}" for k in range(len(tracks))]
                rv = TrackReviewer(name, X, S, tracks, labels, corr_path=corr_path,
                                   case_key=name, npz_key=npz_key)
                removed = rv.show()
                if removed:
                    print(f"  人工删除 {len(removed)} 条，已写入 {corr_path}")
                    corr = load_corrections(corr_path)
                    drop_sigs = corr.get(npz_key, {}).get(name, {}).get("drop", [])
                    tracks, _ = apply_corrections(tracks, drop_sigs, X.shape[1])
                    stats["n_final"] = len(tracks)

            unresolved = build_unresolved(tracks, truth.get(i), names, X.shape[1])
            out_png = os.path.join(out_dir, f"{name}.png")
            mode, info, labels = render(name, X, S, tracks, truth.get(i), names,
                                        out_png, args, unresolved)
            print(f"  画法 {mode}（{sv.MODE_CN_3[mode]}）  间距 p10={info['gap_p10']:.1f}px  → {out_png}")

            if truth.get(i) is not None:
                for nm, rec, err, T in sc.evaluate(tracks, truth[i], names, n_ang=X.shape[1]):
                    rows.append(dict(case=name, target=nm, recall=f"{rec:.3f}",
                                     median_err_px=(f"{err:.2f}" if err == err else "nan"),
                                     mode=mode, gap_p10=f"{info['gap_p10']:.1f}",
                                     n_track=len(tracks), n_auto_removed=stats["n_auto"],
                                     n_manual_removed=stats["n_manual"]))
                    flag = "" if rec > 0.9 else "   ← 该目标多数帧无回波或与邻目标同波束"
                    print(f"    {nm:<6} 命中 {rec:6.1%}  偏差 {err:5.2f}px{flag}")
            else:
                rows.append(dict(case=name, target="(无真值)", recall="", median_err_px="",
                                 mode=mode, gap_p10=f"{info['gap_p10']:.1f}",
                                 n_track=len(tracks), n_auto_removed=stats["n_auto"],
                                 n_manual_removed=stats["n_manual"]))
            print()

    # ---------------- png 分支 ----------------
    for p in pngs or []:
        Xr, err, sat = sc.decode_png(p)
        name = os.path.splitext(os.path.basename(p))[0]
        if np.median(err) > 40:
            print(f"[{name}] 跳过：色表误差 {np.median(err):.0f}/441，这张图不是 jet 渲染")
            continue
        print(f"[{name}] PNG 反解 {Xr.shape[0]}×{Xr.shape[1]}，色表误差 {np.median(err):.1f}，"
              f"饱和像素 {sat.mean():.1%}")
        from scipy import ndimage
        X = ndimage.gaussian_filter(Xr, sigma=(1.0, 1.2)) * 30.0
        S, R, sig = sc.saliency(X, bg_w=args.bg_w, t_smooth=args.t_smooth)
        # PNG 只有 256 级：量化台阶会造假脊线，阈值与最短长度都抬高
        a = argparse.Namespace(**vars(args))
        a.thr = args.thr * 1.5
        a.min_len = int(args.min_len * 1.5)
        tracks, stats, _ = run_case(name, X, S, sig, None, [], a,
                                    load_corrections(corr_path), name)
        out_png = os.path.join(out_dir, f"{name}.png")
        mode, info, labels = render(name + "（PNG 输入）", X, S, tracks, None, [], out_png, args)
        print(f"  轨迹 {stats['n_final']} 条（自动剔除 {stats['n_auto']} 条）  "
              f"画法 {mode}  → {out_png}\n")
        rows.append(dict(case=name + "(png)", target="(无真值)", recall="", median_err_px="",
                         mode=mode, gap_p10=f"{info['gap_p10']:.1f}", n_track=len(tracks),
                         n_auto_removed=stats["n_auto"], n_manual_removed=stats["n_manual"]))

    if rows:
        csv_path = os.path.join(out_dir, "report.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"报告 → {csv_path}")
    print("\n完成。若要修正误识别：加 --review 重新打开复核窗口。")


if __name__ == "__main__":
    main(sys.argv[1:])
