# -*- coding: utf-8 -*-
"""
命令行入口 —— 与界面调用同一套 batch，行为完全一致。

    python -m sonar.cli 数据目录                     # 跑一整个文件夹
    python -m sonar.cli a/ b/ c.npz                  # 多路径混合
    python -m sonar.cli 数据目录 --preset 高灵敏      # 换预设
    python -m sonar.cli 数据目录 --force             # 忽略缓存重算
    python -m sonar.cli 数据目录 --no-render         # 只算指标不画图（快）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .batch import Batch
from .config import PRESETS, Params, preset_params


def _bar(frac: float, width: int = 28) -> str:
    n = int(frac * width)
    return "█" * n + "░" * (width - n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("sonar", description="声呐弱目标轨迹提取 · 批处理")
    ap.add_argument("inputs", nargs="+", help="文件夹或 npz/png 文件，可多个")
    ap.add_argument("--out", default=None, help="输出目录（默认在数据旁建 分析输出_时间）")
    ap.add_argument("--preset", default="标准（默认）", choices=list(PRESETS),
                    help="参数预设")
    ap.add_argument("--force", action="store_true", help="忽略缓存，全部重算")
    ap.add_argument("--no-render", action="store_true", help="不画三栏图，只算指标")
    ap.add_argument("--no-cache", action="store_true", help="不读写缓存")
    args = ap.parse_args(argv)

    p: Params = preset_params(args.preset)
    b = Batch(p, args.out, use_cache=not args.no_cache, do_render=not args.no_render)

    print("扫描输入 …")
    ds = b.prepare(args.inputs)
    if not ds:
        print("没找到可处理的数据。输入要包含 spectrum_阵N 数组的 npz，或 jet 热图 png。")
        for w in b.warnings:
            print("  !", w)
        return 2

    print(f"找到 {len(ds)} 组：")
    for d in ds:
        print(f"  · {d.name:<28} {d.describe():<24} {d.root}")
    if b.warnings:
        for w in b.warnings:
            print("  !", w)

    t0 = time.time()
    last = [0.0]

    def on_event(kind, d):
        if kind == "dataset_start":
            print(f"\n[{d['i']+1}/{d['total']}] {d['name']}")
        elif kind == "dataset_case" and d.get("n_tracks") is not None:
            print(f"    {d['name']} · {d['case']}  →  {d['n_tracks']} 条轨迹")
        elif kind == "dataset_done":
            r = d["result"]
            tag = "（缓存）" if r.cached else ""
            if r.error:
                print(f"    [失败] {r.error}")
            else:
                vs = r.verify_summary()
                extra = ""
                if vs.get("has_ref"):
                    extra = (f" / 数量一致 {vs['n_ok'] / max(vs['n_cases'], 1):.1%}"
                             f"（{vs['n_ok']}/{vs['n_cases']} 阵）"
                             f"　潜艇 {vs['hit_sub']}/{vs['ref_sub']}"
                             f"　渔船 {vs['hit_fishing']}/{vs['ref_fishing']}"
                             f"　虚警 {vs['n_fp']}")
                print(f"    完成 {len(r.cases)} 阵 / {r.n_tracks} 条 / "
                      f"{r.elapsed:.1f}s {tag}{extra}")
            el = time.time() - t0
            print(f"    进度 [{_bar((d['i']+1)/max(len(ds),1))}] {d['i']+1}/{len(ds)}  已用 {el:.0f}s")

    b.run(on_event)
    print("\n" + "=" * 60)
    print(b.summary())
    print(f"输出：{b.out_root}")
    print(f"台账：{b.out_root / '批次台账.xlsx'}")
    return 0 if all(not r.error for r in b.results) else 1


if __name__ == "__main__":
    sys.exit(main())
