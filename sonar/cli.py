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
    ap.add_argument("--export-train", default=None, metavar="目录",
                    help="额外导出训练数据包：每阵一个 npz（X/S/mask/轨迹）+ manifest.json；"
                         "写 auto 则放到输出目录下的 训练数据/")
    ap.add_argument("--export-fp32", action="store_true",
                    help="训练数据用 float32 存（默认 float16，体积减半，精度足够训练）")
    ap.add_argument("--mask-source", choices=["auto", "labels", "truth"], default="auto",
                    help="训练标签用哪来的：auto=有 labels 就用；truth=强制用真值表现算"
                         "（labels 里混了杂波标注时会用这个）")
    ap.add_argument("--workers", type=int, default=0, metavar="N",
                    help="并行进程数。0=自动（留一半核，最多 6），1=串行")
    ap.add_argument("--export-compress", action="store_true",
                    help="训练数据压缩存储（体积小，写入变慢）")
    ap.add_argument("--unet", default=None, metavar="权重",
                    help="挂 U-Net 模型参与判定，如 models/best_unet.pt；不给=纯规则")
    ap.add_argument("--unet-mode", choices=["pre", "post", "both"], default="both",
                    help="pre=用模型补漏检（在模型确信处降低阈值）；post=用模型压多报"
                         "（剔除模型不认的轨迹）；both=两者都做（默认，实测最好）")
    ap.add_argument("--unet-thr", type=float, default=0.8, metavar="P",
                    help="概率阈值，默认 0.8；0.5 会把虚警放进来")
    ap.add_argument("--unet-cov", type=float, default=0.6, metavar="F",
                    help="post 用：轨迹命中帧占比下限，默认 0.6")
    ap.add_argument("--unet-thr-low", type=float, default=4.0, metavar="SIGMA",
                    help="pre 用：补漏检时重新检测的低阈值，默认 4.0σ")
    args = ap.parse_args(argv)

    p: Params = preset_params(args.preset)
    if args.unet:
        if not Path(args.unet).exists():
            print(f"权重不存在：{args.unet}")
            return 2
        p = p.copy(unet_ckpt=str(Path(args.unet).resolve()), unet_mode=args.unet_mode,
                   unet_thr=args.unet_thr, unet_cov=args.unet_cov,
                   unet_thr_low=args.unet_thr_low)
    # auto：跟着输出目录走，报告图和训练集在同一层，拷一个文件夹就够
    auto_train = bool(args.export_train) and args.export_train.strip().lower() in ("auto", "默认")
    b = Batch(p, args.out, use_cache=not args.no_cache, do_render=not args.no_render,
              export_dir=None if auto_train else (args.export_train or None),
              export_dtype="float32" if args.export_fp32 else "float16",
              export_compress=args.export_compress,
              export_mask_source=args.mask_source, workers=args.workers)

    print("扫描输入 …")
    ds = b.prepare(args.inputs)
    if not ds:
        print("没找到可处理的数据。输入要包含 spectrum_阵N 数组的 npz，或 jet 热图 png。")
        for w in b.warnings:
            print("  !", w)
        return 2

    if auto_train:
        b.export_dir = b.out_root / "训练数据"

    print(f"找到 {len(ds)} 组：")
    for d in ds:
        print(f"  · {d.name:<28} {d.describe():<24} {d.root}")
    if b.warnings:
        for w in b.warnings:
            print("  !", w)

    t0 = time.time()
    last = [0.0]

    def on_event(kind, d):
        if kind == "parallel":
            print(f"\n并行：{d['workers']} 个进程处理 {d['n_task']} 组"
                  f"（每组独立输出目录，结果与串行逐位相同）")
        elif kind == "dataset_start":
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
            # 并行时完成顺序是乱的，进度条按"已完成组数"走
            k = d.get("n_done", d["i"] + 1)
            el = time.time() - t0
            print(f"    进度 [{_bar(k/max(len(ds),1))}] {k}/{len(ds)}  已用 {el:.0f}s")

    b.run(on_event, force=args.force)
    print("\n" + "=" * 60)
    print(b.summary())
    print(f"输出：{b.out_root}")
    print(f"输出报告：{b.out_root / '输出报告.xlsx'}")
    if b.export_manifest:
        print(f"训练数据：{Path(b.export_manifest).parent}")
        print(f"  索引：{b.export_manifest}")
    return 0 if all(not r.error for r in b.results) else 1


if __name__ == "__main__":
    sys.exit(main())
