# -*- coding: utf-8 -*-
"""
train_unet —— 直接读 sonar 导出的训练数据包，训一个 U-Net 分割模型

数据从哪来
    python -m sonar.cli <数据目录> --export-train auto
    产出 <输出目录>/训练数据/{manifest.json, <数据集>/<阵>.npz}

    这个脚本不碰 PNG，只读 npz 里的数组：
        S     显著度图   → 输入
        mask  像素级标签 → 监督目标

用法
    python train_unet.py D:\\分析输出_20261204\\训练数据
    python train_unet.py D:\\训练数据 --epochs 40 --patch 64
    python train_unet.py D:\\训练数据 --val spectrum_terrain/阵3
    python train_unet.py D:\\训练数据 --channels s,r        # 加一通道残差
    python train_unet.py D:\\训练数据 --cv                   # 留一阵交叉验证

为什么按"阵"划分训练/验证
    同一阵切成几百个 patch，相邻 patch 高度相似。若按 patch 随机划分，
    验证集里全是训练集见过的邻域，指标会虚高十几个点。按阵留出才对得上
    "换一批数据还能不能用"这个真实问题。

输入怎么归一化
    log10(clip(S,1,None))/3 —— 和看图界面②的 log10 压缩同一口径。
    直接把 0~900σ 线性喂给网络，弱目标会被压成 0.02，等于白给。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm import tqdm
except Exception:                                    # 没装就退回朴素进度
    def tqdm(it, **kw):
        return it

PAD = 32          # resnet 骨干下采样 5 次，输入必须能被 32 整除


# ------------------------------------------------------------------ 数据

def read_manifest(root: Path) -> list[dict]:
    man = root / "manifest.json"
    if not man.exists():
        raise SystemExit(f"{root} 里没有 manifest.json —— 这不是导出的训练数据包。\n"
                         f"先用：python -m sonar.cli <数据目录> --export-train auto")
    return json.loads(man.read_text(encoding="utf-8"))["items"]


def load_case(root: Path, it: dict) -> dict:
    z = np.load(root / it["file"])
    S = z["S"].astype(np.float32)
    mask = (z["mask"] > 0).astype(np.float32)
    d = {
        "key": f"{it['dataset']}/{it['case']}",
        "dataset": it["dataset"], "case": it["case"],
        "S": S, "mask": mask,
        "sig": z["sig"].astype(np.float32),
        "names": [str(x) for x in z["names"]] if z["names"].size else [],
        "truth": z["truth_col"] if z["truth_col"].shape[1] else None,
        "X": z["X"].astype(np.float32) if "X" in z.files else None,
        "n_tracks": int(it.get("n_tracks", 0)),
    }
    if d["mask"].sum() == 0:
        d["warn"] = "mask 全 0（这个阵没有像素标签），只能当负样本用"
    return d


def build_input(c: dict, channels: str) -> np.ndarray:
    """
    把一整个阵变成 (C, T, A) 的浮点输入。

    通道含义：
      s  显著度本身（逐行 σ 倍数，log 压缩）
      p  时间积分后的显著度 —— 一条脊线能撑住十几帧是真目标，
         一两帧就散的是杂波。单看 s 两者一模一样，加了 p 才分得开
      r  残差 z 分数（保留 s 里被 clip 掉的谷）
    """
    S = c["S"]
    ch = [np.log10(np.clip(S, 1.0, None)) / 3.0]
    if "p" in channels:
        from scipy.ndimage import uniform_filter
        # 时间窗 15 帧、方位窗 5 列：目标约 0.3 列/帧漂移，15 帧漂 5 列刚好盖住；
        # 方位轴是环形的用 wrap，时间轴用 nearest
        P = uniform_filter(S, size=(15, 5), mode=("nearest", "wrap"))
        ch.append(np.log10(np.clip(P, 1.0, None)) / 3.0)
    if "r" in channels and c["X"] is not None:
        # 残差 z 分数：保留 S 里被 clip 掉的负残差（谷），量级压到和上面接近
        R = c["X"] - np.median(c["X"], axis=1, keepdims=True)
        sig = np.maximum(c["sig"], 1e-9)[:, None]
        ch.append(np.clip(R / sig, -6.0, 60.0) / 20.0)
    return np.stack(ch).astype(np.float32)


class PatchSet(Dataset):
    """
    随机 patch 采样。70% 的 patch 以目标像素为中心，避免大量纯背景 patch
    白占算力（前景只占 1.2%，纯随机采的话一半以上 patch 一个正像素都没有）。

    patch 可以是长条：patch=时间方向边长，patch_a=方位方向边长（不给则同 patch）。
    杂波和目标单帧上长得一样，只有"在时间上连续"这一个区别，所以时间方向
    给足长度很关键，见 训练说明.md 第 5 节。
    """

    def __init__(self, cases: list[dict], channels: str, patch: int = 64,
                 patch_a: int | None = None, per_case: int = 200,
                 train: bool = True, seed: int = 0):
        self.pt = patch
        self.pa = patch_a or patch
        self.per_case = per_case
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.items = []
        for c in cases:
            x = build_input(c, channels)
            pos = np.argwhere(c["mask"] > 0)          # (N, 2) → (t, a)
            self.items.append((x, c["mask"], pos))
        self.n = len(self.items)

    def __len__(self):
        return self.n * self.per_case

    def _crop(self, x, m, t0, a0):
        """方位是 0~A 首尾相接的环，所以先循环平移再取前 pa 列，
        这样 a0 靠近边缘时也不会截出半截 patch，也不会有边界伪影。"""
        pt, pa = self.pt, self.pa
        t0 = max(0, min(t0, max(x.shape[1] - pt, 0)))
        xs = np.roll(x, -a0, axis=2)[:, t0:t0 + pt, :pa]
        ms = np.roll(m, -a0, axis=1)[t0:t0 + pt, :pa]
        return xs, ms

    def __getitem__(self, idx):
        x, m, pos = self.items[idx % self.n]
        C, T, A = x.shape
        pt, pa = self.pt, self.pa

        if self.train and len(pos) and self.rng.random() < 0.7:
            t, a = pos[self.rng.integers(len(pos))]
            # 让这个正像素落在窗口内任意位置，而不是永远钉在中心
            dt = self.rng.integers(-pt // 4, pt // 4 + 1)
            da = self.rng.integers(-pa // 4, pa // 4 + 1)
            t0 = int(t + dt - pt // 2)
            a0 = int((a + da - pa // 2) % A)          # 方位取模，环形
        else:
            t0 = int(self.rng.integers(0, max(T - pt, 1)))
            a0 = int(self.rng.integers(0, A))

        xp, mp = self._crop(x, m, t0, a0)

        if self.train:
            # 时间轴翻转：脊线存在性与时间方向无关，可以翻
            # 方位轴不翻：0~720 列首尾相接，翻了接缝处会出现假跳变
            if self.rng.random() < 0.5:
                xp = xp[:, ::-1]
                mp = mp[::-1]
            # 增益/噪声扰动：模拟不同海况下的噪声水平
            g = self.rng.uniform(0.85, 1.2)
            xp = xp * g + self.rng.normal(0, 0.02, xp.shape).astype(np.float32)

        xp = np.ascontiguousarray(xp, dtype=np.float32)
        mp = np.ascontiguousarray(mp[None], dtype=np.float32)
        return torch.from_numpy(xp), torch.from_numpy(mp)


def estimate_pos_weight(ds: "PatchSet", n: int = 300, seed: int = 12345) -> float:
    """
    按**实际喂进网络的 patch** 统计前景占比，而不是整图比例。

    70% 的 patch 以目标为中心，patch 内前景占比是全图的 2~3 倍；
    用整图比例（neg/pos≈62）当 pos_weight，等于把"漏一个像素"罚得比
    "多报三个像素"还重，模型会直接躺平选"全报"——R 0.99 / P 0.45 就是这么来的。
    """
    rng = np.random.default_rng(seed)
    pos = tot = 0.0
    for i in rng.integers(0, len(ds), n):
        _, y = ds[int(i)]
        pos += float(y.sum())
        tot += float(y.numel())
    return max((tot - pos) / max(pos, 1.0), 1.0)


def _append_log(path: Path, row: dict):
    """把一轮的结果立刻追加进 csv。训练跑几小时，能边跑边看比啥都重要。"""
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def pad32(x: np.ndarray):
    """(C,T,A) → 补到 32 的整数倍，返回 (补后, 原始尺寸)。"""
    _, t, a = x.shape
    pt, pa = (-t) % PAD, (-a) % PAD
    if pt or pa:
        x = np.pad(x, ((0, 0), (0, pt), (0, pa)), mode="edge")
    return x, (t, a)


# ------------------------------------------------------------------ 损失 / 指标

def dice_loss(logits, target, eps: float = 1.0):
    p = torch.sigmoid(logits)
    num = 2.0 * (p * target).sum()
    den = p.sum() + target.sum() + eps
    return 1.0 - num / den


@torch.no_grad()
def evaluate(model, cases, channels, thr=0.5, device="cpu"):
    """整图推理（补边 → 前向 → 裁回），返回像素级 IoU / 精确率 / 召回。"""
    model.eval()
    TP = FP = FN = 0
    rows = []
    for c in cases:
        x = build_input(c, channels)
        xp, (t, a) = pad32(x)
        logit = model(torch.from_numpy(xp[None]).to(device))
        prob = torch.sigmoid(logit)[0, 0, :t, :a].cpu().numpy()
        pred = prob > thr
        gt = c["mask"] > 0
        tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
        TP += tp; FP += fp; FN += fn
        rows.append({"case": c["key"],
                     "iou": tp / max(tp + fp + fn, 1),
                     "precision": tp / max(tp + fp, 1),
                     "recall": tp / max(tp + fn, 1),
                     "gt_px": int(gt.sum()), "pred_px": int(pred.sum())})
    iou = TP / max(TP + FP + FN, 1)
    return {"iou": iou, "precision": TP / max(TP + FP, 1),
            "recall": TP / max(TP + FN, 1), "cases": rows}


# ------------------------------------------------------------------ 推理出图

def _set_cn_font():
    """和 sonar/viz/render.py 同一套回退链，缺字体时不至于满屏方块。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("SimHei", "Microsoft YaHei", "PingFang SC",
                 "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"):
        if name in have:
            matplotlib.rcParams["font.sans-serif"] = [name]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


def _save_retry(fig, fn, tries: int = 4) -> None:
    """存图带重试：Windows 上文件偶尔被杀毒/索引/看图程序占住，直接存会 OSError 22。"""
    for k in range(tries):
        try:
            fig.savefig(fn, bbox_inches="tight")
            return
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(0.4)


def predict(ckpt_path: Path, root: Path, out_dir: Path,
            channels: str | None = None, thr: float = 0.5) -> dict:
    """加载权重，对数据包里每个阵出图：输入 / 真值 / 预测概率 / 对错叠图。"""
    import matplotlib.pyplot as plt
    import segmentation_models_pytorch as smp

    if not 0.0 < thr < 1.0:
        raise SystemExit(f"阈值 {thr} 不在 (0,1) 之间；概率永远到不了 1.0，"
                         f"写 1 会一个像素都不报。常用 0.5~0.9。")
    _set_cn_font()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ch = channels or ck.get("channels", "s")
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None,
                     in_channels=len(ch.split(",")), classes=1, activation=None)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    items = read_manifest(root)
    cases = [load_case(root, it) for it in items]
    cases = [c for c in cases if c["mask"].sum() > 0]
    metrics = evaluate(model, cases, ch, thr=thr)
    out_dir.mkdir(parents=True, exist_ok=True)

    for c, row in zip(cases, metrics["cases"]):
        x = build_input(c, ch)[0]                      # 转成 0~1 便于显示
        x = np.clip((x - x.min()) / max(x.max() - x.min(), 1e-9), 0, 1)
        xp, (t, a) = pad32(build_input(c, ch))
        with torch.no_grad():
            logit = model(torch.from_numpy(xp[None]))
        prob = torch.sigmoid(logit)[0, 0, :t, :a].cpu().numpy()
        pred = prob > thr
        gt = c["mask"] > 0

        rgb = np.zeros((t, a, 3), np.float32)
        rgb[..., 0] = pred & ~gt        # 红：多报
        rgb[..., 1] = pred & gt         # 绿：报对
        rgb[..., 2] = ~pred & gt        # 蓝：漏报

        fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), dpi=110)
        panels = [
            (x, "① 输入：显著度（log 压缩）", "gray", None),
            (gt.astype(float), "② 真值 mask", "gray", None),
            (prob, "③ 预测概率", "magma", (0, 1)),
            (rgb, "④ 对错：绿=报对 红=多报 蓝=漏报", None, None),
        ]
        im_prob = None
        for ax, (img, title, cmap, lim) in zip(axes.ravel(), panels):
            im = ax.imshow(img, aspect="auto", cmap=cmap, interpolation="nearest",
                           **({"vmin": lim[0], "vmax": lim[1]} if lim else {}))
            ax.set_title(title, fontsize=10, pad=6)
            ax.set_xlabel("方位（列，0~%d，首尾相接）" % a, fontsize=8)
            ax.set_ylabel("时间帧", fontsize=8)
            ax.tick_params(labelsize=7)
            if title.startswith("③"):
                im_prob = im            # 色条留到循环后横放，竖放会切窄这张图
        fig.suptitle(f"{c['key']}　IoU {row['iou']:.3f}　P {row['precision']:.3f}　"
                     f"R {row['recall']:.3f}　（阈值 {thr}）", fontsize=12)
        # 按数据组分子目录：11 组都有「阵1~4」，平铺会互相覆盖只剩最后一组
        sub = out_dir / str(c["key"]).rsplit("/", 1)[0]
        sub.mkdir(parents=True, exist_ok=True)
        fn = sub / f"{c['case']}_预测.png"
        # 底部留一条给横向色条，否则它会压住③的横轴标签
        fig.tight_layout(rect=(0, 0.062, 1, 0.95))
        # 色条横放在③正下方：竖放时 colorbar 会从主轴右侧切走一块宽度，
        # ③ 就比①小一圈，四张图对不上、没法逐列比。横放后四轴同宽同高。
        if im_prob is not None:
            pos = axes[1, 0].get_position()
            cax = fig.add_axes([pos.x0 + pos.width * 0.20, 0.018,
                                pos.width * 0.60, 0.011])
            cb = fig.colorbar(im_prob, cax=cax, orientation="horizontal")
            cb.ax.tick_params(labelsize=6, length=2, pad=1)
            cb.set_label("预测概率", fontsize=7, labelpad=1)
            cb.outline.set_linewidth(0.5)
        _save_retry(fig, fn)
        plt.close(fig)
        print(f"  {c['key']}  IoU {row['iou']:.3f}  P {row['precision']:.3f}  "
              f"R {row['recall']:.3f}  真值 {row['gt_px']} px / 预测 {row['pred_px']} px → {fn.name}")

    print(f"\n整体：IoU {metrics['iou']:.3f}　P {metrics['precision']:.3f}　"
          f"R {metrics['recall']:.3f}　图在 {out_dir}")
    if metrics["recall"] < 0.05:
        print(f"  ! 阈值 {thr} 下几乎没报出目标（召回 {metrics['recall']:.3f}）。"
              f"概率一般到不了这么高，调回 0.5~0.9 再试。")
    return metrics


# ------------------------------------------------------------------ 主流程

def main(argv=None) -> int:
    ap = argparse.ArgumentParser("train_unet", description="用 sonar 导出的数据包训 U-Net")
    ap.add_argument("data", help="训练数据目录（含 manifest.json）")
    ap.add_argument("--out", default=None, help="模型与日志放哪（默认在当前目录）")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patch", type=int, default=64,
                    help="patch 时间方向边长（须能被 32 整除；长一点才看得见轨迹连续性）")
    ap.add_argument("--patch-a", type=int, default=None,
                    help="patch 方位方向边长（默认与 --patch 相同）")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patches", type=int, default=200, help="每阵每轮的 patch 数")
    ap.add_argument("--channels", default="s", choices=["s", "s,p", "s,r", "s,p,r"],
                    help="s=显著度；p=加时间积分（分杂波最有效）；r=加残差")
    ap.add_argument("--val", default=None, help="验证集，写 dataset/阵N；默认留最后一个阵")
    ap.add_argument("--cv", action="store_true", help="留一阵交叉验证（几阵就跑几轮）")
    ap.add_argument("--predict", nargs="?", const="auto", default=None, metavar="权重",
                    help="只推理出图、不训练；写 auto 用 --out 下的 best_unet.pt")
    ap.add_argument("--predict-out", default=None, help="预测图放哪（默认 --out/预测图）")
    ap.add_argument("--thr", type=float, default=0.5, help="推理时的概率阈值")
    ap.add_argument("--pretrained", action="store_true", help="用 ImageNet 预训练权重（需联网）")
    ap.add_argument("--patience", type=int, default=10, help="连续多少轮没提升就早停，0=不早停")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    root = Path(args.data)
    out = Path(args.out) if args.out else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = read_manifest(root)
    cases = []
    for it in items:
        c = load_case(root, it)
        if "warn" in c:
            print(f"  ! {c['key']}：{c['warn']}")
        cases.append(c)
    cases = [c for c in cases if c["mask"].sum() > 0]
    if not cases:
        raise SystemExit("没有任何阵带像素标签，训不了。检查数据包里是否带 labels_阵N。")
    print(f"数据：{root}")
    print(f"阵数：{len(cases)}　总像素 {sum(c['mask'].size for c in cases) / 1e6:.2f} M　"
          f"前景占比 {sum(c['mask'].sum() for c in cases) / sum(c['mask'].size for c in cases):.3%}")
    print(f"设备：{device}" + ("" if device.type == "cuda" else "（CPU 训练，建议先把 epoch 调小试通）"))

    if args.predict:
        ck = out / "best_unet.pt" if args.predict == "auto" else Path(args.predict)
        if not ck.exists():
            raise SystemExit(f"找不到权重 {ck}；先训练，或用 --predict 指定 .pt 路径")
        print(f"推理：{ck.name}（通道取自权重，--thr {args.thr}）")
        predict(ck, root, Path(args.predict_out) if args.predict_out else out / "预测图",
                channels=None, thr=args.thr)
        return 0

    folds = []
    if args.cv:
        for i in range(len(cases)):
            folds.append(([c for j, c in enumerate(cases) if j != i], [cases[i]]))
    else:
        if args.val:
            vs = [c for c in cases if c["key"] == args.val]
            if not vs:
                raise SystemExit(f"--val 写的是 {args.val}，但数据里只有："
                                 + "、".join(c["key"] for c in cases))
            folds.append(([c for c in cases if c["key"] != args.val], vs))
        else:
            folds.append((cases[:-1], cases[-1:]))
            if len(cases) > 1:
                print(f"验证集：{cases[-1]['key']}（默认留最后一个阵，--val 可指定）")

    import segmentation_models_pytorch as smp

    for fi, (tr_cases, va_cases) in enumerate(folds, 1):
        tag = f"[{fi}/{len(folds)}] " if len(folds) > 1 else ""
        print("\n" + "=" * 62)
        print(f"{tag}训练 {len(tr_cases)} 阵　验证 {len(va_cases)} 阵："
              + "、".join(c["key"] for c in va_cases))

        ds = PatchSet(tr_cases, args.channels, patch=args.patch, patch_a=args.patch_a,
                      per_case=args.patches, train=True, seed=args.seed + fi)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False)

        in_ch = len(args.channels.split(","))
        model = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet" if args.pretrained else None,
                         in_channels=in_ch, classes=1, activation=None).to(device)
        pos = sum(float(c["mask"].sum()) for c in tr_cases)
        neg = sum(float(c["mask"].size - c["mask"].sum()) for c in tr_cases)
        pw_full = neg / max(pos, 1.0)
        pw = estimate_pos_weight(ds)
        pos_weight = torch.tensor([pw], dtype=torch.float32, device=device)
        print(f"pos_weight：{pw:.1f}（按 patch 内前景算；整图比例是 {pw_full:.1f}，"
              f"直接用会把模型逼成「全报」）")
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        best, best_ep, stale = -1.0, 0, 0
        log_rows = []
        log = out / ("train_log.csv" if len(folds) == 1 else f"train_log_fold{fi}.csv")
        log.unlink(missing_ok=True)          # 上一轮跑的旧日志先清掉，别和新进度混在一起
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            tot, nb = 0.0, 0
            loop = tqdm(dl, desc=f"{tag}epoch {ep}/{args.epochs}", ncols=80, disable=None)
            for x, y in loop:
                x, y = x.to(device), y.to(device)
                logit = model(x)
                loss = bce(logit, y) + dice_loss(logit, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                lv = loss.item()
                tot += lv; nb += 1
                if hasattr(loop, "set_postfix"):
                    loop.set_postfix(loss=f"{lv:.3f}")
            m = evaluate(model, va_cases, args.channels, device=str(device))
            print(f"{tag}epoch {ep:3d}　loss {tot / max(nb, 1):.4f}　"
                  f"IoU {m['iou']:.3f}　P {m['precision']:.3f}　R {m['recall']:.3f}",
                  flush=True)
            log_rows.append({"fold": fi, "epoch": ep, "loss": round(tot / max(nb, 1), 5),
                             **{k: round(m[k], 4) for k in ("iou", "precision", "recall")}})
            # 每轮立刻追加到 csv，训练跑着就能用 Excel 看进度（收尾时会整体重写一次）
            _append_log(log, log_rows[-1])
            if m["iou"] > best:
                best, best_ep, stale = m["iou"], ep, 0
                name = "best_unet.pt" if len(folds) == 1 else f"best_unet_fold{fi}.pt"
                torch.save({"state_dict": model.state_dict(), "channels": args.channels,
                            "patch": args.patch, "iou": m["iou"],
                            "val": [c["key"] for c in va_cases]}, out / name)
                print(f"       ↑ 新的最优（IoU {best:.3f}）已存 {name}")
            else:
                stale += 1
            sched.step()
            if args.patience and stale >= args.patience:
                print(f"{tag}连续 {stale} 轮没提升，提前停在第 {ep} 轮")
                break

        # 用最优权重做最终逐阵评估：最后一轮很可能已经掉下来了
        ckpt = out / ("best_unet.pt" if len(folds) == 1 else f"best_unet_fold{fi}.pt")
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
        print(f"{tag}完成，{time.time() - t0:.0f}s，最优 IoU {best:.3f}（第 {best_ep} 轮）")
        for r in evaluate(model, va_cases, args.channels, device=str(device))["cases"]:
            print(f"      {r['case']:<28} IoU {r['iou']:.3f}  P {r['precision']:.3f}  "
                  f"R {r['recall']:.3f}  真值 {r['gt_px']} px / 预测 {r['pred_px']} px")

        log = out / ("train_log.csv" if len(folds) == 1 else f"train_log_fold{fi}.csv")
        with open(log, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            w.writeheader(); w.writerows(log_rows)
        print(f"      日志：{log}")

    print("\n全部完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
