# -*- coding: utf-8 -*-
"""
打包 —— 把一次分析的全部产物压成一个 zip，便于整包拷走或发人。

包里装什么
    分析输出_<时间>/
        训练数据/      npz + manifest.json（给 U-Net）
        models/        best_unet.pt + train_log.csv + 预测图/
        检测图/        各数据集的三栏图（重命名归到一层，方便翻）
        输出报告.xlsx

为什么把三栏图单独归到 检测图/
    原目录按数据集分层（20261118-150240-r0000/阵1.png …），11 个组名相似，
    解压后要一层层点。归到一层并保留「组_阵」前缀，翻图快得多。
    原结构在 zip 里不再重复，避免体积翻倍。
"""
from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path

SKIP_DIRS = {".sonar_cache", "__pycache__", ".git"}
SKIP_SUFFIX = {".zip", ".pyc", ".tmp"}
IMG_SUFFIX = {".png", ".jpg", ".jpeg"}


def _is_img(p: Path) -> bool:
    return p.suffix.lower() in IMG_SUFFIX


def desktop_dir() -> Path | None:
    """
    找当前用户的桌面。找不到就返回 None，由调用方退回输出目录旁边。

    先问 Windows 的「已知文件夹」接口，它能正确处理桌面被重定向到
    OneDrive 的情况（公司电脑常见）；再退回 ~/Desktop，兼容非 Windows。
    """
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        # CSIDL_DESKTOPDIRECTORY = 0x0010
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf) == 0:
            d = Path(buf.value)
            if d.is_dir():
                return d
    except Exception:
        pass

    home = Path.home()
    for name in ("Desktop", "桌面"):
        d = home / name
        if d.is_dir():
            return d
    return None


def scan(out_root: Path) -> dict:
    """
    盘点输出目录里有什么，返回各类计数。界面用它显示"能打包多少"，
    也用来判断缺了哪一步（没训练数据 / 没权重 / 没预测图）。
    """
    out_root = Path(out_root)
    info = {"exists": out_root.exists(), "data": 0, "npz": 0,
            "models": 0, "pred": 0, "figs": 0, "xlsx": None, "mb": 0.0}
    if not info["exists"]:
        return info

    data = out_root / "训练数据"
    if (data / "manifest.json").exists():
        info["data"] = 1
        info["npz"] = len(list(data.rglob("*.npz")))

    mdir = out_root / "models"
    if (mdir / "best_unet.pt").exists():
        info["models"] = 1
        info["pred"] = len(list((mdir / "预测图").rglob("*.png"))) if (mdir / "预测图").exists() else 0

    for p in out_root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and _is_img(p):
            # 预测图不算检测图，避免重复计数
            if "models" not in p.relative_to(out_root).parts:
                info["figs"] += 1
        if p.is_file() and p.suffix.lower() == ".xlsx" and p.parent == out_root:
            info["xlsx"] = p.name

    for p in out_root.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
            info["mb"] += p.stat().st_size / 2 ** 20
    return info


def bundle(out_root, dest=None, include=None) -> Path:
    """
    打成一个 zip。dest 不给就落在**桌面**：<批次名>_打包_<时间>.zip。
    桌面找不到（服务器 / 容器 / 精简系统）才退回输出目录旁边。

    include：额外要打进去的目录，形如 [(路径, "训练数据"), (路径, "models")]。
        训练数据/model 不一定在输出目录里（用户可能手选了桌面上的旧目录），
        那些就靠这个参数补进来；已在 out_root 里的会自动跳过，不会重复。
    目录不存在 / 空目录会抛 FileNotFoundError，由调用方提示用户先跑处理。
    """
    out_root = Path(out_root)
    if not out_root.exists():
        raise FileNotFoundError(f"输出目录不存在：{out_root}")

    files: list[tuple[Path, str]] = []       # (磁盘路径, zip 内路径)
    figs: list[tuple[Path, str]] = []
    seen: set[str] = set()

    for p in sorted(out_root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file() or p.suffix.lower() in SKIP_SUFFIX:
            continue
        rel = p.relative_to(out_root)
        parts = rel.parts
        # 三栏图归到 检测图/ 一层：组名_文件名
        if len(parts) == 2 and _is_img(p) and parts[0] != "训练数据":
            figs.append((p, f"检测图/{parts[0]}_{p.name}"))
        else:
            arc = str(rel).replace("\\", "/")
            files.append((p, arc))
            seen.add(arc)

    root_res = out_root.resolve()
    for path, prefix in (include or []):
        path = Path(path)
        if not path.exists():
            continue
        try:
            if path.resolve() == root_res or root_res in path.resolve().parents:
                continue                     # 本来就在包里
        except OSError:
            pass
        for p in sorted(path.rglob("*")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if not p.is_file() or p.suffix.lower() in SKIP_SUFFIX:
                continue
            arc = f"{prefix}/{p.relative_to(path)}".replace("\\", "/")
            if arc not in seen:
                files.append((p, arc))
                seen.add(arc)

    if not files and not figs:
        raise ValueError("输出目录是空的，没有可打包的内容")

    stamp = time.strftime("%Y%m%d_%H%M")
    if dest is None:
        dest = (desktop_dir() or out_root.parent) / f"{out_root.name}_打包_{stamp}.zip"
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest_tmp = dest.with_name(dest.name + ".part")

    with zipfile.ZipFile(dest_tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, arc in files:
            z.write(p, arc)
        for p, arc in figs:
            z.write(p, arc)

    # 先写 .part 再改名：打包几十秒，中途打开文件夹会看到一个半截 zip，
    # 改名是原子的，要么没有、要么完整。
    os.replace(dest_tmp, dest)
    return dest
