# -*- coding: utf-8 -*-
"""
调度层 —— 批量跑，并对外只暴露"事件"。

为什么要单独一层
    · 界面需要在后台线程跑，通过事件刷新进度条，不能直接调 print
    · 批量时任何一个文件出错都不能拖垮整批，错误进 issues
    · 同一批跑第二遍要能跳过没变的数据（缓存）

事件协议（on_event(kind, data)）
    start          {n_datasets}
    dataset_start  {i, name, total}
    dataset_case   {i, name, case, n_tracks}     某个阵算完
    dataset_done   {i, result, elapsed}
    dataset_error  {i, name, msg}
    done           {results, xlsx, csv, elapsed, cancelled}
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from . import data as data_mod
from .config import Params
from .engine import DatasetResult, ResultCache, process_dataset


class Batch:
    def __init__(self, params: Params | None = None, out_root: Path | str | None = None,
                 use_cache: bool = True, do_render: bool = True):
        self.params = params or Params()
        self.out_root = Path(out_root) if out_root else None
        self.use_cache = use_cache
        self.do_render = do_render
        self.datasets: list[data_mod.Dataset] = []
        self.results: list[DatasetResult] = []
        self.warnings: list[str] = []
        self._cancel = threading.Event()
        self.cache = ResultCache((self.out_root.parent if self.out_root else Path(".")) / ".sonar_cache")

    # ---------------- 准备 ----------------
    def prepare(self, roots, recursive: bool = True) -> list[data_mod.Dataset]:
        roots = [Path(r) for r in (roots if isinstance(roots, (list, tuple)) else [roots])]
        self.datasets, self.warnings = data_mod.discover(roots, recursive=recursive)
        if self.out_root is None:
            stamp = time.strftime("%Y%m%d_%H%M")
            dirs = [r for r in roots if r.is_dir()]
            if dirs:
                # 丢进来的是文件夹：结果就放在这个文件夹里，方便一起拷走
                self.out_root = dirs[0] / f"分析输出_{stamp}"
            elif roots:
                self.out_root = roots[0].parent / f"分析输出_{stamp}"
            else:
                self.out_root = Path.cwd() / f"分析输出_{stamp}"
        self.out_root.mkdir(parents=True, exist_ok=True)
        # 缓存放在输入根目录下（不是时间戳输出目录里），这样同一批数据重跑、
        # 只是换了输出目录时也能秒回；参数指纹变了才会重算。
        self.cache = ResultCache(self.out_root.parent / ".sonar_cache")
        return self.datasets

    def cancel(self):
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ---------------- 执行 ----------------
    def run(self, on_event=None, force: bool = False) -> list[DatasetResult]:
        def emit(kind, **data):
            if on_event:
                try:
                    on_event(kind, data)
                except Exception:
                    pass

        t0 = time.time()
        self.results = []
        self.wall_time = 0.0
        n = len(self.datasets)
        emit("start", n_datasets=n)

        for i, ds in enumerate(self.datasets):
            if self._cancel.is_set():
                break
            name = ds.name
            emit("dataset_start", i=i, name=name, total=n)
            fp = self.params.fingerprint()

            # 缓存命中：数据文件与参数都没变
            if self.use_cache and not force:
                hit = self.cache.get(ds.key(), fp)
                if hit is not None:
                    hit.cached = True
                    self.results.append(hit)
                    emit("dataset_done", i=i, result=hit, elapsed=hit.elapsed)
                    continue

            out_dir = self.out_root / self._dir_for(ds)
            try:
                res = process_dataset(
                    ds, self.params, out_dir, do_render=self.do_render,
                    progress=lambda d, t, st, msg, i=i: emit(
                        "dataset_case", i=i, name=name, case=msg, n_tracks=None))
            except Exception as e:                      # 兜底：绝不让整批挂掉
                res = DatasetResult(key=ds.key(), name=name, root=str(ds.root),
                                    error=f"{type(e).__name__}: {e}")
                res.issues.append({"level": "error", "text": res.error})

            # 单阵级的轨迹条数回填（engine 只在消息里给，这里补一次结构化事件）
            for c in res.cases:
                emit("dataset_case", i=i, name=name, case=c.name, n_tracks=c.n_final)

            self.results.append(res)
            if not res.error:
                self.cache.put(res)
            emit("dataset_done", i=i, result=res, elapsed=res.elapsed)

        self.wall_time = time.time() - t0
        xlsx, csvp = self.write_reports()
        emit("done", results=self.results, xlsx=str(xlsx) if xlsx else None,
             csv=str(csvp) if csvp else None,
             elapsed=time.time() - t0, cancelled=self._cancel.is_set())
        return self.results

    # ---------------- 产物 ----------------
    def _dir_for(self, ds) -> str:
        """
        每组的输出子目录名。

        同一批里十几个包都叫 spectrum_terrain.npz 是常态，直接用 stem 会互相覆盖。
        重名时改用所在文件夹名；文件夹也重名就再加序号。
        """
        base = _safe(ds.name)
        same = [d for d in self.datasets if _safe(d.name) == base]
        if len(same) > 1:
            cand = _safe(ds.root.name) or base
            if cand != base and not any(_safe(d.root.name) == cand and d is not ds
                                        for d in same):
                return cand
            k = next(i for i, d in enumerate(same) if d is ds) + 1
            base = f"{cand}_{k}"
        return base

    def write_reports(self):
        """写台账。放在这里而不是 report 层，因为要决定文件放哪。"""
        if not self.results or self.out_root is None:
            return None, None
        from .report import write_csv, write_workbook
        name = self.out_root.name.replace("分析输出_", "") or "批次"
        try:
            xlsx = write_workbook(self.results, self.out_root / "批次台账.xlsx",
                                  batch_name=name, params=self.params)
        except Exception as e:
            xlsx = None
            self.warnings.append(f"Excel 台账写入失败：{e}")
        try:
            csvp = write_csv(self.results, self.out_root / "report.csv")
        except Exception:
            csvp = None
        return xlsx, csvp

    def summary(self) -> str:
        """纯文本小结，命令行和界面共用。"""
        if not self.results:
            return "没有可处理的数据。"
        n_case = sum(len(r.cases) for r in self.results)
        n_trk = sum(r.n_tracks for r in self.results)
        n_bad = sum(sum(1 for a in r.anomalies() if a["level"] == "严重") for r in self.results)
        n_ok = sum(1 for r in self.results if not r.error)
        sec = getattr(self, "wall_time", 0.0) or sum(r.elapsed for r in self.results)
        lines = [f"数据组 {len(self.results)}（成功 {n_ok}）　阵 {n_case}　轨迹 {n_trk}　"
                 f"严重异常 {n_bad}　耗时 {sec:.1f}s"]
        from .verify import summarize
        vs = summarize(self.results)
        if vs.get("has_ref"):
            rate = vs["n_ok"] / max(vs["n_cases"], 1)
            lines.append(f"数量核对　参考 {vs['ref_total']} 阵·艘 → 检出 {vs['det_total']} 条　"
                         f"数量一致 {rate:.1%}（{vs['n_ok']}/{vs['n_cases']} 阵）　"
                         f"潜艇 {vs['hit_sub']}/{vs['ref_sub']}　"
                         f"渔船 {vs['hit_fishing']}/{vs['ref_fishing']}　"
                         f"虚警 {vs['n_fp']} 条　漏检 {vs['n_miss']} 艘")
        if self.warnings:
            lines.append("扫描提示：" + "；".join(self.warnings[:3]))
        return "\n".join(lines)


def _safe(name: str) -> str:
    bad = '\\/:*?"<>|'
    return "".join("_" if ch in bad else ch for ch in name)[:60] or "数据组"
