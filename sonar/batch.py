# -*- coding: utf-8 -*-
"""
调度层 —— 批量跑，并对外只暴露"事件"。

为什么要单独一层
    · 界面需要在后台线程跑，通过事件刷新进度条，不能直接调 print
    · 批量时任何一个文件出错都不能拖垮整批，错误进 issues
    · 同一批跑第二遍要能跳过没变的数据（缓存）

事件协议（on_event(kind, data)）
    start          {n_datasets}
    parallel       {workers, n_task}             开了几个进程（1 就不发这个事件）
    dataset_start  {i, name, total}
    dataset_case   {i, name, case, n_tracks}     某个阵算完
    dataset_done   {i, n_done, total, result, elapsed}
    dataset_error  {i, name, msg}
    done           {results, xlsx, csv, elapsed, cancelled}
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from . import data as data_mod
from .config import Params
from .engine import DatasetResult, ResultCache, process_dataset


def _failed(ds, exc: Exception) -> DatasetResult:
    """把异常包成一条"失败的数据组"，绝不让整批挂掉。"""
    res = DatasetResult(key=ds.key(), name=ds.name, root=str(ds.root),
                        error=f"{type(exc).__name__}: {exc}")
    res.issues.append({"level": "error", "text": res.error})
    return res


def _worker_run(task):
    """
    子进程入口：跑一个数据集，返回 DatasetResult。
    必须是模块级函数（spawn 靠 pickle 找得到它），也别碰任何界面对象。
    """
    ds, params, out_dir, do_render = task
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib
    matplotlib.use("Agg", force=True)
    try:
        return process_dataset(ds, params, Path(out_dir), do_render=do_render)
    except Exception as e:
        return _failed(ds, e)


class Batch:
    def __init__(self, params: Params | None = None, out_root: Path | str | None = None,
                 use_cache: bool = True, do_render: bool = True,
                 export_dir: Path | str | None = None,
                 export_dtype: str = "float16", export_compress: bool = False,
                 export_mask_source: str = "auto", workers: int = 0):
        self.params = params or Params()
        self.out_root = Path(out_root) if out_root else None
        self.use_cache = use_cache
        self.do_render = do_render
        # 并行度：0=自动（留一半核，最多 6）；1=完全串行（调试用）
        self.workers = max(0, int(workers))
        # 训练数据导出：给了目录就每个阵多存一个 npz（见 sonar/export.py）
        self.export_dir = Path(export_dir) if export_dir else None
        self.export_opts = {"dtype": export_dtype, "compress": export_compress,
                            "mask_source": export_mask_source}
        self.export_manifest: str | None = None
        self.export_summary: str | None = None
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
    def _workers_for(self, n_task: int) -> int:
        """
        并行度。0 = 自动：留一半核给系统，最多 6 个进程
        （每进程带一份 matplotlib，内存按 5 GB 可用算，6 个安全）。
        """
        w = self.workers if self.workers > 0 else max(1, min(6, (os.cpu_count() or 2) // 2))
        return max(1, min(w, n_task))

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

        dump = None
        if self.export_dir is not None:
            from .export import TrainDump
            dump = TrainDump(self.export_dir, **self.export_opts)
            # 导出要的是"算的时候顺带存"，缓存命中等于没算过，拿不到数组
            if self.use_cache and not force:
                self.warnings.append("已开启训练数据导出：本次忽略缓存，全部重算")

        # 缓存判定统一在父进程做：命中就不必派给子进程，也不会每进程各读一遍
        fp = self.params.fingerprint()
        todo: list[tuple[int, data_mod.Dataset, Path]] = []
        done_by_i: dict[int, DatasetResult] = {}

        try:
            for i, ds in enumerate(self.datasets):
                if self._cancel.is_set():
                    break
                emit("dataset_start", i=i, name=ds.name, total=n)
                if self.use_cache and not force and dump is None:
                    hit = self.cache.get(ds.key(), fp)
                    if hit is not None:
                        hit.cached = True
                        done_by_i[i] = hit
                        emit("dataset_done", i=i, n_done=len(done_by_i),
                             total=n, result=hit, elapsed=hit.elapsed)
                        continue
                todo.append((i, ds, self.out_root / self._dir_for(ds)))

            w = self._workers_for(len(todo)) if dump is None else 1
            if w > 1 and len(todo) > 1:
                emit("parallel", workers=w, n_task=len(todo))
                self._run_parallel(todo, w, emit, done_by_i)
            else:
                self._run_serial(todo, emit, done_by_i, dump)
        finally:
            # 中途被取消也要写 manifest，否则已经落盘的 npz 没有索引就是废数据
            if dump is not None:
                self.export_manifest = str(dump.close(self.params.as_dict()))
                self.export_summary = dump.summary()
            from .core import preprocess
            preprocess.set_median_threads(0)          # 恢复自动，别把预算泄漏到下一批

        self.results = [done_by_i[i] for i in sorted(done_by_i)]
        self.wall_time = time.time() - t0
        xlsx, csvp = self.write_reports()
        emit("done", results=self.results, xlsx=str(xlsx) if xlsx else None,
             csv=str(csvp) if csvp else None,
             elapsed=time.time() - t0, cancelled=self._cancel.is_set(),
             export=getattr(self, "export_summary", None))
        return self.results

    def _run_serial(self, todo, emit, done_by_i, dump):
        """单进程：逐组跑，保留到"阵"级的进度事件。"""
        n = len(self.datasets)
        for i, ds, out_dir in todo:
            if self._cancel.is_set():
                break
            name = ds.name
            try:
                res = process_dataset(
                    ds, self.params, out_dir, do_render=self.do_render,
                    progress=lambda d, t, st, msg, i=i: emit(
                        "dataset_case", i=i, name=name, case=msg, n_tracks=None),
                    dump=dump)
            except Exception as e:                      # 兜底：绝不让整批挂掉
                res = _failed(ds, e)

            # 单阵级的轨迹条数回填（engine 只在消息里给，这里补一次结构化事件）
            for c in res.cases:
                emit("dataset_case", i=i, name=name, case=c.name, n_tracks=c.n_final)

            done_by_i[i] = res
            if not res.error:
                self.cache.put(res)
            emit("dataset_done", i=i, n_done=len(done_by_i), total=n,
                 result=res, elapsed=res.elapsed)

    def _run_parallel(self, todo, workers, emit, done_by_i):
        """
        多进程：一组数据一个任务。阵与阵之间没有共享状态，唯一的共享是磁盘，
        而每组的输出目录互不相同（_dir_for 已去重），所以不需要任何锁。
        """
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        from .core import preprocess

        n = len(self.datasets)
        # 线程预算按"总核数 / 进程数"给，别让 6×6 个线程在 12 个核上互相踩
        preprocess.set_median_threads(max(1, min(4, (os.cpu_count() or 2) // workers)))

        ctx = mp.get_context("spawn")                   # Windows 只有 spawn；入口都有 __main__ 保护
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
        try:
            futs = {ex.submit(_worker_run, (ds, self.params, str(out_dir), self.do_render)): i
                    for i, ds, out_dir in todo}
            for fut in as_completed(futs):
                if self._cancel.is_set():
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
                i = futs[fut]
                ds = self.datasets[i]
                try:
                    res = fut.result()
                except Exception as e:                  # 子进程崩了也不能拖垮整批
                    res = _failed(ds, e)
                done_by_i[i] = res
                if not res.error:
                    self.cache.put(res)
                emit("dataset_case", i=i, name=ds.name,
                     case=f"{len(res.cases)} 阵完成", n_tracks=res.n_tracks)
                emit("dataset_done", i=i, n_done=len(done_by_i), total=n,
                     result=res, elapsed=res.elapsed)
        finally:
            ex.shutdown(wait=not self._cancel.is_set(), cancel_futures=True)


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
        """写输出报告。放在这里而不是 report 层，因为要决定文件放哪。"""
        if not self.results or self.out_root is None:
            return None, None
        from .report import write_csv, write_workbook
        name = self.out_root.name.replace("分析输出_", "") or "批次"
        try:
            xlsx = write_workbook(self.results, self.out_root / "输出报告.xlsx",
                                  batch_name=name, params=self.params)
        except Exception as e:
            xlsx = None
            self.warnings.append(f"Excel 输出报告写入失败：{e}")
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
        if self.export_summary:
            lines.append(self.export_summary)
        return "\n".join(lines)


def _safe(name: str) -> str:
    bad = '\\/:*?"<>|'
    return "".join("_" if ch in bad else ch for ch in name)[:60] or "数据组"
