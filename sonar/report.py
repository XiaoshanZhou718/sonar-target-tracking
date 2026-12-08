# -*- coding: utf-8 -*-
"""
汇报层 —— 把结构化结果写成 Excel 输出报告。

六个工作表，对应六种看数据的方式
    批次概览   一眼看这批有没有问题（按组一行）
    数量核对   参考答案 vs 系统检出，逐阵对账（最先被问到的一张表）
    目标明细   逐目标指标，可筛选可排序（出报告时直接抄这张表）
    异常清单   需要人跟进的条目，按严重程度排序
    数据体检   输入本身的问题，和算法无关
"""
from __future__ import annotations

import csv
import datetime as _dt
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
HEAD_FONT = Font(color="FFFFFF", bold=True, size=10.5)
TITLE_FONT = Font(bold=True, size=14, color="1F4E79")
NOTE_FONT = Font(size=9, color="595959")
THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center")
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)

FILL_BAD = PatternFill("solid", fgColor="FFC7CE")
FILL_WARN = PatternFill("solid", fgColor="FFEB9C")
FILL_OK = PatternFill("solid", fgColor="E2EFDA")
FONT_BAD = Font(color="9C0006", bold=True)
FONT_WARN = Font(color="9C6500")

LEVEL_ORDER = {"严重": 0, "提示": 1, "正常": 2}


def _labels(results) -> dict:
    """
    每组的显示名。同一批里十几个包都叫 spectrum_terrain.npz 时，
    列表里全是同一个名字没法看，重名就改用所在文件夹名。
    """
    cnt = {}
    for r in results:
        cnt[r.name] = cnt.get(r.name, 0) + 1
    out = {}
    for r in results:
        if cnt[r.name] > 1:
            nm = Path(r.root).name or r.name
            if nm in out.values():                       # 文件夹也重名时补序号
                nm = f"{nm}·{len([1 for v in out.values() if v.startswith(nm)]) + 1}"
            out[id(r)] = nm
        else:
            out[id(r)] = r.name
    return out

def _sheet(wb, title, headers, widths, first=False):
    ws = wb.active if first else wb.create_sheet()
    ws.title = title
    for i, (h, w) in enumerate(zip(headers, widths), start=1):
        c = ws.cell(row=1, column=i, value=h)
        c.fill, c.font, c.alignment, c.border = HEAD_FILL, HEAD_FONT, CENTER, BORDER
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"
    return ws


def _put(ws, r, values, aligns=None, fills=None):
    for i, v in enumerate(values, start=1):
        c = ws.cell(row=r, column=i, value=v)
        c.border = BORDER
        c.font = Font(size=10)
        c.alignment = (aligns or {}).get(i, LEFT)
        if fills and i in fills:
            c.fill = fills[i]


def write_workbook(results, path, batch_name: str = "", params=None) -> Path:
    """results: [DatasetResult]；写一个多 sheet 的 xlsx。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    lab = _labels(results)

    # ---------------- 1. 批次概览 ----------------
    ws = _sheet(wb, "批次概览",
                ["数据组", "目录", "阵数", "每阵目标", "参考(阵·艘)", "检出(阵·条)",
                 "计数一致", "一致阵数", "轨迹数", "严重", "提示", "耗时(s)", "状态", "输出目录"],
                [20, 26, 6, 16, 11, 11, 10, 10, 8, 6, 6, 9, 8, 24], first=True)
    ws.insert_rows(1, 5)
    ws["A1"] = f"声呐弱目标轨迹提取 · 输出报告"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = f"批次：{batch_name or '未命名'}　　生成时间：{_dt.datetime.now():%Y-%m-%d %H:%M}"
    ws["A2"].font = NOTE_FONT
    if params is not None:
        ws["A3"] = f"参数：{params.label()}"
        ws["A3"].font = NOTE_FONT
    ws["A4"] = ("口径：参考＝scenario.json 里实际放的目标数，同一个包的每个阵都按同一份场景算，"
                "所以「参考/检出」按 阵×艘 累计（4 阵 × 4 艘 = 16 阵·艘，指的是「4 个阵各看到 4 艘」，"
                "不是 16 条不同的船）；计数一致＝逐阵「检出条数 == 参考艘数」的比例。")
    ws["A4"].font = NOTE_FONT
    ws["A5"] = ("级别：严重＝少报、潜艇没跟住、目标漏检，交付前必须处理；"
                "提示＝多报、虚警、碎片、部分可分辨，人看一眼确认即可。")
    ws["A5"].font = NOTE_FONT
    ws.freeze_panes = "A7"

    r = 7
    tot = dict(case=0, trk=0, bad=0, warn=0, sec=0.0, ref=0, det=0, ok=0, cmp=0,
               hit=0, uniq=0)
    for res in results:
        an = res.anomalies()
        n_bad = sum(1 for a in an if a["level"] == "严重")
        n_warn = sum(1 for a in an if a["level"] == "提示")
        vs = res.verify_summary()
        n_ref = vs.get("ref_total", 0)
        n_det = vs.get("det_total", 0)
        n_cmp = vs.get("n_cases", 0)
        n_ok = vs.get("n_ok", 0)
        n_case = max(len(res.cases), 1)
        if n_cmp:
            n_sub = vs.get("ref_sub", 0) // n_cmp
            n_fish = vs.get("ref_fishing", 0) // n_cmp
            n_surf = vs.get("ref_surface", 0) // n_cmp
            n_oth = vs.get("ref_other", 0) // n_cmp
            parts = []
            if n_sub:
                parts.append(f"潜{n_sub}")
            if n_fish:
                parts.append(f"渔{n_fish}")
            if n_surf:
                parts.append(f"舰{n_surf}")
            if n_oth:
                parts.append(f"其他{n_oth}")
            per_txt = f"{n_ref // n_cmp}（{' '.join(parts) or '—'}）"
        else:
            per_txt = (f"{res.n_targets // n_case}（无参考）" if res.n_targets else "—")
        tot["case"] += len(res.cases)
        tot["trk"] += res.n_tracks
        tot["bad"] += n_bad
        tot["warn"] += n_warn
        tot["sec"] += res.elapsed
        tot["ref"] += n_ref
        tot["det"] += n_det
        tot["ok"] += n_ok
        tot["cmp"] += n_cmp
        tot["hit"] += vs.get("hit_total", 0)
        # 去重口径：一个包里同一批目标在几个阵里都出现，只算一次
        tot["uniq"] += (n_ref // n_cmp) if n_cmp else (res.n_targets // n_case)
        status = "失败" if res.error else ("缓存" if res.cached else "完成")
        rate = (n_ok / n_cmp) if n_cmp else None
        fills = {13: FILL_BAD} if res.error else None
        if not fills and rate is not None and rate < 1.0:
            fills = {7: FILL_WARN}
        _put(ws, r,
             [lab[id(res)], res.root, len(res.cases), per_txt,
              (n_ref or "—"), (n_det or "—"),
              (rate if rate is not None else "—"),
              (f"{n_ok}/{n_cmp}" if n_cmp else "—"),
              res.n_tracks, n_bad, n_warn, round(res.elapsed, 1), status,
              (res.error or res.out_dir)],
             aligns={3: CENTER, 4: CENTER, 5: CENTER, 6: CENTER, 7: CENTER,
                     8: CENTER, 9: CENTER, 10: CENTER, 11: CENTER, 12: CENTER,
                     13: CENTER},
             fills=fills)
        if rate is not None:
            ws.cell(row=r, column=7).number_format = "0.0%"
        r += 1

    ws.cell(row=r, column=1, value="合计").font = Font(bold=True, size=10)
    for col, v in [(3, tot["case"]),
                   (4, (f"去重 {tot['uniq']} 艘 / {len(results)} 包" if tot["uniq"] else "—")),
                   (5, tot["ref"]), (6, tot["det"]),
                   (7, (tot["ok"] / tot["cmp"] if tot["cmp"] else "—")),
                   (8, (f"{tot['ok']}/{tot['cmp']}" if tot["cmp"] else "—")),
                   (9, tot["trk"]), (10, tot["bad"]), (11, tot["warn"]),
                   (12, round(tot["sec"], 1))]:
        c = ws.cell(row=r, column=col, value=v)
        c.font = Font(bold=True, size=10)
        c.alignment = CENTER
    if tot["cmp"]:
        ws.cell(row=r, column=7).number_format = "0.0%"
    for i in range(1, 15):
        ws.cell(row=r, column=i).fill = PatternFill("solid", fgColor="DDEBF7")
        ws.cell(row=r, column=i).border = BORDER

    # ---------------- 2. 数量核对 ----------------
    ws_v = _sheet(wb, "数量核对",
                  ["数据组", "阵", "参考合计", "潜艇", "渔船", "水面舰", "其他",
                   "检出", "差", "判定", "跟住目标", "潜艇跟住", "渔船跟住",
                   "虚警", "计数准确率", "说明"],
                  [18, 6, 9, 6, 6, 7, 6, 6, 5, 14, 9, 9, 9, 6, 10, 44])
    r = 2
    sum_ref = sum_det = sum_ok = sum_fp = sum_miss = 0
    sum_cases = 0
    sum_hsub = sum_rsub = sum_hfish = sum_rfish = 0
    sum_hsurf = sum_rsurf = sum_hit = 0
    for res in results:
        for c in res.cases:
            v = c.verify
            if not v:
                _put(ws_v, r, [lab[id(res)], c.name, "—", "—", "—", "—", "—",
                               c.n_final, "—", "无场景参考", "—", "—", "—", "—", "—",
                               "这一组没有 scenario.json，只能看命中率"],
                     aligns={2: CENTER, 3: CENTER, 4: CENTER, 5: CENTER, 6: CENTER,
                             7: CENTER, 8: CENTER, 9: CENTER, 10: CENTER,
                             11: CENTER, 12: CENTER, 13: CENTER, 14: CENTER,
                             15: CENTER},
                     fills={10: FILL_WARN})
                r += 1
                continue
            sum_cases += 1
            sum_ref += v["ref_total"]
            sum_det += v["det_total"]
            sum_ok += 1 if v["count_ok"] else 0
            sum_fp += v["n_fp"]
            sum_miss += v["miss_total"]
            sum_hsub += v["hit_sub"]
            sum_rsub += v["ref_sub"]
            sum_hit += v["hit_total"]
            sum_hfish += v.get("hit_fishing", 0)
            sum_rfish += v.get("ref_fishing", 0)
            sum_hsurf += v.get("hit_surface", 0)
            sum_rsurf += v.get("ref_surface", 0)
            if v["count_ok"] and v["n_fp"] == 0 and v["miss_total"] == 0:
                fl = FILL_OK
            elif v["count_diff"] < 0:
                fl = FILL_BAD
            else:
                fl = FILL_WARN
            _put(ws_v, r, [lab[id(res)], c.name, v["ref_total"], v["ref_sub"],
                           v.get("ref_fishing", 0), v.get("ref_surface", 0),
                           v.get("ref_other", 0),
                           v["det_total"], v["count_diff"], v["verdict"],
                           f'{v["hit_total"]}/{v["ref_total"]}',
                           f'{v["hit_sub"]}/{v["ref_sub"]}',
                           f'{v.get("hit_fishing", 0)}/{v.get("ref_fishing", 0)}',
                           v["n_fp"], v["acc"], v["note"] or "—"],
                 aligns={2: CENTER, 3: CENTER, 4: CENTER, 5: CENTER, 6: CENTER,
                         7: CENTER, 8: CENTER, 9: CENTER, 10: CENTER,
                         11: CENTER, 12: CENTER, 13: CENTER, 14: CENTER, 15: CENTER},
                 fills={10: fl})
            ws_v.cell(row=r, column=15).number_format = "0.0%"
            r += 1

    if sum_cases:
        _put(ws_v, r, ["合计", f"{sum_cases} 阵", sum_ref, sum_rsub, sum_rfish,
                       sum_rsurf, max(0, sum_ref - sum_rsub - sum_rfish - sum_rsurf),
                       sum_det, sum_det - sum_ref,
                       f"一致 {sum_ok}/{sum_cases} 阵",
                       f"{sum_hit}/{sum_ref}",
                       f"{sum_hsub}/{sum_rsub}", f"{sum_hfish}/{sum_rfish}", sum_fp,
                       max(0.0, 1 - (sum_fp + sum_miss) / max(sum_ref, 1)),
                       f"漏检 {sum_miss} 艘，虚警 {sum_fp} 条"],
             aligns={2: CENTER, 3: CENTER, 4: CENTER, 5: CENTER, 6: CENTER,
                     7: CENTER, 8: CENTER, 9: CENTER, 10: CENTER, 11: CENTER,
                     12: CENTER, 13: CENTER, 14: CENTER, 15: CENTER},
             fills={i: PatternFill("solid", fgColor="DDEBF7") for i in range(1, 17)})
        ws_v.cell(row=r, column=15).number_format = "0.0%"
    ws_v.auto_filter.ref = f"A1:P{max(r - 1, 2)}"

    # ---------------- 3. 目标明细 ----------------
    ws2 = _sheet(wb, "目标明细",
                 ["数据组", "阵", "目标", "船型", "命中率", "方位偏差(px)", "真值帧数",
                  "判定", "轨迹数", "自动剔除", "伴生剔除", "人工删除", "画法", "备注"],
                 [20, 8, 12, 8, 10, 13, 10, 14, 9, 10, 10, 10, 8, 40])
    r = 2
    for res in results:
        for c in res.cases:
            tmap = {}
            if c.verify:
                tmap = {t["name"]: t["cn"] for t in c.verify["targets"]}
            if not c.metrics:
                _put(ws2, r, [lab[id(res)], c.name, "—", "—", "—", "—", c.n_t, "无真值未评估",
                              c.n_final, c.n_auto, c.n_ghost, c.n_manual, c.mode,
                              "；".join(c.warnings) or "无真值，仅自检"],
                     aligns={2: CENTER, 4: CENTER, 5: CENTER, 6: CENTER, 7: CENTER,
                             8: CENTER, 9: CENTER, 10: CENTER, 11: CENTER,
                             12: CENTER, 13: CENTER},
                     fills={8: FILL_WARN})
                r += 1
                continue
            for m in c.metrics:
                rec = m.get("recall")
                err = m.get("err_px")
                if rec is None:
                    judge, fl = "未评估", None
                elif rec >= 0.85:
                    judge, fl = "完整提取", FILL_OK
                elif rec >= 0.5:
                    judge, fl = "部分可分辨", FILL_WARN
                else:
                    judge, fl = "漏检", FILL_BAD
                note = ""
                if rec is not None and rec < 0.5:
                    note = "与邻目标同波束或交叉吞并，单帧无局部极大"
                _put(ws2, r, [lab[id(res)], c.name, m["target"], tmap.get(m["target"], "—"),
                              (float(rec) if rec is not None else "—"),
                              (float(err) if isinstance(err, (int, float)) else "—"),
                              m.get("n_frame", c.n_t), judge,
                              c.n_final, c.n_auto, c.n_ghost, c.n_manual, c.mode, note],
                     aligns={2: CENTER, 3: CENTER, 4: CENTER, 5: CENTER, 6: CENTER,
                             7: CENTER, 8: CENTER, 9: CENTER, 10: CENTER,
                             11: CENTER, 12: CENTER, 13: CENTER},
                     fills={8: fl} if fl else None)
                ws2.cell(row=r, column=5).number_format = "0.0%"
                ws2.cell(row=r, column=6).number_format = "0.00"
                if rec is not None and rec < 0.5:
                    ws2.cell(row=r, column=5).font = FONT_BAD
                r += 1
    ws2.auto_filter.ref = f"A1:N{max(r-1, 1)}"

    # ---------------- 4. 异常清单 ----------------
    ws3 = _sheet(wb, "异常清单",
                 ["级别", "数据组", "阵", "目标", "类型", "说明", "处理建议"],
                 [8, 20, 8, 12, 16, 46, 46])
    rows = []
    lab = _labels(results)
    for res in results:
        for a in res.anomalies():
            rows.append([a["level"], lab[id(res)], a["case"], a["target"],
                         a["kind"], a["detail"], a["advice"]])
    rows.sort(key=lambda x: LEVEL_ORDER.get(x[0], 9))
    for i, row in enumerate(rows, start=2):
        fl = FILL_BAD if row[0] == "严重" else (FILL_WARN if row[0] == "提示" else None)
        _put(ws3, i, row, aligns={1: CENTER, 3: CENTER, 4: CENTER},
             fills={1: fl} if fl else None)
    if not rows:
        _put(ws3, 2, ["—", "全部数据组", "—", "—", "无异常", "本批未发现漏检、碎片或数据问题", "—"])
    ws3.auto_filter.ref = f"A1:G{max(len(rows)+1, 2)}"

    # ---------------- 5. 数据体检 ----------------
    ws4 = _sheet(wb, "数据体检",
                 ["数据组", "阵", "形状(帧×列)", "dtype", "中位数(dB)", "P1", "P99", "问题"],
                 [20, 8, 16, 10, 12, 9, 9, 52])
    r = 2
    for res in results:
        cases = res.health.get("cases", {})
        issues = res.health.get("issues", [])
        if not cases:
            _put(ws4, r, [lab[id(res)], "—", "—", "—", "—", "—", "—",
                          "；".join(i["text"] for i in issues) or "无强度数据（截图输入）"],
                 aligns={2: CENTER})
            r += 1
            continue
        rel = [i for i in issues if i["level"] == "warn"]
        for idx, info in cases.items():
            note = "；".join(i["text"] for i in rel if f"阵{idx}" in i["text"])
            _put(ws4, r, [lab[id(res)], f"阵{idx}",
                          f"{info['shape'][0]}×{info['shape'][1]}" if len(info.get("shape", ())) == 2 else str(info.get("shape")),
                          info.get("dtype", ""), info.get("median_db", ""),
                          info.get("p1", ""), info.get("p99", ""), note or "正常"],
                 aligns={2: CENTER, 3: CENTER, 4: CENTER, 5: CENTER, 6: CENTER, 7: CENTER},
                 fills={8: FILL_WARN} if note else None)
            r += 1
        for i in issues:
            if i["level"] == "error":
                _put(ws4, r, [lab[id(res)], "—", "—", "—", "—", "—", "—", i["text"]],
                     aligns={2: CENTER}, fills={8: FILL_BAD})
                r += 1

    wb.save(path)
    return path


def write_csv(results, path) -> Path:
    """兼容旧流程：逐目标一行的平表。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    lab = _labels(results)
    for res in results:
        for c in res.cases:
            v = c.verify or {}
            common = dict(dataset=lab[id(res)], case=c.name,
                          ref_total=v.get("ref_total", ""), ref_sub=v.get("ref_sub", ""),
                          ref_fishing=v.get("ref_fishing", ""),
                          ref_surface=v.get("ref_surface", ""),
                          ref_other=v.get("ref_other", ""),
                          det_total=v.get("det_total", ""), count_diff=v.get("count_diff", ""),
                          count_ok=v.get("count_ok", ""),
                          verdict=v.get("verdict", "无场景参考"),
                          hit_total=f'{v.get("hit_total", "")}/{v.get("ref_total", "")}',
                          hit_sub=f'{v.get("hit_sub", "")}/{v.get("ref_sub", "")}',
                          hit_fishing=f'{v.get("hit_fishing", "")}/{v.get("ref_fishing", "")}',
                          n_false=v.get("n_fp", ""), acc=v.get("acc", ""),
                          mode=c.mode, n_track=c.n_final,
                          n_auto=c.n_auto, n_ghost=c.n_ghost, n_manual=c.n_manual)
            if not c.metrics:
                rows.append(dict(target="—", recall="", err_px="", n_frame=c.n_t,
                                 judge="无真值", **common))
            for m in c.metrics:
                rows.append(dict(target=m["target"],
                                 recall=(f"{m['recall']:.4f}" if m.get("recall") is not None else ""),
                                 err_px=(f"{m['err_px']:.2f}" if isinstance(m.get("err_px"), (int, float)) else ""),
                                 n_frame=m.get("n_frame", ""), judge="", **common))
    if rows:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return path
