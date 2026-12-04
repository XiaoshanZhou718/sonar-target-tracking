# -*- coding: utf-8 -*-
"""
核对层 —— 拿 scenario.json 当参考答案，核对"数出来几艘"这件事。

为什么单列一层
    命中率回答的是"真值线上有没有轨迹"，回答不了"是不是多报了一个人"。
    交付时要看的是数量：这个阵里到底几艘潜艇、几艘船，系统报的数对不对。
    参考答案来自仿真场景文件，和算法无关，属于外部标尺。

三个口径，逐阵算
    数量   参考 N_ref（scenario 里 enable=true 的目标） vs 检出 N_det
           同一目标被切成两段会虚高，所以先合并碎片再数
    目标   每个真值目标是否被跟住（覆盖率 ≥ min_cov），按船型分开统计
    轨迹   每条轨迹是否认领到某个真值，认领不上的就是虚警

口径定义写死在这里，报告和界面只读结果，不各算各的。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# 船型：英文键 → 中文名。scenario 里出现新类型时按原样显示。
VESSEL_CN = {
    "submarine": "潜艇",
    "fishing_boat": "渔船",
    "surface_combatant": "水面舰",
    "merchant": "商船",
    "torpedo": "鱼雷",
    "unknown": "未知",
}
SUB = "submarine"

# 判定门槛（改这里会影响全系统的"对不对"结论）
MIN_COV = 0.30      # 目标被算"跟住"的最低覆盖率
TRACK_TOL = 2.0     # 轨迹落在真值 ±2 列内算压上（0.5°/列 → ±1°）
MERGE_TOL = 2.5     # 两条轨迹判定为同一目标的方位容差
MERGE_GAP = 15      # 断帧不超过这么多帧仍算同一目标


# ------------------------------------------------------------------ 读参考

def load_scenario(path) -> dict | None:
    """读仿真场景文件。读不了就当没有参考，不抛异常。"""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        try:
            d = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            return None
    return d if isinstance(d, dict) else None


def scene_ref(scn: dict | None) -> dict | None:
    """
    把场景文件折算成"应该有几艘"。
    只认 enable=true 的目标 —— 关掉的目标不发声，不该算进参考。
    """
    if not scn:
        return None
    tg = scn.get("targets") or []
    items = []
    for t in tg:
        if not isinstance(t, dict) or not t.get("enable", True):
            continue
        vt = str(t.get("vessel_type") or "unknown")
        items.append({"name": str(t.get("name") or "—"),
                      "type": vt, "cn": VESSEL_CN.get(vt, vt)})
    if not items:
        return None
    by_type: dict[str, int] = {}
    for it in items:
        by_type[it["cn"]] = by_type.get(it["cn"], 0) + 1
    n_sub = sum(1 for it in items if it["type"] == SUB)
    return {
        "total": len(items),
        "n_sub": n_sub,
        "n_ship": len(items) - n_sub,
        "by_type": by_type,
        "targets": items,
        "duration_s": scn.get("duration_s"),
        "beamformer": scn.get("beamformer_mode"),
        "seed": scn.get("master_seed"),
    }


def ref_for_names(ref: dict | None, names) -> list[dict]:
    """把真值列（names）逐列配上船型；对不上名的标"未知"。"""
    if not ref:
        return [{"name": nm, "type": "unknown", "cn": "未知"} for nm in names]
    m = {it["name"]: it for it in ref["targets"]}
    out = []
    for nm in names:
        it = m.get(str(nm))
        out.append({"name": str(nm),
                    "type": it["type"] if it else "unknown",
                    "cn": it["cn"] if it else "未知"})
    return out


# ------------------------------------------------------------------ 碎片合并

def _cdist(a, b, n_ang):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return np.minimum(d, n_ang - d)


def merge_fragments(tracks, n_ang: int = 720, tol: float = MERGE_TOL,
                    max_gap: int = MERGE_GAP):
    """
    同一目标被遮挡/断帧切成两段时，数量会虚高。这里按"方位连续"并回去。

    判据
        · 有共同帧：共同帧上方位差中位数 ≤ tol，且 80% 的帧都在 2×tol 内
        · 无共同帧：间隔 ≤ max_gap 帧，且断口两侧外推的方位差 ≤ 2×tol
    返回 (合并后的轨迹列表, 并掉的条数)
    """
    tracks = [t for t in tracks if len(t.get("t", [])) > 0]
    n = len(tracks)
    if n < 2:
        return list(tracks), 0

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        ti = np.asarray(tracks[i]["t"])
        ci = np.asarray(tracks[i]["c"], float)
        for j in range(i + 1, n):
            tj = np.asarray(tracks[j]["t"])
            cj = np.asarray(tracks[j]["c"], float)
            common = np.intersect1d(ti, tj)
            if len(common) >= 3:
                ai = np.interp(common, ti, ci)
                aj = np.interp(common, tj, cj)
                d = _cdist(ai, aj, n_ang)
                if np.median(d) <= tol and np.mean(d <= 2 * tol) >= 0.8:
                    union(i, j)
                continue
            # 无（或极少）共同帧：看断口是否接得上
            lo = int(max(ti.min(), tj.min()))
            hi = int(min(ti.max(), tj.max()))
            if hi >= lo:
                continue                      # 有大段时间重叠却不共帧，说明是两条
            gap = int(min(abs(ti.max() - tj.min()), abs(tj.max() - ti.min())))
            if gap > max_gap:
                continue
            # 用线性外推把两条都拉到断口中点比方位
            mid = (min(ti.max(), tj.max()) + max(ti.min(), tj.min())) / 2.0
            mid = float(np.clip(mid, 0, n_ang))
            a = np.interp(mid, ti, ci)
            b = np.interp(mid, tj, cj)
            if float(_cdist(a, b, n_ang)) <= 2 * tol:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)

    merged = []
    for _, idxs in sorted(groups.items()):
        if len(idxs) == 1:
            merged.append(tracks[idxs[0]])
            continue
        t = np.concatenate([np.asarray(tracks[k]["t"]) for k in idxs])
        c = np.concatenate([np.asarray(tracks[k]["c"], float) for k in idxs])
        order = np.argsort(t, kind="stable")
        t, c = t[order], c[order]
        ut, inv = np.unique(t, return_inverse=True)
        if len(ut) < len(t):                   # 同帧重复取均值
            uc = np.array([c[inv == g].mean() for g in range(len(ut))])
        else:
            uc = c
        m = dict(tracks[idxs[0]])
        m["t"], m["c"] = ut, uc
        m["n_merged"] = len(idxs)
        merged.append(m)
    return merged, n - len(merged)


# ------------------------------------------------------------------ 逐阵核对

def verify_case(tracks, truth_col, names, ref: dict | None, n_ang: int = 720,
                tol: float = TRACK_TOL, min_cov: float = MIN_COV) -> dict | None:
    """
    一个阵的核对结果。没有参考（没 scenario）返回 None。

    tracks 用最终出图的轨迹；truth_col 为 (帧, 目标) 的真值列号。
    """
    if not ref:
        return None

    merged, n_frag = merge_fragments(tracks, n_ang)
    n_det = len(merged)
    n_ref = int(ref["total"])
    diff = n_det - n_ref

    types = ref_for_names(ref, list(names) if names is not None else [])

    # ---- 目标级：每个真值目标有多少帧被轨迹压住（复用统一口径）----
    rec = [0.0] * len(names) if names is not None else []
    if truth_col is not None and len(rec):
        T = truth_col.shape[0]
        all_t = np.concatenate([np.asarray(t["t"]) for t in merged]) if merged else np.empty(0, int)
        all_c = np.concatenate([np.asarray(t["c"], float) for t in merged]) if merged else np.empty(0)
        for j in range(len(names)):
            hit = 0
            for k in range(T):
                sel = all_c[all_t == k]
                if len(sel) and float(_cdist(sel, truth_col[k, j], n_ang).min()) <= tol:
                    hit += 1
            rec[j] = hit / T

    targets = []
    for j, tp in enumerate(types):
        r = rec[j] if j < len(rec) else 0.0
        targets.append({"name": tp["name"], "type": tp["type"], "cn": tp["cn"],
                        "recall": round(float(r), 4), "hit": bool(r >= min_cov)})

    # ---- 轨迹级：每条轨迹认领一个目标；认领不上的算虚警 ----
    cov = np.zeros((n_det, max(len(names), 1)))
    if truth_col is not None and len(names) and n_det:
        for i, tr in enumerate(merged):
            t = np.asarray(tr["t"])
            c = np.asarray(tr["c"], float)
            for j in range(len(names)):
                cov[i, j] = float(np.mean(_cdist(c, truth_col[t, j], n_ang) <= tol))

    false_tracks = []
    if n_det:
        best = cov.argmax(1)
        bestv = cov.max(1)
        for i, tr in enumerate(merged):
            if bestv[i] < min_cov:
                false_tracks.append({
                    "n_frame": int(len(tr["t"])),
                    "t0": int(np.min(tr["t"])), "t1": int(np.max(tr["t"])),
                    "best_cov": round(float(bestv[i]), 3),
                    "nearest": (types[int(best[i])]["name"] if len(types) else "—"),
                })
        assigned = {}
        for i in range(n_det):
            if bestv[i] >= min_cov:
                assigned.setdefault(int(best[i]), []).append(i)
        for j, tp in enumerate(targets):
            tp["owner_tracks"] = len(assigned.get(j, []))

    n_hit = sum(1 for t in targets if t["hit"])
    n_miss = len(targets) - n_hit
    n_fp = len(false_tracks)

    hit_sub = sum(1 for t in targets if t["hit"] and t["type"] == SUB)
    hit_ship = sum(1 for t in targets if t["hit"] and t["type"] != SUB)
    hit_fishing = sum(1 for t in targets if t["hit"] and t["cn"] == "渔船")
    hit_surface = sum(1 for t in targets if t["hit"] and t["cn"] == "水面舰")

    ref_sub = int(ref["n_sub"])
    ref_ship = int(ref["n_ship"])
    # 按船型拆开，报表要逐阵写"潜艇几艘、渔船几艘"，不能只给一个合计数
    by_cn = ref["by_type"]
    ref_fishing = int(by_cn.get("渔船", 0))
    ref_surface = int(by_cn.get("水面舰", 0))
    ref_other = max(0, int(ref["total"]) - ref_sub - ref_fishing - ref_surface)

    # 综合准确率：把"多报的轨迹"和"漏掉的目标"都算成错，按参考艘数归一
    acc = 1.0 - (n_fp + n_miss) / max(n_ref, 1)
    acc = float(min(1.0, max(0.0, acc)))

    if diff == 0 and n_fp == 0 and n_miss == 0:
        verdict = "一致"
    elif diff == 0:
        verdict = "数量对·归属错"
    elif diff > 0:
        verdict = f"多检 {diff} 条"
    else:
        verdict = f"漏检 {-diff} 艘"

    notes = []
    if n_frag:
        notes.append(f"合并 {n_frag} 段碎片")
    if ref_sub and hit_sub < ref_sub:
        missed = [t["name"] for t in targets if t["type"] == SUB and not t["hit"]]
        notes.append("潜艇未跟住：" + "、".join(missed))
    if n_fp:
        notes.append(f"{n_fp} 条轨迹对不上任何真值（见误检列）")

    return {
        "ref_total": n_ref, "ref_sub": ref_sub, "ref_ship": ref_ship,
        "ref_fishing": ref_fishing, "ref_surface": ref_surface, "ref_other": ref_other,
        "ref_by_type": ref["by_type"],
        "det_raw": len(tracks), "det_total": n_det, "n_frag_merged": n_frag,
        "count_diff": diff, "count_ok": bool(diff == 0),
        "hit_total": n_hit, "miss_total": n_miss, "n_fp": n_fp,
        "hit_sub": hit_sub, "hit_ship": hit_ship,
        "hit_fishing": hit_fishing, "hit_surface": hit_surface,
        "sub_recall": (hit_sub / ref_sub) if ref_sub else None,
        "ship_recall": (hit_ship / ref_ship) if ref_ship else None,
        "acc": round(acc, 4), "verdict": verdict,
        "targets": targets, "false_tracks": false_tracks,
        "note": "；".join(notes),
    }


# ------------------------------------------------------------------ 批量汇总

def summarize(results) -> dict:
    """整批一句结论：多少阵、多少阵数量对上、潜艇漏了几艘。"""
    cases = 0
    ok = 0
    n_ref = n_det = 0
    ref_sub = hit_sub = 0
    ref_fishing = hit_fishing = 0
    ref_surface = hit_surface = 0
    ref_other = 0
    fp = miss = 0
    have = False
    for r in results:
        for c in r.cases:
            v = getattr(c, "verify", None)
            if not v:
                continue
            have = True
            cases += 1
            ok += 1 if v["count_ok"] else 0
            n_ref += v["ref_total"]
            n_det += v["det_total"]
            ref_sub += v["ref_sub"]
            hit_sub += v["hit_sub"]
            ref_fishing += v.get("ref_fishing", 0)
            hit_fishing += v.get("hit_fishing", 0)
            ref_surface += v.get("ref_surface", 0)
            hit_surface += v.get("hit_surface", 0)
            ref_other += v.get("ref_other", 0)
            fp += v["n_fp"]
            miss += v["miss_total"]
    if not have:
        return {"has_ref": False}
    return {
        "has_ref": True, "n_cases": cases, "n_ok": ok,
        "strict_acc": round(ok / cases, 4),
        "ref_total": n_ref, "det_total": n_det,
        "ref_sub": ref_sub, "hit_sub": hit_sub,
        "ref_fishing": ref_fishing, "hit_fishing": hit_fishing,
        "ref_surface": ref_surface, "hit_surface": hit_surface,
        "ref_other": ref_other,
        "sub_recall": round(hit_sub / ref_sub, 4) if ref_sub else None,
        "n_fp": fp, "n_miss": miss,
        "acc": round(max(0.0, 1 - (fp + miss) / max(n_ref, 1)), 4),
    }
