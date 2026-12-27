# -*- coding: utf-8 -*-
"""构建 ``adtc_v2_lab.html``（自包含单文件，4 标签页 ADTC v2 数学实验室）。

运行方式::

    python build_explorer_v2.py

数据来源（同目录、只读）：

* ``prime_tower_results.json``  —— 实验 1（ADPC-v2 反例击破）与实验 2（素数塔标度）；
* ``inverse_pde_results.json``  —— 实验 3（欠定断层重构）与实验 4（PDE 临界相变）。

精简策略（目标整体 < 260 KB）：

* 实验 1 丢弃 11 个对象的 36 步扩散轨迹（页面不消费），只保留指标标量；
* 实验 2 丢弃 15 次白噪声原始样本数组与主方向计数，只保留均值/标准差/极值统计；
* 实验 3 的 23×23 热力图矩阵与实验 4 的 40 帧场矩阵统一按 **1 位小数** 量化后，
  以 40 进制双字符紧凑编码成字符串（``n = round(v*10) + 400``，字符表 40 个），
  浏览器端解码还原，精度与 1 位小数完全一致，体积约为浮点 JSON 的 40%。

页面严格遵守：唯一外链 Tailwind CDN、全部 UI 颜色走语义主题变量、Canvas 颜色由
``getComputedStyle(document.documentElement)`` 实时解析、监听 ``themechange`` 与
``resize``、最小字号 12px、全简体中文界面与注释。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_PRIME = os.path.join(HERE, "prime_tower_results.json")
SRC_PDE = os.path.join(HERE, "inverse_pde_results.json")
OUT_HTML = os.path.join(HERE, "adtc_v2_lab.html")

# ---- 紧凑编码参数（同时写入页面，供浏览器端解码，保证零硬编码） ----
ALPHA = "0123456789abcdefghijklmnopqrstuvwxyzABCD"   # 40 进制字符表
OFFSET = 400                                         # 平移量，保证编码值非负
SCALE = 10                                           # 1 位小数
BASE = len(ALPHA)
GRID_N = 23


def rnd(v: Any, nd: int = 6) -> float:
    """四舍五入到 nd 位小数。"""
    return round(float(v), nd)


def pack_matrix(mat: List[List[float]]) -> str:
    """把 23×23 矩阵按 1 位小数量化后编码为 40 进制双字符串。"""
    parts: List[str] = []
    for row in mat:
        for v in row:
            n = int(round(float(v) * SCALE)) + OFFSET
            if n < 0 or n >= BASE * BASE:
                raise ValueError("场值超出紧凑编码范围: %r" % (v,))
            parts.append(ALPHA[n // BASE] + ALPHA[n % BASE])
    s = "".join(parts)
    if len(s) != len(mat) * len(mat[0]) * 2:
        raise AssertionError("矩阵尺寸不一致，无法编码")
    return s


# ---------------------------------------------------------------------------
# 数据精简
# ---------------------------------------------------------------------------

def slim_prime(d: Dict[str, Any]) -> Dict[str, Any]:
    """实验 1 & 2 精简。"""
    e1 = d["experiment1_adpc_v2"]
    objects = []
    for key, v in e1["objects"].items():
        m = v["metrics"]
        objects.append({
            "name": key,
            "ADPC_v1": rnd(m["ADPC_v1"], 8),
            "ADPC_v2": rnd(m["ADPC_v2"], 8),
            "H_2D_0": rnd(m["H_2D_0"], 6),
            "lmc_gate_0": rnd(m["lmc_gate_0"], 6),
            "mean_H_2D": rnd(m["mean_H_2D"], 6),
            "mean_lmc_gate": rnd(m["mean_lmc_gate"], 6),
            "mean_FA0": rnd(m["mean_FA0"], 6),
            "E_fin": rnd(m["E_fin"], 6),
            "SL2_PM": rnd(m["SL2_PM"], 5),
            "B_D4": rnd(m["B_D4"], 6),
            "B_mirror_x": rnd(v["B_mirror_x"], 6),
            "anisotropy_lr": rnd(v["anisotropy_lr"], 6),
            "v2_over_v1": rnd(v["v2_over_v1"], 6),
            "dominant_direction": v["dominant_direction"],
            "energy_monotone": bool(v["energy_monotone"]),
            "all_finite": bool(v["all_finite"]),
        })

    e2 = d["experiment2_prime_tower"]
    cal = {}
    for pk, pv in e2["white_noise_calibration"].items():
        stats = {}
        for sk, sv in pv["stats"].items():
            stats[sk] = {
                "mean": rnd(sv["mean"], 6),
                "std": rnd(sv["std"], 6),
                "min": rnd(sv["min"], 6),
                "max": rnd(sv["max"], 6),
            }
        cal[str(pk)] = {
            "p": int(pv["p"]),
            "runs": int(pv["runs"]),
            "stats": stats,
            "mode": pv["dominant_direction_mode"],
        }

    burnside = []
    for pk, bv in e2["burnside"].items():
        burnside.append({
            "p": int(bv["p"]),
            "B_D4_exact": rnd(bv["B_D4_exact"], 10),
            "B_mirror_x_exact": rnd(bv["B_mirror_x_exact"], 10),
            "B_D4_measured": rnd(bv["B_D4_measured"], 6),
            "B_mirror_x_measured": rnd(bv["B_mirror_x_measured"], 6),
            "B_D4_abs_err": rnd(bv["B_D4_abs_err"], 8),
            "B_mirror_x_abs_err": rnd(bv["B_mirror_x_abs_err"], 8),
        })
    burnside.sort(key=lambda b: b["p"])

    scales = {}
    for pk, sv in e2["scales"].items():
        objs = {}
        for oname, ov in sv["objects"].items():
            objs[oname] = {
                "SL2_PM": rnd(ov["SL2_PM"], 5),
                "SL2_Z": rnd(ov["SL2_Z"], 5),
                "B_D4": rnd(ov["B_D4"], 6),
                "B_mirror_x": rnd(ov["B_mirror_x"], 6),
                "anisotropy_lr": rnd(ov["anisotropy_lr"], 6),
                "ADPC_v2": rnd(ov["ADPC_v2"], 6),
                "ADPC_v1": rnd(ov["ADPC_v1"], 6),
                "H_2D_0": rnd(ov["H_2D_0"], 6),
                "mean_lmc_gate": rnd(ov["mean_lmc_gate"], 6),
                "dominant_direction": ov["dominant_direction"],
            }
        scales[str(pk)] = {"p": int(sv["p"]), "objects": objs}

    return {
        "meta": {
            "module": d["meta"]["module"],
            "vmax": d["meta"]["vmax"],
            "steps": d["meta"]["steps"],
            "dt": d["meta"]["dt"],
            "k_half": d["meta"]["k_half"],
            "elapsed_seconds": rnd(d["meta"]["elapsed_seconds"], 3),
            "numpy_version": d["meta"]["numpy_version"],
            "python_version": d["meta"]["python_version"],
        },
        "e1": {
            "p": int(e1["p"]),
            "steps": int(e1["steps"]),
            "dt": e1["dt"],
            "vmax": e1["vmax"],
            "objects": objects,
            "replication_max_abs_dev_vs_v1": e1["replication_max_abs_dev_vs_v1"],
        },
        "e2": {
            "primes": [int(x) for x in e2["primes"]],
            "white_noise_runs": int(e2["white_noise_runs"]),
            "object_names": list(e2["object_names"]),
            "burnside": burnside,
            "scales": scales,
            "cal": cal,
        },
        "assertions": [
            {"name": a["name"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in d["assertions"]
        ],
        "summary": d["assertions_summary"],
    }


def slim_pde(d: Dict[str, Any]) -> Dict[str, Any]:
    """实验 3 & 4 精简。"""
    e3 = d["experiment3_inverse_tomography"]
    exact_fields = {}
    for fk, fv in e3["exact_radon"]["fields"].items():
        exact_fields[fk] = {
            "n_directions": int(fv["n_directions"]),
            "max_abs_error_exact_inverse": fv["max_abs_error_exact_inverse"],
            "max_abs_error_min_norm_full": fv["max_abs_error_min_norm_full"],
            "rel_l2_exact_inverse": fv["rel_l2_exact_inverse"],
        }

    under = []
    for fk, fv in e3["underdetermined"].items():
        rows = []
        for r in fv["rows"]:
            rows.append({
                "k": int(r["k"]),
                "rel_l2_min_norm": r["rel_l2_min_norm"],
                "rel_l2_pocs": r["rel_l2_pocs"],
                "psnr_min_norm": rnd(r["psnr_min_norm"], 4),
                "psnr_pocs": rnd(r["psnr_pocs"], 4),
                "gain_pct": rnd(r["gain_pct"], 4),
                "ghost_dim": int(r["ghost_dim"]),
            })
        under.append({
            "key": fk,
            "order": [int(x) for x in fv["view_order"]],
            "labels": list(fv["view_labels"]),
            "rows": rows,
        })

    snap = {}
    for fk, fv in e3["snapshots"].items():
        ks = sorted(fv.keys(), key=lambda x: int(x))
        entry: Dict[str, Any] = {"orig": pack_matrix(fv[ks[0]]["orig"]), "k": {}}
        for kk in ks:
            entry["k"][str(int(kk))] = {
                "min_norm": pack_matrix(fv[kk]["min_norm"]),
                "pocs": pack_matrix(fv[kk]["pocs"]),
            }
        snap[fk] = entry

    dz = e3["dual_zero_point"]
    dual = {
        "n_vertices": int(dz["n_vertices"]),
        "O1": dz["O1"],
        "O2": dz["O2"],
        "plane_z": dz["plane_z"],
        "scale": dz["scale"],
        "center": dz["center"],
        "max_error": dz["max_error"],
        "mean_error": dz["mean_error"],
        "max_epipolar_residual": dz["max_epipolar_residual"],
        "errors": [rnd(x, 20) for x in dz["errors"]],
    }

    e4 = d["experiment4_nonlinear_pde"]
    pde = {}
    for name, blk in e4.items():
        frames = blk["frames"]
        keys = [k for k in frames[0].keys() if k not in ("t", "field")]
        params = {}
        for pk, pv in blk["params"].items():
            if isinstance(pv, bool):
                params[pk] = pv
            elif isinstance(pv, list):
                params[pk] = [rnd(x, 6) if isinstance(x, float) else x for x in pv]
            elif isinstance(pv, float):
                params[pk] = rnd(pv, 8)
            else:
                params[pk] = pv
        pde[name] = {
            "params": params,
            "n_frames": len(frames),
            "t": [rnd(fr["t"], 6) for fr in frames],
            "series": [{"key": k, "values": [rnd(fr[k], 8) for fr in frames]} for k in keys],
            "fields": [pack_matrix(fr["field"]) for fr in frames],
        }

    return {
        "meta": {
            "module": d["meta"]["module"],
            "p": int(d["meta"]["p"]),
            "grid_size": d["meta"]["grid_size"],
            "value_range": d["meta"]["value_range"],
            "k_list": [int(x) for x in d["meta"]["k_list"]],
            "pocs_steps": int(d["meta"]["pocs_steps"]),
            "pocs_dt": d["meta"]["pocs_dt"],
            "pocs_alpha": d["meta"]["pocs_alpha"],
            "pocs_sigma": d["meta"]["pocs_sigma"],
            "pocs_kappa": d["meta"]["pocs_kappa"],
            "pocs_gamma": d["meta"]["pocs_gamma"],
            "elapsed_seconds": rnd(d["meta"]["elapsed_seconds"], 3),
        },
        "e3": {
            "exact": {
                "n_directions": int(e3["exact_radon"]["n_directions"]),
                "formula": e3["exact_radon"]["formula"],
                "fields": exact_fields,
            },
            "under": under,
            "snap": snap,
            "dual": dual,
        },
        "e4": pde,
        "assertions": [
            {"name": a["name"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in d["assertions"]
        ],
        "summary": d["assertions_summary"],
    }


# ---------------------------------------------------------------------------
# HTML 模板
# ---------------------------------------------------------------------------

BTN_ON = ("border border-[var(--border)] rounded-lg px-3 py-1.5 text-[13px] cursor-pointer "
          "bg-[var(--primary)] text-[var(--primary-foreground)]")
BTN_OFF = ("border border-[var(--border)] rounded-lg px-3 py-1.5 text-[13px] cursor-pointer "
           "bg-[var(--secondary)] text-[var(--secondary-foreground)]")

CARD = "bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-2 min-w-0"
KPI = "bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-1"
MUTED = "text-[12px] text-[var(--muted-foreground)]"


def kpi_card(cid: str, title: str) -> str:
    return (
        '      <div class="%s">\n'
        '        <div class="%s">%s</div>\n'
        '        <div id="%s" class="text-[24px] font-semibold font-mono leading-tight">—</div>\n'
        '        <div id="%ss" class="%s">—</div>\n'
        '      </div>\n' % (KPI, MUTED, title, cid, cid, MUTED)
    )


def chart_card(cid: str, title: str, sub_id: str, height: str, note: str) -> str:
    return (
        '      <div class="%s">\n'
        '        <div class="flex items-baseline justify-between gap-2">\n'
        '          <h2 class="text-[14px] font-semibold">%s</h2>\n'
        '          <span id="%s" class="%s"></span>\n'
        '        </div>\n'
        '        <div class="%s w-full"><canvas id="%s" class="w-full h-full block"></canvas></div>\n'
        '        <p class="%s">%s</p>\n'
        '      </div>\n' % (CARD, title, sub_id, MUTED, height, cid, MUTED, note)
    )


def build_html(data_json: str, main_js: str) -> str:
    parts: List[str] = []
    a = parts.append
    a('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n')
    a('<meta name="viewport" content="width=device-width, initial-scale=1">\n')
    a('<title>ADTC v2 数学实验室 · 素数塔标度 / ADPC-v2 反例击破 / 欠定断层重构 / PDE 临界相变</title>\n')
    a('<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>\n')
    a('</head>\n<body class="bg-[var(--background)] text-[var(--foreground)]">\n')
    a('<main class="max-w-[1440px] mx-auto px-4 py-5 flex flex-col gap-4">\n')

    a('  <header class="flex flex-col gap-1.5">\n')
    a('    <h1 class="text-[22px] font-semibold tracking-tight">ADTC v2 数学实验室 · 四个问题的精确数值证据</h1>\n')
    a('    <p class="text-[13px] text-[var(--muted-foreground)]">数据来自 prime_tower_results.json（实验 1、2）与 '
      'inverse_pde_results.json（实验 3、4），全部数字动态读取自页面内联 JSON；'
      '画布配色由 getComputedStyle(document.documentElement) 实时解析主题变量，'
      '并监听 themechange 与 resize 事件重绘。</p>\n')
    a('  </header>\n')

    a('  <nav class="flex flex-wrap gap-2" aria-label="问题切换">\n')
    for i, t in enumerate([
        "问题 1 · 素数塔数论标度",
        "问题 2 · ADPC-v2 反例击破",
        "问题 3 · 欠定断层重构实验室",
        "问题 4 · PDE 临界相变播放器",
    ], start=1):
        a('    <button id="btnTab%d" type="button" class="%s">%s</button>\n' % (i, BTN_OFF, t))
    a('  </nav>\n')

    # ---------------- 面板 1 ----------------
    a('  <section id="panel1" class="flex flex-col gap-4">\n')
    a('    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">\n')
    a(kpi_card("t1k1", "Ulam 素数螺旋 · 最高素数塔 SL2 峰均比 P/M"))
    a(kpi_card("t1k2", "Rule 30 · 最高素数塔手性比值 A_LR / 白噪声"))
    a(kpi_card("t1k3", "Burnside 闭式 · 实测最大绝对误差"))
    a(kpi_card("t1k4", "伪随机对象 · max|SL2_Z|"))
    a('    </div>\n')
    a('    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">\n')
    a(chart_card("cvT1a", "SL(2, F_p) 峰均比 P/M 随素数塔高度 p 的标度",
                 "t1aSub", "h-[300px]",
                 "实线为确定性对象，虚线为白噪声均值基线；P/M 越大说明 SL(2, F_p) 24 方向谱越尖锐。"))
    a(chart_card("cvT1b", "白噪声实测 B_D4 / B_mirror_x vs 理论闭式",
                 "t1bSub", "h-[300px]",
                 "圆点为 15 次白噪声实测均值（误差棒为标准差），实线为闭式 "
                 "(7p+3)/(8(p+1)) 与 p/(2(p+1))。"))
    a('    </div>\n')
    a(chart_card("cvT1c", "Rule 30 手性攀升：A_LR(Rule 30) / A_LR(白噪声)",
                 "t1cSub", "h-[220px]",
                 "比值随素数塔高度 p 攀升即说明 Rule 30 的左右手性破缺随尺度放大；虚线为白噪声基线 1.0。"))
    a('  </section>\n')

    # ---------------- 面板 2 ----------------
    a('  <section id="panel2" class="flex flex-col gap-4 hidden">\n')
    a('    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">\n')
    a(kpi_card("t2k1", "single_sine_wave · ADPC_v2 相对 v1 降幅"))
    a(kpi_card("t2k2", "rule110_ca · ADPC_v2"))
    a(kpi_card("t2k3", "shock_vortex_field · ADPC_v2"))
    a(kpi_card("t2k4", "random_white_noise · ADPC_v2"))
    a('    </div>\n')
    a(chart_card("cvT2a", "11 类对象 ADPC_v1 vs ADPC_v2 分组柱状对照",
                 "t2aSub", "h-[320px]",
                 "ADPC-v2 在全部 11 类对象上均不高于 v1（v2/v1 < 1），即反例被击破而真结构未被压平。"))
    a('    <div class="%s">\n' % CARD)
    a('      <div class="flex items-baseline justify-between gap-2">\n')
    a('        <h2 class="text-[14px] font-semibold">实验 1 完整对比表（p = 23）</h2>\n')
    a('        <span id="t2tSub" class="%s"></span>\n' % MUTED)
    a('      </div>\n')
    a('      <div class="overflow-x-auto">\n')
    a('        <table class="w-full text-[12px] border-collapse">\n')
    a('          <thead id="t2thead"></thead>\n')
    a('          <tbody id="t2tbody"></tbody>\n')
    a('        </table>\n')
    a('      </div>\n')
    a('    </div>\n')
    a('  </section>\n')

    # ---------------- 面板 3 ----------------
    a('  <section id="panel3" class="flex flex-col gap-4 hidden">\n')
    a('    <div class="%s">\n' % CARD)
    a('      <div class="flex flex-wrap items-center gap-2">\n')
    a('        <span class="%s">对象</span>\n' % MUTED)
    a('        <button id="btnObj0" type="button" class="%s">shock_vortex_field</button>\n' % BTN_OFF)
    a('        <button id="btnObj1" type="button" class="%s">structured_scene</button>\n' % BTN_OFF)
    a('        <span class="%s ml-2">视角数 k</span>\n' % MUTED)
    a('        <button id="btnK4" type="button" class="%s">k = 4</button>\n' % BTN_OFF)
    a('        <button id="btnK8" type="button" class="%s">k = 8</button>\n' % BTN_OFF)
    a('        <button id="btnK12" type="button" class="%s">k = 12</button>\n' % BTN_OFF)
    a('        <button id="btnK24" type="button" class="%s">k = 24</button>\n' % BTN_OFF)
    a('      </div>\n')
    a('      <div class="grid grid-cols-1 md:grid-cols-2 gap-3">\n')
    a('        <div class="border border-[var(--border)] rounded-lg p-2.5 flex flex-col gap-1">\n')
    a('          <div class="%s">双零点对极三角重构 · 最大欧氏误差</div>\n' % MUTED)
    a('          <div id="t3b1" class="text-[18px] font-semibold font-mono">—</div>\n')
    a('          <div id="t3b1s" class="%s">—</div>\n' % MUTED)
    a('        </div>\n')
    a('        <div class="border border-[var(--border)] rounded-lg p-2.5 flex flex-col gap-1">\n')
    a('          <div class="%s">满视角（24 方向）精确逆变换 · 最大绝对误差</div>\n' % MUTED)
    a('          <div id="t3b2" class="text-[18px] font-semibold font-mono">—</div>\n')
    a('          <div id="t3b2s" class="%s">—</div>\n' % MUTED)
    a('        </div>\n')
    a('      </div>\n')
    a('      <div id="t3views" class="%s"></div>\n' % MUTED)
    a('    </div>\n')
    a('    <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">\n')
    a(chart_card("cvT3a", "原图（真值场）", "t3cap1", "h-[260px]", "23×23 周期环面真值场，三图共用同一色标。"))
    a(chart_card("cvT3b", "min_norm 伪逆重构", "t3cap2", "h-[260px]", "仅用 k 个视角的最小范数伪逆解，幽灵维数未被约束。"))
    a(chart_card("cvT3c", "POCS-ADTC 扩散张量重构", "t3cap3", "h-[260px]", "在数据一致性投影之间插入 ADTC 扩散张量先验。"))
    a('    </div>\n')
    a(chart_card("cvT3d", "4 类场在 k = 2..24 的相对 L2 误差相变曲线",
                 "t3dSub", "h-[260px]",
                 "纵轴为对数刻度；k = 24 时满视角精确复原（误差 ≈ 1e-16，图中截断到轴底并以空心点标注）。"))
    a('  </section>\n')

    # ---------------- 面板 4 ----------------
    a('  <section id="panel4" class="flex flex-col gap-4 hidden">\n')
    a('    <div class="%s">\n' % CARD)
    a('      <div class="flex flex-wrap items-center gap-2">\n')
    a('        <span class="%s">模型</span>\n' % MUTED)
    a('        <button id="btnModel0" type="button" class="%s">2D Burgers 激波陡化</button>\n' % BTN_OFF)
    a('        <button id="btnModel1" type="button" class="%s">2D Swift–Hohenberg Turing 斑图</button>\n' % BTN_OFF)
    a('      </div>\n')
    a('      <div class="flex flex-wrap items-center gap-3">\n')
    a('        <label for="rngFrame" class="%s">时间帧</label>\n' % MUTED)
    a('        <input id="rngFrame" type="range" min="0" max="39" step="1" value="0" '
      'class="grow min-w-[180px] accent-[var(--primary)] cursor-pointer">\n')
    a('        <span id="lblFrame" class="text-[13px] font-mono w-[120px] text-right">帧 0</span>\n')
    a('        <button id="btnPlay" type="button" class="%s">▶ 播放演化</button>\n' % BTN_ON)
    a('      </div>\n')
    a('      <div id="t4info" class="%s"></div>\n' % MUTED)
    a('    </div>\n')
    a('    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">\n')
    a(chart_card("cvT4a", "当前帧 23×23 场热力图", "t4aSub", "h-[310px]",
                 "色标固定为该模型全 40 帧的取值范围，便于观察演化。"))
    a(chart_card("cvT4b", "多序参量临界跃迁（点击曲线跳转到对应帧）", "t4bSub", "h-[310px]",
                 "各序参量按自身极值归一化后同轴绘制；竖直游标与左侧热力图同步。"))
    a('    </div>\n')
    a('    <div class="%s">\n' % CARD)
    a('      <h2 class="text-[14px] font-semibold">当前帧序参量读数</h2>\n')
    a('      <div id="t4read" class="grid grid-cols-2 md:grid-cols-4 gap-2 text-[12px]"></div>\n')
    a('    </div>\n')
    a('  </section>\n')

    # ---------------- 断言自检 ----------------
    a('  <section class="%s">\n' % CARD)
    a('    <div class="flex items-baseline justify-between gap-2">\n')
    a('      <h2 class="text-[14px] font-semibold">断言自检（实验 1–4）</h2>\n')
    a('      <span id="assertSum" class="%s"></span>\n' % MUTED)
    a('    </div>\n')
    a('    <div id="assertList" class="flex flex-col gap-1.5 text-[12px]"></div>\n')
    a('  </section>\n')

    a('</main>\n')
    a('<script id="adtc-v2-data" type="application/json">__ADTC_V2_DATA__</script>\n')
    a('<script>\n__ADTC_V2_MAIN_JS__\n</script>\n')
    a('</body>\n</html>\n')

    html = "".join(parts)
    html = html.replace("__ADTC_V2_DATA__", data_json)
    html = html.replace("__ADTC_V2_MAIN_JS__", main_js)
    return html


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> None:
    with open(SRC_PRIME, encoding="utf-8") as f:
        d1 = json.load(f)
    with open(SRC_PDE, encoding="utf-8") as f:
        d2 = json.load(f)

    payload = {
        "enc": {"alpha": ALPHA, "off": OFFSET, "scale": SCALE, "base": BASE, "n": GRID_N},
        "prime": slim_prime(d1),
        "pde": slim_pde(d2),
    }

    # 交叉校验：闭式 (7p+3)/(8(p+1)) 与 p/(2(p+1)) 必须与 Burnside 精确值一致
    dev = 0.0
    for b in payload["prime"]["e2"]["burnside"]:
        p = b["p"]
        dev = max(dev,
                  abs((7 * p + 3) / (8.0 * (p + 1)) - b["B_D4_exact"]),
                  abs(p / (2.0 * (p + 1)) - b["B_mirror_x_exact"]))
    if dev > 1e-9:
        raise AssertionError("闭式与 Burnside 精确值不一致: %r" % dev)

    # allow_nan=False：一旦出现非有限浮点立即抛错（断言文案里的 "NaN/Inf" 字样属于正常文本）
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    main_js = MAIN_JS
    html = build_html(data_json, main_js)

    with open(OUT_HTML, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)

    size = os.path.getsize(OUT_HTML)
    print("[build] 输出 %s" % OUT_HTML)
    print("[build] 内联 JSON %d 字节（%.1f KB）" % (len(data_json.encode("utf-8")),
                                              len(data_json.encode("utf-8")) / 1024.0))
    print("[build] HTML 总大小 %d 字节（%.1f KB），目标 < 260 KB" % (size, size / 1024.0))
    print("[build] 实验 1 对象数 %d，实验 2 素数 %s" % (
        len(payload["prime"]["e1"]["objects"]), payload["prime"]["e2"]["primes"]))
    for name, blk in payload["pde"]["e4"].items():
        print("[build] 实验 4 %-18s 帧数 %d，序参量 %s" % (
            name, blk["n_frames"], [s["key"] for s in blk["series"]]))
    print("[build] 闭式 vs Burnside 精确值最大偏差 %.3e" % dev)
    if size >= 260 * 1024:
        raise AssertionError("HTML 体积超出 260 KB 目标")


# ---------------------------------------------------------------------------
# 页面主脚本（ES5 风格，全部注释为简体中文）
# ---------------------------------------------------------------------------

MAIN_JS = r"""
(function () {
  'use strict';

  // ------------------------------------------------------------------ 数据
  var DATA = JSON.parse(document.getElementById('adtc-v2-data').textContent);
  var PR = DATA.prime, PD = DATA.pde, ENC = DATA.enc;
  var FONT = '"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif';

  // 对象中文名 / 短名（仅 UI 文案，数值一律来自内联 JSON）
  var NAMES = {
    random_white_noise: '随机白噪声', pi_digits: 'π 数字矩阵', ulam_prime_spiral: '乌拉姆素数螺旋',
    mobius_mu: '莫比乌斯 μ(n)', rule30_ca: 'Rule 30 元胞自动机', rule110_ca: 'Rule 110 元胞自动机',
    sha256_prng: 'SHA-256 伪随机', structured_scene: '强结构多尺度场', shock_vortex_field: '激波涡旋奇点场',
    single_sine_wave: '单频正弦波', dual_sine_grid: '双频正弦网格', white_noise_mean: '白噪声均值'
  };
  var SHORT = {
    random_white_noise: '白噪声', pi_digits: 'π 数字', ulam_prime_spiral: 'Ulam 螺旋', mobius_mu: 'μ(n)',
    rule30_ca: 'Rule 30', rule110_ca: 'Rule 110', sha256_prng: 'SHA-256', structured_scene: '强结构场',
    shock_vortex_field: '激波涡旋', single_sine_wave: '单频正弦', dual_sine_grid: '双频正弦',
    white_noise_mean: '白噪声均值'
  };
  function nm(k) { return NAMES[k] || k; }
  function sh(k) { return SHORT[k] || k; }

  // 序参量与 PDE 参数的中文标签
  var SERIES_LABEL = {
    max_grad: '最大梯度', mean_abs_K: '⟨|K|⟩', mean_FA: '平均 FA', SL2_PM: 'SL2 P/M',
    B_D4: 'B_D4', H_2D: 'H_2D', inst_complexity: '瞬时复杂度', var_u: 'var(u)'
  };
  var PARAM_LABEL = {
    grid_fine: '精细网格', grid_record: '记录网格', nu: '粘性 ν', t_end: '终止时间', cfl: 'CFL 数',
    dt: '时间步', substeps_per_frame: '每帧子步', all_finite: '全部有限', initial_max_grad: '初始最大梯度',
    peak_max_grad: '峰值最大梯度', max_grad_gain: '梯度增益', shock_time: '激波时刻',
    initial_mean_abs_K: '初始 ⟨|K|⟩', peak_mean_abs_K: '峰值 ⟨|K|⟩', mean_abs_K_gain: '⟨|K|⟩ 增益',
    final_max_grad: '末帧最大梯度', final_mean_abs_K: '末帧 ⟨|K|⟩', grid: '网格', domain_length: '域长',
    L: '临界波数 L', r: '控制参数 r', steps_per_frame: '每帧步数', spectral_cut: '谱截断',
    initial_amp: '初始振幅', seed: '随机种子', initial_var_u: '初始 var(u)', final_var_u: '末帧 var(u)',
    var_u_gain: 'var(u) 放大', initial_SL2_PM: '初始 P/M', final_SL2_PM: '末帧 P/M',
    peak_SL2_PM: '峰值 P/M', SL2_PM_final_ratio: '末/初 P/M'
  };

  // ------------------------------------------------------------------ 数值格式
  function fx(v, d) { return (typeof v === 'number' && isFinite(v)) ? v.toFixed(d) : '—'; }
  function fsign(v, d) { return (typeof v === 'number' && isFinite(v)) ? (v >= 0 ? '+' : '') + v.toFixed(d) : '—'; }
  function fsci(v) {
    if (typeof v !== 'number' || !isFinite(v)) return '—';
    if (v === 0) return '0';
    var a = Math.abs(v);
    if (a >= 1e-3 && a < 1e5) return v.toFixed(6);
    var e = Math.floor(Math.log10(a));
    return (v / Math.pow(10, e)).toFixed(2) + 'e' + e;
  }

  // ------------------------------------------------------------------ 主题色解析
  var probe = document.createElement('span');
  probe.style.display = 'none';
  document.body.appendChild(probe);

  function parseCssColor(str) {
    if (!str) return null;
    str = String(str).trim();
    var m = str.match(/rgba?\(([^)]+)\)/);
    if (m) {
      var p = m[1].split(/[,\s\/]+/).filter(Boolean).map(Number);
      if (p.length >= 3 && isFinite(p[0]) && isFinite(p[1]) && isFinite(p[2])) return [p[0], p[1], p[2]];
      return null;
    }
    m = str.match(/color\(srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)/);
    if (m) return [parseFloat(m[1]) * 255, parseFloat(m[2]) * 255, parseFloat(m[3]) * 255];
    m = str.match(/^#([0-9a-fA-F]{6})$/);
    if (m) { var v = parseInt(m[1], 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; }
    m = str.match(/^#([0-9a-fA-F]{3})$/);
    if (m) return [parseInt(m[1][0] + m[1][0], 16), parseInt(m[1][1] + m[1][1], 16), parseInt(m[1][2] + m[1][2], 16)];
    return null;
  }

  // 先读 documentElement 上的变量原文，再退回探针元素让浏览器归一化成 RGB
  function rawVar(name) {
    try { return String(getComputedStyle(document.documentElement).getPropertyValue(name) || '').trim(); }
    catch (e) { return ''; }
  }
  function resolveVar(name) {
    var c = parseCssColor(rawVar(name));
    if (c) return c;
    try {
      probe.style.color = '';
      probe.style.color = 'var(' + name + ')';
      return parseCssColor(getComputedStyle(probe).color);
    } catch (e2) { return null; }
  }

  var THEME = null;
  function refreshTheme() {
    var fg = resolveVar('--foreground');
    var neutral = fg || [127, 127, 127];
    function pick(name, alt) { return resolveVar(name) || alt || neutral; }
    var t = {
      fg: fg || neutral,
      muted: pick('--muted-foreground', fg),
      border: pick('--border', fg),
      card: pick('--card', fg),
      bg: pick('--background', fg),
      primary: pick('--primary', fg),
      chart: []
    };
    t.chart = [
      pick('--chart-1', t.primary),
      pick('--chart-2', t.muted),
      pick('--chart-3', t.fg),
      pick('--chart-4', t.border)
    ];
    t.pal = [t.chart[0], t.chart[1], t.chart[2], t.chart[3], t.primary, t.muted, t.fg];
    THEME = t;
  }

  function hex2(n) {
    var s = Math.max(0, Math.min(255, Math.round(n))).toString(16);
    return s.length < 2 ? '0' + s : s;
  }
  function cssOf(c) { return '#' + hex2(c[0]) + hex2(c[1]) + hex2(c[2]); }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  // 热力图色带：背景 → chart-1 → primary，全部取自主题变量
  function ramp(t) {
    t = Math.max(0, Math.min(1, t));
    var s0 = THEME.bg, s1 = THEME.chart[0], s2 = THEME.primary;
    return t < 0.5 ? mix(s0, s1, t * 2) : mix(s1, s2, (t - 0.5) * 2);
  }

  // ------------------------------------------------------------------ 画布与绘图工具
  function prepCanvas(cv) {
    var box = cv.parentNode || cv;
    var w = Math.max(200, box.clientWidth || cv.clientWidth || 320);
    var h = Math.max(140, box.clientHeight || cv.clientHeight || 240);
    var dpr = window.devicePixelRatio || 1;
    var pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (cv.width !== pw) cv.width = pw;
    if (cv.height !== ph) cv.height = ph;
    var ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function mkPlot(cv, pad) {
    var s = prepCanvas(cv);
    var p = { ctx: s.ctx, w: s.w, h: s.h, l: pad.l, t: pad.t, r: s.w - pad.r, b: s.h - pad.b };
    p.setRange = function (x0, x1, y0, y1) { p.x0 = x0; p.x1 = x1; p.y0 = y0; p.y1 = y1; };
    p.X = function (v) { return p.l + (v - p.x0) / (p.x1 - p.x0) * (p.r - p.l); };
    p.Y = function (v) { return p.b - (v - p.y0) / (p.y1 - p.y0) * (p.b - p.t); };
    return p;
  }

  function niceTicks(lo, hi, n) {
    var span = hi - lo;
    if (!(span > 0)) return [{ v: lo, label: fx(lo, 2) }];
    var raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
    var step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
    var start = Math.ceil(lo / step - 1e-9) * step, out = [];
    var d = step >= 1 ? 0 : (step >= 0.1 ? 1 : (step >= 0.01 ? 2 : 3));
    for (var i = 0; i < 60; i++) {
      var v = start + i * step;
      if (v > hi + 1e-9) break;
      out.push({ v: v, label: v.toFixed(d) });
    }
    return out;
  }

  function axes(p, xt, yt, opt) {
    opt = opt || {};
    var ctx = p.ctx;
    ctx.save();
    ctx.lineWidth = 1;
    ctx.strokeStyle = cssOf(THEME.border);
    ctx.fillStyle = cssOf(THEME.muted);
    ctx.font = '12px ' + FONT;
    var i, y, x;
    for (i = 0; i < yt.length; i++) {
      y = p.Y(yt[i].v);
      ctx.beginPath(); ctx.moveTo(p.l, y); ctx.lineTo(p.r, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText(yt[i].label, p.l - 6, y);
    }
    for (i = 0; i < xt.length; i++) {
      x = p.X(xt[i].v);
      ctx.beginPath(); ctx.moveTo(x, p.t); ctx.lineTo(x, p.b); ctx.stroke();
      if (opt.rotate) {
        ctx.save(); ctx.translate(x, p.b + 6); ctx.rotate(opt.rotate);
        ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        ctx.fillText(xt[i].label, 0, 0); ctx.restore();
      } else {
        ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.fillText(xt[i].label, x, p.b + 6);
      }
    }
    ctx.strokeStyle = cssOf(THEME.muted);
    ctx.beginPath(); ctx.moveTo(p.l, p.t); ctx.lineTo(p.l, p.b); ctx.lineTo(p.r, p.b); ctx.stroke();
    if (opt.xlabel) {
      ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      ctx.fillText(opt.xlabel, (p.l + p.r) / 2, p.h - 2);
    }
    if (opt.ylabel) {
      ctx.save(); ctx.translate(13, (p.t + p.b) / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      ctx.fillText(opt.ylabel, 0, 0); ctx.restore();
    }
    ctx.restore();
  }

  function polyline(p, pts, color, width, dash) {
    var ctx = p.ctx;
    ctx.save();
    ctx.strokeStyle = cssOf(color); ctx.lineWidth = width || 2;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    for (var i = 0; i < pts.length; i++) {
      var x = p.X(pts[i][0]), y = p.Y(pts[i][1]);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function markers(p, pts, color, r, hollow) {
    var ctx = p.ctx;
    ctx.save();
    for (var i = 0; i < pts.length; i++) {
      var x = p.X(pts[i][0]), y = p.Y(pts[i][1]);
      ctx.beginPath(); ctx.arc(x, y, r || 3, 0, Math.PI * 2);
      if (hollow && hollow[i]) {
        ctx.strokeStyle = cssOf(color); ctx.lineWidth = 1.5; ctx.stroke();
      } else {
        ctx.fillStyle = cssOf(color); ctx.fill();
      }
    }
    ctx.restore();
  }

  function vbar(p, xc, wpx, v, color) {
    var ctx = p.ctx, y = p.Y(v), y0 = p.Y(p.y0);
    ctx.save();
    ctx.fillStyle = cssOf(color);
    ctx.fillRect(xc - wpx / 2, Math.min(y, y0), wpx, Math.max(1, Math.abs(y0 - y)));
    ctx.restore();
  }

  function label(p, x, y, text, align, baseline, color) {
    var ctx = p.ctx;
    ctx.save();
    ctx.font = '12px ' + FONT;
    ctx.fillStyle = cssOf(color || THEME.muted);
    ctx.textAlign = align || 'center';
    ctx.textBaseline = baseline || 'middle';
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function legend(p, items, x, y, maxW) {
    var ctx = p.ctx;
    ctx.save();
    ctx.font = '12px ' + FONT; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    var cx = x, cy = y;
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var tw = ctx.measureText(it.label).width;
      var need = 26 + tw + 12;
      if (cx + need > x + maxW && cx > x) { cx = x; cy += 16; }
      ctx.strokeStyle = cssOf(it.color); ctx.lineWidth = 2;
      if (it.dash) ctx.setLineDash([5, 4]); else ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + 18, cy); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = cssOf(THEME.muted);
      ctx.fillText(it.label, cx + 24, cy);
      cx += need;
    }
    ctx.restore();
  }

  // 23×23 热力图（flat 为行优先一维数组）
  function heat(cv, flat, n, range) {
    var s = prepCanvas(cv), ctx = s.ctx;
    var padL = 6, padT = 6, padB = 6, padR = 54;
    var availW = s.w - padL - padR, availH = s.h - padT - padB;
    var size = Math.max(2, Math.min(availW, availH) / n);
    var ox = padL + (availW - size * n) / 2, oy = padT + (availH - size * n) / 2;
    var lo = range[0], hi = range[1], span = (hi - lo) || 1;
    for (var i = 0; i < n * n; i++) {
      var r = Math.floor(i / n), c = i % n;
      ctx.fillStyle = cssOf(ramp((flat[i] - lo) / span));
      ctx.fillRect(ox + c * size, oy + r * size, size + 0.6, size + 0.6);
    }
    ctx.strokeStyle = cssOf(THEME.border); ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy, size * n, size * n);
    // 右侧色标
    var bx = s.w - padR + 12, bw = 12, by = oy, bh = size * n;
    for (var j = 0; j < bh; j += 1) {
      ctx.fillStyle = cssOf(ramp(1 - j / bh));
      ctx.fillRect(bx, by + j, bw, 1.4);
    }
    ctx.strokeRect(bx, by, bw, bh);
    ctx.font = '12px ' + FONT;
    ctx.fillStyle = cssOf(THEME.muted);
    ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(fx(hi, 1), bx + bw + 4, by);
    ctx.textBaseline = 'bottom';
    ctx.fillText(fx(lo, 1), bx + bw + 4, by + bh);
  }

  function minMax(arr) {
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < arr.length; i++) {
      if (arr[i] < lo) lo = arr[i];
      if (arr[i] > hi) hi = arr[i];
    }
    return [lo, hi];
  }

  // ------------------------------------------------------------------ 紧凑场解码
  var FIELD_CACHE = {};
  function decodeField(str) {
    var A = ENC.alpha, base = ENC.base, off = ENC.off, sc = ENC.scale;
    var n = str.length >> 1, out = new Array(n);
    for (var i = 0; i < n; i++) {
      var a = A.indexOf(str.charAt(i * 2)), b = A.indexOf(str.charAt(i * 2 + 1));
      out[i] = (a * base + b - off) / sc;
    }
    return out;
  }
  function field(key, str) {
    if (!FIELD_CACHE[key]) FIELD_CACHE[key] = decodeField(str);
    return FIELD_CACHE[key];
  }

  function setTxt(id, text) {
    var el = document.getElementById(id);
    if (el) el.textContent = text;
  }
  function setHTML(id, html) {
    var el = document.getElementById(id);
    if (el) el.innerHTML = html;
  }

  // ------------------------------------------------------------------ 交互状态
  var BTN_BASE = 'border border-[var(--border)] rounded-lg px-3 py-1.5 text-[13px] cursor-pointer ';
  var BTN_ON = BTN_BASE + 'bg-[var(--primary)] text-[var(--primary-foreground)]';
  var BTN_OFF = BTN_BASE + 'bg-[var(--secondary)] text-[var(--secondary-foreground)]';
  var PANEL_CLS = 'flex flex-col gap-4';

  var STATE = { tab: 1, obj3: 'shock_vortex_field', k3: 4, model4: 'burgers', frame4: 0, timer: null };

  function setBtn(id, on) {
    var el = document.getElementById(id);
    if (el) el.className = on ? BTN_ON : BTN_OFF;
  }

  // ------------------------------------------------------------------ 问题 1
  function e2obj(p, name) {
    var sc = PR.e2.scales[String(p)];
    return sc && sc.objects ? sc.objects[name] : null;
  }
  function burnsideOf(p) {
    for (var i = 0; i < PR.e2.burnside.length; i++) if (PR.e2.burnside[i].p === p) return PR.e2.burnside[i];
    return null;
  }

  function renderTab1() {
    var primes = PR.e2.primes, names = PR.e2.object_names;
    var pMax = primes[primes.length - 1], pMin = primes[0];

    // KPI 1：Ulam 螺旋在最高素数塔的峰均比与 Z-score
    var u = e2obj(pMax, 'ulam_prime_spiral'), u0 = e2obj(pMin, 'ulam_prime_spiral');
    setTxt('t1k1', fx(u.SL2_PM, 2));
    setTxt('t1k1s', 'p=' + pMax + ' · Z = ' + fsign(u.SL2_Z, 2) + ' · p=' + pMin + ' 时 P/M ' + fx(u0.SL2_PM, 2));

    // KPI 2：Rule 30 手性比值（左右各向异性 / 白噪声基线）
    var r30 = e2obj(pMax, 'rule30_ca'), wn = e2obj(pMax, 'white_noise_mean');
    var ratio = r30.anisotropy_lr / wn.anisotropy_lr;
    setTxt('t1k2', fx(ratio, 2) + '×');
    setTxt('t1k2s', 'p=' + pMax + ' · A_LR ' + fx(r30.anisotropy_lr, 4) + ' / 白噪声 ' + fx(wn.anisotropy_lr, 4));

    // KPI 3：Burnside 闭式 vs 实测最大绝对误差
    var best = null;
    PR.e2.burnside.forEach(function (b) {
      [['B_D4', b.B_D4_abs_err], ['B_mirror_x', b.B_mirror_x_abs_err]].forEach(function (pair) {
        if (!best || pair[1] > best.err) best = { err: pair[1], p: b.p, key: pair[0] };
      });
    });
    setTxt('t1k3', fx(best.err, 4));
    setTxt('t1k3s', 'p=' + best.p + ' · ' + best.key + ' 实测 vs 闭式');

    // KPI 4：伪随机对象的 |SL2_Z| 最大值
    var PSEUDO = ['pi_digits', 'sha256_prng'];
    var mx = null;
    primes.forEach(function (p) {
      PSEUDO.forEach(function (n) {
        var o = e2obj(p, n);
        if (o && (!mx || Math.abs(o.SL2_Z) > Math.abs(mx.z))) mx = { z: o.SL2_Z, p: p, name: n };
      });
    });
    setTxt('t1k4', fx(Math.abs(mx.z), 2));
    setTxt('t1k4s', sh(mx.name) + ' @ p=' + mx.p + ' · Z = ' + fsign(mx.z, 2));

    // ---- 图 A：SL2 P/M 标度折线
    var p1 = mkPlot(document.getElementById('cvT1a'), { l: 52, t: 48, r: 16, b: 40 });
    var ymax = 0;
    names.forEach(function (n) {
      primes.forEach(function (p) { ymax = Math.max(ymax, e2obj(p, n).SL2_PM); });
    });
    p1.setRange(-0.3, primes.length - 0.7, 0, ymax * 1.08);
    axes(p1,
      primes.map(function (p, i) { return { v: i, label: 'p=' + p }; }),
      niceTicks(0, ymax * 1.08, 5),
      { xlabel: '素数塔高度 p', ylabel: 'SL(2, F_p) 峰均比 P/M' });
    var items = [];
    names.forEach(function (n, i) {
      var pts = primes.map(function (p, j) { return [j, e2obj(p, n).SL2_PM]; });
      var dash = (n === 'white_noise_mean');
      polyline(p1, pts, THEME.pal[i % THEME.pal.length], 2, dash ? [5, 4] : null);
      markers(p1, pts, THEME.pal[i % THEME.pal.length], 3);
      items.push({ label: sh(n), color: THEME.pal[i % THEME.pal.length], dash: dash });
    });
    legend(p1, items, 8, 10, p1.w - 16);
    setTxt('t1aSub', names.length + ' 类对象 × ' + primes.length + ' 个素数');

    // ---- 图 B：白噪声实测 vs 理论闭式
    var p2 = mkPlot(document.getElementById('cvT1b'), { l: 56, t: 48, r: 16, b: 40 });
    p2.setRange(-0.3, primes.length - 0.7, 0.30, 1.0);
    axes(p2,
      primes.map(function (p, i) { return { v: i, label: 'p=' + p }; }),
      niceTicks(0.30, 1.0, 7),
      { xlabel: '素数塔高度 p', ylabel: '对称破缺度' });
    var thD4 = primes.map(function (p, j) { return [j, (7 * p + 3) / (8 * (p + 1))]; });
    var thMx = primes.map(function (p, j) { return [j, p / (2 * (p + 1))]; });
    var mD4 = primes.map(function (p, j) { return [j, burnsideOf(p).B_D4_measured]; });
    var mMx = primes.map(function (p, j) { return [j, burnsideOf(p).B_mirror_x_measured]; });
    polyline(p2, thD4, THEME.chart[0], 2, null);
    polyline(p2, thMx, THEME.chart[2], 2, null);
    // 误差棒：白噪声 15 次样本的标准差
    var ctx2 = p2.ctx;
    ctx2.save(); ctx2.strokeStyle = cssOf(THEME.muted); ctx2.lineWidth = 1;
    primes.forEach(function (p, j) {
      var cal = PR.e2.cal[String(p)];
      var sd = cal.stats.B_D4.std, sm = cal.stats.B_mirror_x.std;
      var x = p2.X(j);
      ctx2.beginPath(); ctx2.moveTo(x, p2.Y(mD4[j][1] - sd)); ctx2.lineTo(x, p2.Y(mD4[j][1] + sd)); ctx2.stroke();
      ctx2.beginPath(); ctx2.moveTo(x, p2.Y(mMx[j][1] - sm)); ctx2.lineTo(x, p2.Y(mMx[j][1] + sm)); ctx2.stroke();
    });
    ctx2.restore();
    markers(p2, mD4, THEME.chart[0], 4);
    markers(p2, mMx, THEME.chart[2], 4);
    legend(p2, [
      { label: 'B_D4 实测均值', color: THEME.chart[0] },
      { label: 'B_D4 闭式 (7p+3)/(8(p+1))', color: THEME.chart[0], dash: true },
      { label: 'B_mirror_x 实测均值', color: THEME.chart[2] },
      { label: 'B_mirror_x 闭式 p/(2(p+1))', color: THEME.chart[2], dash: true }
    ], 8, 10, p2.w - 16);
    // 闭式与 Burnside 精确值的一致性
    var dev = 0;
    PR.e2.burnside.forEach(function (b) {
      dev = Math.max(dev,
        Math.abs((7 * b.p + 3) / (8 * (b.p + 1)) - b.B_D4_exact),
        Math.abs(b.p / (2 * (b.p + 1)) - b.B_mirror_x_exact));
    });
    setTxt('t1bSub', '闭式 vs Burnside 精确值最大偏差 ' + fsci(dev) + ' · 每 p ' + PR.e2.white_noise_runs + ' 次白噪声');

    // ---- 图 C：Rule 30 手性攀升
    var p3 = mkPlot(document.getElementById('cvT1c'), { l: 52, t: 32, r: 16, b: 38 });
    var ratios = primes.map(function (p) {
      return e2obj(p, 'rule30_ca').anisotropy_lr / e2obj(p, 'white_noise_mean').anisotropy_lr;
    });
    var rmax = Math.max.apply(null, ratios);
    p3.setRange(-0.6, primes.length - 0.4, 0, rmax * 1.25);
    axes(p3,
      primes.map(function (p, i) { return { v: i, label: 'p=' + p }; }),
      niceTicks(0, rmax * 1.25, 4),
      { xlabel: '素数塔高度 p', ylabel: '手性比值' });
    var bw = Math.max(18, (p3.r - p3.l) / primes.length * 0.42);
    primes.forEach(function (p, i) {
      vbar(p3, p3.X(i), bw, ratios[i], THEME.chart[1]);
      label(p3, p3.X(i), p3.Y(ratios[i]) - 8, fx(ratios[i], 2) + '×', 'center', 'bottom', THEME.fg);
    });
    polyline(p3, [[-0.6, 1], [primes.length - 0.4, 1]], THEME.muted, 1.5, [5, 4]);
    label(p3, p3.r - 4, p3.Y(1) - 8, '白噪声基线 1.0', 'right', 'bottom', THEME.muted);
    setTxt('t1cSub', 'p=' + pMax + ' 时 ' + fx(ratios[ratios.length - 1], 2) + '×（p=' + pMin + ' 时 ' + fx(ratios[0], 2) + '×）');
  }

  // ------------------------------------------------------------------ 问题 2
  function e1obj(name) {
    var objs = PR.e1.objects;
    for (var i = 0; i < objs.length; i++) if (objs[i].name === name) return objs[i];
    return null;
  }

  function renderTab2() {
    var objs = PR.e1.objects;
    var s = e1obj('single_sine_wave');
    var drop = (1 - s.v2_over_v1) * 100;
    setTxt('t2k1', fx(drop, 1) + '%');
    setTxt('t2k1s', 'v1 ' + fx(s.ADPC_v1, 5) + ' → v2 ' + fx(s.ADPC_v2, 5) + ' · v2/v1 ' + fx(s.v2_over_v1, 3));
    ['rule110_ca', 'shock_vortex_field', 'random_white_noise'].forEach(function (n, i) {
      var o = e1obj(n);
      setTxt('t2k' + (i + 2), fx(o.ADPC_v2, 4));
      setTxt('t2k' + (i + 2) + 's',
        'v1 ' + fx(o.ADPC_v1, 4) + ' → v2 ' + fx(o.ADPC_v2, 4) + ' · 降幅 ' + fx((1 - o.v2_over_v1) * 100, 1) + '%');
    });

    // ---- 分组柱状图
    var p = mkPlot(document.getElementById('cvT2a'), { l: 56, t: 46, r: 16, b: 62 });
    var ymax = 0;
    objs.forEach(function (o) { ymax = Math.max(ymax, o.ADPC_v1, o.ADPC_v2); });
    p.setRange(-0.6, objs.length - 0.4, 0, ymax * 1.12);
    axes(p,
      objs.map(function (o, i) { return { v: i, label: sh(o.name) }; }),
      niceTicks(0, ymax * 1.12, 5),
      { xlabel: '基准对象（p = ' + PR.e1.p + '，23×23）', ylabel: 'ADPC', rotate: -0.5 });
    var slot = (p.r - p.l) / objs.length, bw = Math.max(8, slot * 0.32);
    objs.forEach(function (o, i) {
      var xc = p.X(i);
      vbar(p, xc - bw * 0.62, bw, o.ADPC_v1, THEME.chart[1]);
      vbar(p, xc + bw * 0.62, bw, o.ADPC_v2, THEME.chart[0]);
      label(p, xc + bw * 0.62, p.Y(o.ADPC_v2) - 6, fx(o.ADPC_v2, 3), 'center', 'bottom', THEME.muted);
    });
    legend(p, [
      { label: 'ADPC_v1（旧指标）', color: THEME.chart[1] },
      { label: 'ADPC_v2（LMC 门控）', color: THEME.chart[0] }
    ], 8, 10, p.w - 16);
    var maxRatio = 0, worst = '';
    objs.forEach(function (o) { if (o.v2_over_v1 > maxRatio) { maxRatio = o.v2_over_v1; worst = o.name; } });
    setTxt('t2aSub', objs.length + ' 类对象 · 最大 v2/v1 = ' + fx(maxRatio, 3) + '（' + sh(worst) + '）');

    // ---- 完整对比表
    var head = ['对象', 'ADPC_v1', 'ADPC_v2', 'v2/v1', '降幅', 'H_2D₀', 'LMC 门控₀', '⟨H_2D⟩', '⟨门控⟩',
      'FA₀', 'E_fin', 'SL2 P/M', 'B_D4', 'B_mirror_x', 'A_LR', '主方向', '能量单调', '全部有限'];
    var th = '<tr>';
    head.forEach(function (h) {
      th += '<th class="text-left font-semibold text-[var(--muted-foreground)] border-b border-[var(--border)] px-2 py-1.5 whitespace-nowrap">' + h + '</th>';
    });
    th += '</tr>';
    setHTML('t2thead', th);
    var rows = '';
    objs.forEach(function (o) {
      var cells = [
        nm(o.name), fx(o.ADPC_v1, 6), fx(o.ADPC_v2, 6), fx(o.v2_over_v1, 3),
        fx((1 - o.v2_over_v1) * 100, 1) + '%', fx(o.H_2D_0, 4), fx(o.lmc_gate_0, 4),
        fx(o.mean_H_2D, 4), fx(o.mean_lmc_gate, 4), fx(o.mean_FA0, 4), fx(o.E_fin, 4),
        fx(o.SL2_PM, 3), fx(o.B_D4, 4), fx(o.B_mirror_x, 4), fx(o.anisotropy_lr, 4),
        o.dominant_direction, o.energy_monotone ? '是' : '否', o.all_finite ? '是' : '否'
      ];
      rows += '<tr class="border-b border-[var(--border)]">';
      cells.forEach(function (c, i) {
        rows += '<td class="px-2 py-1.5 whitespace-nowrap ' +
          (i === 0 ? 'font-semibold' : 'font-mono') + '">' + c + '</td>';
      });
      rows += '</tr>';
    });
    setHTML('t2tbody', rows);
    setTxt('t2tSub', 'v1 复现最大偏差 ' + fsci(PR.e1.replication_max_abs_dev_vs_v1) +
      ' · 扩散步数 ' + PR.e1.steps + ' · dt ' + PR.e1.dt);
  }

  // ------------------------------------------------------------------ 问题 3
  function underOf(key) {
    for (var i = 0; i < PD.e3.under.length; i++) if (PD.e3.under[i].key === key) return PD.e3.under[i];
    return null;
  }
  function rowOf(key, k) {
    var u = underOf(key);
    if (!u) return null;
    for (var i = 0; i < u.rows.length; i++) if (u.rows[i].k === k) return u.rows[i];
    return null;
  }

  function renderTab3() {
    var e3 = PD.e3, key = STATE.obj3, k = STATE.k3;
    setBtn('btnObj0', key === 'shock_vortex_field');
    setBtn('btnObj1', key === 'structured_scene');
    setBtn('btnK4', k === 4); setBtn('btnK8', k === 8);
    setBtn('btnK12', k === 12); setBtn('btnK24', k === 24);

    // ---- 徽章：双零点与满视角精确误差
    var dz = e3.dual;
    setTxt('t3b1', fsci(dz.max_error));
    setTxt('t3b1s', '对极残差 ' + fsci(dz.max_epipolar_residual) + ' · 平均 ' + fsci(dz.mean_error) +
      ' · ' + dz.n_vertices + ' 个三维顶点');
    var ex = e3.exact.fields[key];
    setTxt('t3b2', fsci(ex.max_abs_error_exact_inverse));
    setTxt('t3b2s', '相对 L2 ' + fsci(ex.rel_l2_exact_inverse) + ' · min_norm ' +
      fsci(ex.max_abs_error_min_norm_full) + ' · ' + ex.n_directions + ' 方向');

    // ---- 三联热力图
    var snap = e3.snap[key];
    var orig = field(key + '.orig', snap.orig);
    var mm = field(key + '.' + k + '.mn', snap.k[String(k)].min_norm);
    var pc = field(key + '.' + k + '.pc', snap.k[String(k)].pocs);
    var r1 = minMax(orig), r2 = minMax(mm), r3 = minMax(pc);
    var range = [Math.min(r1[0], r2[0], r3[0]), Math.max(r1[1], r2[1], r3[1])];
    var N = ENC.n;
    heat(document.getElementById('cvT3a'), orig, N, range);
    heat(document.getElementById('cvT3b'), mm, N, range);
    heat(document.getElementById('cvT3c'), pc, N, range);
    var row = rowOf(key, k);
    setTxt('t3cap1', nm(key) + ' · 色标 [' + fx(range[0], 1) + ', ' + fx(range[1], 1) + ']');
    setTxt('t3cap2', '相对 L2 ' + fx(row.rel_l2_min_norm, 4) + ' · PSNR ' + fx(row.psnr_min_norm, 2) + ' dB');
    setTxt('t3cap3', '相对 L2 ' + fx(row.rel_l2_pocs, 4) + ' · PSNR ' + fx(row.psnr_pocs, 2) +
      ' dB · 提升 ' + fsign(row.gain_pct, 2) + '%');
    var u = underOf(key);
    setHTML('t3views', '前 ' + k + ' 个视角（幽灵维数 ' + row.ghost_dim + ' / ' + (N * N) + '）：' +
      u.labels.slice(0, k).join('、'));

    // ---- 误差相变曲线（对数纵轴）
    var ks = PD.meta.k_list;
    var p = mkPlot(document.getElementById('cvT3d'), { l: 58, t: 48, r: 16, b: 40 });
    var FLOOR = 1e-4, TOP = 0;
    p.setRange(-0.4, ks.length - 0.6, Math.log10(FLOOR) - 0.2, TOP + 0.1);
    axes(p,
      ks.map(function (kk, i) { return { v: i, label: 'k=' + kk }; }),
      [-4, -3, -2, -1, 0].map(function (e) { return { v: e, label: e === 0 ? '1' : '1e' + e }; }),
      { xlabel: '视角数 k', ylabel: '相对 L2 误差（对数）' });
    var items = [];
    e3.under.forEach(function (uu, idx) {
      var pts = uu.rows.map(function (r, j) { return [j, Math.log10(Math.max(r.rel_l2_pocs, FLOOR))]; });
      var hollow = uu.rows.map(function (r) { return r.rel_l2_pocs < FLOOR; });
      var color = THEME.pal[idx % THEME.pal.length];
      polyline(p, pts, color, uu.key === key ? 2.6 : 1.8, null);
      markers(p, pts, color, uu.key === key ? 4 : 3, hollow);
      items.push({ label: sh(uu.key) + '（POCS-ADTC）', color: color });
    });
    var mpts = underOf(key).rows.map(function (r, j) { return [j, Math.log10(Math.max(r.rel_l2_min_norm, FLOOR))]; });
    polyline(p, mpts, THEME.muted, 1.6, [5, 4]);
    items.push({ label: sh(key) + '（min_norm 伪逆）', color: THEME.muted, dash: true });
    legend(p, items, 8, 10, p.w - 16);
    label(p, p.X(ks.length - 1) - 6, p.Y(Math.log10(FLOOR)) - 10, 'k=' + ks[ks.length - 1] + ' 满视角精确（≈1e-16）',
      'right', 'bottom', THEME.muted);
    setTxt('t3dSub', e3.under.length + ' 类场 · k = ' + ks[0] + '..' + ks[ks.length - 1] +
      ' · 精确逆变换式：' + e3.exact.formula);
  }

  // ------------------------------------------------------------------ 问题 4
  var MODEL_KEYS = ['burgers', 'swift_hohenberg'];
  var MODEL_RANGE = {};
  function modelRange(key) {
    if (MODEL_RANGE[key]) return MODEL_RANGE[key];
    var m = PD.e4[key], lo = Infinity, hi = -Infinity;
    for (var f = 0; f < m.fields.length; f++) {
      var arr = field(key + '.f' + f, m.fields[f]);
      var mm = minMax(arr);
      if (mm[0] < lo) lo = mm[0];
      if (mm[1] > hi) hi = mm[1];
    }
    MODEL_RANGE[key] = [lo, hi];
    return MODEL_RANGE[key];
  }

  function renderTab4() {
    var key = STATE.model4, m = PD.e4[key], f = STATE.frame4;
    setBtn('btnModel0', key === MODEL_KEYS[0]);
    setBtn('btnModel1', key === MODEL_KEYS[1]);
    var rng = document.getElementById('rngFrame');
    if (rng) {
      rng.max = String(m.n_frames - 1);
      rng.value = String(f);
    }
    setTxt('lblFrame', '帧 ' + f + ' / ' + (m.n_frames - 1) + ' · t=' + fx(m.t[f], 3));
    setTxt('btnPlay', STATE.timer ? '⏸ 暂停演化' : '▶ 播放演化');

    // ---- 左侧热力图
    var arr = field(key + '.f' + f, m.fields[f]);
    var range = modelRange(key);
    heat(document.getElementById('cvT4a'), arr, ENC.n, range);
    setTxt('t4aSub', '色标 [' + fx(range[0], 1) + ', ' + fx(range[1], 1) + '] · ' + m.n_frames + ' 帧');

    // ---- 右侧多序参量折线
    var p = mkPlot(document.getElementById('cvT4b'), { l: 52, t: 48, r: 16, b: 40 });
    p.setRange(0, m.n_frames - 1, -0.05, 1.12);
    var xt = [];
    for (var i = 0; i < m.n_frames; i += 5) xt.push({ v: i, label: String(i) });
    if (xt[xt.length - 1].v !== m.n_frames - 1) xt.push({ v: m.n_frames - 1, label: String(m.n_frames - 1) });
    axes(p, xt, [{ v: 0, label: '0' }, { v: 0.5, label: '0.5' }, { v: 1, label: '1' }],
      { xlabel: '时间帧', ylabel: '归一化序参量' });
    var items = [], read = '';
    m.series.forEach(function (s, idx) {
      var mm = minMax(s.values), span = (mm[1] - mm[0]) || 1;
      var pts = s.values.map(function (v, j) { return [j, (v - mm[0]) / span]; });
      var color = THEME.pal[idx % THEME.pal.length];
      polyline(p, pts, color, 2, null);
      markers(p, [[f, (s.values[f] - mm[0]) / span]], color, 4);
      items.push({ label: SERIES_LABEL[s.key] || s.key, color: color });
      read += '<div class="border border-[var(--border)] rounded-lg px-2 py-1.5 flex flex-col gap-0.5">' +
        '<span class="text-[var(--muted-foreground)]">' + (SERIES_LABEL[s.key] || s.key) + '</span>' +
        '<span class="font-mono text-[13px]">' + fx(s.values[f], 6) + '</span></div>';
    });
    legend(p, items, 8, 10, p.w - 16);
    // 同步游标
    var ctx = p.ctx;
    ctx.save();
    ctx.strokeStyle = cssOf(THEME.fg); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(p.X(f), p.t); ctx.lineTo(p.X(f), p.b); ctx.stroke();
    ctx.restore();
    setTxt('t4bSub', '帧 ' + f + ' · t = ' + fx(m.t[f], 4));
    setHTML('t4read', read);

    // ---- 参数条
    var info = [];
    Object.keys(m.params).forEach(function (pk) {
      var v = m.params[pk];
      var txt = (typeof v === 'number') ? (Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3) ? fsci(v) : fx(v, 4)) :
        (typeof v === 'boolean' ? (v ? '是' : '否') : (Array.isArray(v) ? v.join('×') : String(v)));
      info.push((PARAM_LABEL[pk] || pk) + ' = ' + txt);
    });
    setHTML('t4info', info.join(' · '));
  }

  function onChartClick(ev) {
    var cv = document.getElementById('cvT4b');
    var rect = cv.getBoundingClientRect();
    var x = (ev.clientX || 0) - rect.left;
    var m = PD.e4[STATE.model4];
    var padL = 52, padR = 16;
    var lo = padL, hi = rect.width - padR;
    var t = (x - lo) / Math.max(1, hi - lo);
    var f = Math.round(Math.max(0, Math.min(1, t)) * (m.n_frames - 1));
    STATE.frame4 = f;
    drawActiveTab();
  }

  function togglePlay() {
    var m = PD.e4[STATE.model4];
    if (STATE.timer) {
      clearInterval(STATE.timer);
      STATE.timer = null;
    } else {
      STATE.timer = setInterval(function () {
        STATE.frame4 = (STATE.frame4 + 1) % m.n_frames;
        drawActiveTab();
      }, 140);
    }
    drawActiveTab();
  }

  // ------------------------------------------------------------------ 断言自检
  function renderAssertions() {
    var all = PR.assertions.concat(PD.assertions);
    var passed = 0, html = '';
    all.forEach(function (a) {
      if (a.passed) passed++;
      html += '<div class="flex items-start gap-2">' +
        '<span class="font-mono text-[var(--muted-foreground)]">' + (a.passed ? '✓' : '✗') + '</span>' +
        '<span class="font-semibold whitespace-nowrap">' + a.name + '</span>' +
        '<span class="text-[var(--muted-foreground)]">' + a.detail + '</span></div>';
    });
    setHTML('assertList', html);
    setTxt('assertSum', passed + ' / ' + all.length + ' 通过（实验 1–2：' +
      PR.summary.passed + '/' + PR.summary.total + '，实验 3–4：' +
      PD.summary.passed + '/' + PD.summary.total + '）');
  }

  // ------------------------------------------------------------------ Tab 调度
  function drawActiveTab() {
    refreshTheme();
    if (STATE.tab === 1) renderTab1();
    else if (STATE.tab === 2) renderTab2();
    else if (STATE.tab === 3) renderTab3();
    else renderTab4();
  }

  function setTab(n) {
    STATE.tab = n;
    for (var i = 1; i <= 4; i++) {
      var panel = document.getElementById('panel' + i);
      if (panel) panel.className = (i === n) ? PANEL_CLS : PANEL_CLS + ' hidden';
      setBtn('btnTab' + i, i === n);
    }
    drawActiveTab();
  }

  function bind(id, ev, fn) {
    if (typeof ev === 'function') { fn = ev; ev = 'click'; }
    var el = document.getElementById(id);
    if (el) el.addEventListener(ev, fn);
  }

  function init() {
    bind('btnTab1', function () { setTab(1); });
    bind('btnTab2', function () { setTab(2); });
    bind('btnTab3', function () { setTab(3); });
    bind('btnTab4', function () { setTab(4); });
    bind('btnObj0', function () { STATE.obj3 = 'shock_vortex_field'; drawActiveTab(); });
    bind('btnObj1', function () { STATE.obj3 = 'structured_scene'; drawActiveTab(); });
    bind('btnK4', function () { STATE.k3 = 4; drawActiveTab(); });
    bind('btnK8', function () { STATE.k3 = 8; drawActiveTab(); });
    bind('btnK12', function () { STATE.k3 = 12; drawActiveTab(); });
    bind('btnK24', function () { STATE.k3 = 24; drawActiveTab(); });
    bind('btnModel0', function () { STATE.model4 = MODEL_KEYS[0]; STATE.frame4 = 0; drawActiveTab(); });
    bind('btnModel1', function () { STATE.model4 = MODEL_KEYS[1]; STATE.frame4 = 0; drawActiveTab(); });
    bind('rngFrame', 'input', function () {
      var el = document.getElementById('rngFrame');
      STATE.frame4 = parseInt(el.value, 10) || 0;
      drawActiveTab();
    });
    bind('btnPlay', togglePlay);
    bind('cvT4b', 'click', onChartClick);
    window.addEventListener('themechange', drawActiveTab);
    window.addEventListener('resize', drawActiveTab);
    renderAssertions();
    setTab(1);
  }

  window.ADTCV2 = {
    data: DATA, state: STATE, setTab: setTab, drawActiveTab: drawActiveTab,
    renderTab1: renderTab1, renderTab2: renderTab2, renderTab3: renderTab3, renderTab4: renderTab4,
    decodeField: decodeField
  };

  init();
})();
"""


if __name__ == "__main__":
    main()
