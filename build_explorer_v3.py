# -*- coding: utf-8 -*-
"""构建 ``adtc_v3_lab.html``（自包含单文件，4 标签页 ADTC v3.0 数学实验室）。

运行方式::

    python build_explorer_v3.py

数据来源（同目录、只读）：
* ``number_theory_v3_results.json`` —— 问题 1（7 尺度素数塔、抛物线 Radon FFT、Gumbel 校准）
* ``complexity_v3_results.json``    —— 问题 2（相位随机化对抗代理、ADPC-v3）
* ``inverse_v3_results.json``       —— 问题 3（含噪断层相变、Huber-IRLS 与 5-DoF 外参校准）
* ``pde_ews_v3_results.json``       —— 问题 4（Swift–Hohenberg EWS、Gray–Scott 相图、2D NS）
* ``benchmark_v3_summary.json``     —— 19 项 v3 断言、18 项 v1/v2 回归、13 个受保护文件校验

严格遵守：唯一外链 Tailwind CDN、全语义主题变量、Canvas 动态读 CSS 变量、监听
``themechange`` 与 ``resize``、最小字号 >= 12px、全简体中文 UI、总大小 < 400 KB。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_HTML = os.path.join(HERE, "adtc_v3_lab.html")


def r(v: Any, nd: int = 5) -> float:
    """将数值四舍五入为有限浮点。"""
    return round(float(v), nd)


def load_json(name: str) -> Dict[str, Any]:
    path = os.path.join(HERE, name)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pack_matrix(mat: List[List[float]], nd: int = 2) -> List[List[float]]:
    """保留指定小数位以压缩内联矩阵体积。"""
    return [[round(float(x), nd) for x in row] for row in mat]


def build_payload() -> Dict[str, Any]:
    nt = load_json("number_theory_v3_results.json")
    cx = load_json("complexity_v3_results.json")
    iv = load_json("inverse_v3_results.json")
    pd = load_json("pde_ews_v3_results.json")
    sm = load_json("benchmark_v3_summary.json")

    # ---- 问题 1：数论素数塔 ----
    primes = ["11", "23", "37", "53", "71", "101", "131"]
    m1_scales = []
    for p in primes:
        g = nt["metrics"]["gumbel_calibration"][p]
        objs = nt["metrics"]["prime_tower"][p]["objects"]
        row = {
            "p": int(p),
            "M": int(g["M_channels"]),
            "theo_mean": r(g["theory"]["E_W_max"], 4),
            "theo_std": r(g["theory"]["Std_W_max"], 4),
            "emp_mean": r(g["empirical"]["mean_W_max"], 4),
            "emp_std": r(g["empirical"]["std_W_max"], 4),
            "abs_dmean": r(g["empirical"]["abs_diff_mean"], 4),
            "abs_dstd": r(g["empirical"]["abs_diff_std"], 4),
            "objects": {},
        }
        for name in ("ulam_prime_spiral", "legendre_parabola_field", "pi_digits", "sha256_prng", "mobius_mu", "structured_scene"):
            if name in objs:
                o = objs[name]
                row["objects"][name] = {
                    "W": r(o["W_max"], 4),
                    "pG": float(f"{o['p_gumbel']:.4e}") if o["p_gumbel"] < 1e-4 else r(o["p_gumbel"], 4),
                    "nlp": r(o["neg_log10_p_gumbel"], 3),
                    "linPM": r(o["linear_peak_to_mean"], 5),
                    "paraMaxR": r(o["parabolic_max_r"], 4),
                    "ch": str(o["W_max_channel"]),
                }
        m1_scales.append(row)

    m1 = {
        "formula": nt["metrics"]["channel_count_formula"],
        "fft_max_dev": float(nt["metrics"]["fft_equivalence"]["max_abs_dev_fft_vs_direct"]),
        "parseval_max_res": float(nt["metrics"]["fft_equivalence"]["max_parseval_residual"]),
        "scales": m1_scales,
        "assertions": [
            {"id": a["id"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in nt["assertions"]
        ],
    }

    # ---- 问题 2：复杂度代理 ----
    m2_objects = []
    for name in cx["metrics"]["C_AD_3"].keys():
        sep = cx["metrics"]["separation"].get(name) or {}
        inv = cx["metrics"]["surrogate_spectrum_invariance"].get(name) or {}
        m2_objects.append({
            "name": name,
            "c3": r(cx["metrics"]["C_AD_3"][name], 6),
            "c2": r(cx["metrics"]["C_AD_2"][name], 6),
            "phi": r(cx["metrics"]["Phi_phase"][name], 5),
            "theta": r(cx["metrics"]["Theta_topo"][name], 5),
            "mu_surr": r(sep["mu_surr"], 6) if sep.get("mu_surr") is not None else 0.0,
            "sigma_surr": r(sep["sigma_surr"], 6) if sep.get("sigma_surr") is not None else 0.0,
            "R": r(sep["R_surr"], 3) if sep.get("R_surr_defined") and sep.get("R_surr") is not None else None,
            "Z": r(sep["Z_surr"], 3) if sep.get("Z_surr") is not None else 0.0,
            "spec_err": float(inv["max_rel_l2_err"]) if "max_rel_l2_err" in inv else 0.0,
        })
    m2_objects.sort(key=lambda x: -x["c3"])
    m2 = {
        "objects": m2_objects,
        "assertions": [
            {"id": a["id"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in cx["assertions"]
        ],
    }

    # ---- 问题 3：离散断层与几何自校准 ----
    pt_compact = {}
    for field in ("shock_vortex_field", "structured_scene", "ulam_prime_spiral", "random_white_noise"):
        if field in iv["metrics"]["phase_transition"]:
            rows = []
            for row in iv["metrics"]["phase_transition"][field]["rows"]:
                rows.append({
                    "k": int(row["k"]),
                    "s": r(row["sigma"], 2),
                    "p_admm": r(row["psnr_admm_tv_adtc"], 2),
                    "p_iso": r(row["psnr_admm_tv_iso"], 2),
                    "p_pocs": r(row["psnr_pocs_adtc"], 2),
                    "p_mn": r(row["psnr_min_norm"], 2),
                    "s_admm": r(row["ssim_admm_tv_adtc"], 4),
                    "s_pocs": r(row["ssim_pocs_adtc"], 4),
                    "s_mn": r(row["ssim_min_norm"], 4),
                    "rl2_admm": r(row["rel_l2_admm_tv_adtc"], 4),
                })
            pt_compact[field] = rows

    snaps = {}
    for sk, sv in iv["metrics"]["snapshots"].items():
        snaps[sk] = {
            "orig": pack_matrix(sv["orig"], 1),
            "min_norm": pack_matrix(sv["min_norm"], 1),
            "pocs_adtc": pack_matrix(sv["pocs_adtc"], 1),
            "admm_tv_adtc": pack_matrix(sv["admm_tv_adtc"], 1),
        }

    cal = iv["metrics"]["extrinsic_self_calibration"]
    m3 = {
        "f1_max_err": float(iv["metrics"]["radon_gram_identity"]["max_abs_error"]),
        "f1_checks": int(iv["metrics"]["radon_gram_identity"]["n_checks"]),
        "phase_transition": pt_compact,
        "f2_gain": [
            {
                "field": g["field"],
                "k": int(g["k"]),
                "s": r(g["sigma"], 1),
                "dp_pocs": r(g["psnr_gain_vs_pocs"], 2),
                "dp_mn": r(g["psnr_gain_vs_min_norm"], 2),
                "ds_pocs": r(g["ssim_gain_vs_pocs"], 4),
                "ds_mn": r(g["ssim_gain_vs_min_norm"], 4),
            }
            for g in iv["metrics"]["f2_gain_table"]
        ],
        "snapshots": snaps,
        "triangulation": [
            {
                "n_cam": int(c["n_cam"]),
                "sigma": r(c["sigma_pix"], 2),
                "out": int(c["n_outlier_views_per_point"]),
                "l2": r(c["mean_err_l2"], 4),
                "huber": r(c["mean_err_huber"], 4),
                "red": r(c["reduction_pct"], 2),
            }
            for c in iv["metrics"]["multiview_triangulation"]["configs"]
        ],
        "calibration": {
            "B0": r(cal["B0"], 3),
            "B_after": r(cal["baseline_length_calibrated"], 6),
            "n_points": int(cal["n_points"]),
            "n_outliers": int(cal["n_outliers"]),
            "lm_iters": int(cal["lm_iters"]),
            "rmse_before": r(cal["before"]["rmse_inlier"], 4),
            "rmse_after": r(cal["after"]["rmse_inlier"], 4),
            "rmse_red": r(cal["rmse_reduction_pct"], 2),
            "epi_before": r(cal["before"]["median_epipolar_all"], 4),
            "epi_after": r(cal["after"]["median_epipolar_all"], 4),
            "epi_red": r(cal["median_epipolar_reduction_pct"], 2),
            "dir_before": r(cal["before"]["baseline_dir_err_deg"], 3),
            "dir_after": r(cal["after"]["baseline_dir_err_deg"], 3),
            "rot_before": r(cal["before"]["rotation_err_deg"], 3),
            "rot_after": r(cal["after"]["rotation_err_deg"], 3),
            "cost_init": r(cal["huber_cost_init"], 3),
            "cost_final": r(cal["huber_cost_final"], 3),
        },
        "assertions": [
            {"id": a["id"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in iv["assertions"]
        ],
    }

    # ---- 问题 4：PDE 与临界预警 ----
    sr = pd["metrics"]["sh_slow_ramp"]
    # 采样间隔 3，将 601 帧压至约 201 点，曲线视觉无损且体积骤减
    step = 3
    idx = list(range(0, len(sr["series"]["t"]), step))
    if idx[-1] != len(sr["series"]["t"]) - 1:
        idx.append(len(sr["series"]["t"]) - 1)
    sh_series = {
        "t": [r(sr["series"]["t"][i], 2) for i in idx],
        "r": [r(sr["series"]["r"][i], 4) for i in idx],
        "var": [None if sr["series"]["var"][i] is None else float(f"{sr['series']['var'][i]:.4e}") for i in idx],
        "ac1": [None if sr["series"]["ac1"][i] is None else r(sr["series"]["ac1"][i], 4) for i in idx],
    }

    ns = pd["metrics"]["ns2d"]
    m4 = {
        "sh_static": {
            "gamma": r(pd["metrics"]["sh_static_scan"]["gamma_SH"], 6),
            "gamma_r2": r(pd["metrics"]["sh_static_scan"]["gamma_SH_R2"], 6),
            "beta": r(pd["metrics"]["sh_static_scan"]["beta"], 6),
            "beta_r2": r(pd["metrics"]["sh_static_scan"]["beta_R2"], 6),
        },
        "sh_ews": {
            "tau_var": r(sr["kendall_var"]["tau"], 4),
            "p_var": float(f"{sr['kendall_var']['p_value']:.2e}"),
            "tau_ac1": r(sr["kendall_ac1"]["tau"], 4),
            "p_ac1": float(f"{sr['kendall_ac1']['p_value']:.2e}"),
            "tau_red": r(sr["kendall_reddening"]["tau"], 4),
            "series": sh_series,
        },
        "gray_scott": {
            "n_correct": int(pd["metrics"]["gray_scott"]["n_correct"]),
            "n_total": int(pd["metrics"]["gray_scott"]["n_total"]),
            "records": [
                {
                    "i": int(rec["index"]),
                    "F": r(rec["F"], 4),
                    "k": r(rec["k"], 4),
                    "exp": rec["expected_phase"],
                    "pred": rec["predicted_phase"],
                    "ok": bool(rec["correct"]),
                    "dec": rec["decision"],
                    "thumb": pack_matrix(rec["thumbnail_v"], 2),
                }
                for rec in pd["metrics"]["gray_scott"]["records"]
            ],
        },
        "ns2d": {
            "mean_res": float(f"{ns['mean_rel_residual']:.3e}"),
            "alpha": r(ns["alpha_NS"], 4),
            "alpha_r2": r(ns["alpha_NS_R2"], 4),
            "kurt_init": r(ns["kurt_initial"], 4),
            "kurt_max": r(ns["kurt_max"], 4),
            "kurt_ratio": r(ns["kurt_ratio"], 4),
            "mean_abs_K_growth": r(ns["mean_abs_K_growth"], 2),
            "spec_k": [int(x) for x in ns["radial_spectrum"]["k"]],
            "spec_tail": [float(f"{x:.4e}") for x in ns["radial_spectrum"]["E_mean_tail"]],
            "spec_final": [float(f"{x:.4e}") for x in ns["radial_spectrum"]["E_final"]],
            "frames_t": [r(x, 2) for x in ns["frames"]["t"]],
            "frames_kurt": [r(x, 3) for x in ns["frames"]["kurt_grad"]],
            "frames_K": [r(x, 4) for x in ns["frames"]["mean_abs_K"]],
            "series_t": [r(ns["series"]["t"][i], 2) for i in range(0, len(ns["series"]["t"]), 2)],
            "series_E": [r(ns["series"]["E"][i], 4) for i in range(0, len(ns["series"]["E"]), 2)],
            "series_Z": [r(ns["series"]["Z"][i], 4) for i in range(0, len(ns["series"]["Z"]), 2)],
            "thumb": pack_matrix(ns["final_vorticity_thumbnail"], 1),
        },
        "assertions": [
            {"id": a["id"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in pd["assertions"]
        ],
    }

    summary = {
        "v3_total": int(sm["v3_assertions"]["total"]),
        "v3_passed": int(sm["v3_assertions"]["passed"]),
        "reg_total": int(sm["regression_v1_v2"]["total"]),
        "reg_passed": int(sm["regression_v1_v2"]["passed"]),
        "prot_total": int(sm["protected_files"]["total"]),
        "prot_ok": int(sm["protected_files"]["unchanged"]),
        "all_passed": bool(sm["all_passed"]),
        "assertions": [
            {"id": a["id"], "module": a["module"], "milestone": a["milestone"], "passed": bool(a["passed"]), "detail": a["detail"]}
            for a in sm["v3_assertions"]["assertions"]
        ],
    }

    return {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "summary": summary}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ADTC v3.0 算术扩散张量几何与四大数学问题实验室</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  html, body { margin: 0; padding: 0; font-size: 14px; }
  canvas { display: block; width: 100%; }
  .tab-btn[data-active="true"] {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }
</style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased">
<div class="max-w-7xl mx-auto px-4 py-5 space-y-5">

  <!-- 顶部标题与 KPI -->
  <header class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-5 space-y-4">
    <div class="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h1 class="text-xl font-bold tracking-tight">ADTC v3.0 算术扩散张量几何交互实验室</h1>
        <p class="text-sm text-[var(--muted-foreground)] mt-1">四大核心数学问题实证总览：7 尺度素数塔抛物线谱 · 相位代理对抗复杂度 · 含噪离散断层与 5-DoF 外参校准 · 临界慢化预警与 2D 湍流级联</p>
      </div>
      <div class="flex items-center gap-2 text-xs">
        <span class="px-2.5 py-1 rounded-full bg-[var(--secondary)] text-[var(--secondary-foreground)] border border-[var(--border)]">Python 3.11 + NumPy 2.4.6</span>
        <span id="badge-all" class="px-2.5 py-1 rounded-full bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">校验加载中</span>
      </div>
    </div>
    <div id="kpi-row" class="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm"></div>
  </header>

  <!-- 理论极限提醒横幅 -->
  <section class="bg-[var(--secondary)] border border-[var(--border)] rounded-lg px-4 py-2.5 text-xs text-[var(--secondary-foreground)] leading-relaxed">
    <strong>科学边界声明：</strong>本实验室仅展示有限尺度数值实证与已证有限维定理，<strong>不构成</strong>黎曼猜想 / Möbius 随机性 / &pi; 正规性的无穷证明，<strong>不构成</strong> SHA-256 密码学安全证明或攻击；ADPC-v3 不等价于不可计算的 Kolmogorov 复杂度；问题 4 仅研究二维周期环面 Navier–Stokes（缺乏涡旋拉伸项），<strong>不涉及</strong>三维 Navier–Stokes 千禧年光滑解存在性难题。
  </section>

  <!-- 标签栏 -->
  <nav class="flex flex-wrap gap-2" role="tablist">
    <button class="tab-btn px-4 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-sm font-medium cursor-pointer" data-tab="t1" data-active="true">问题 1 · 数论素数塔</button>
    <button class="tab-btn px-4 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-sm font-medium cursor-pointer" data-tab="t2" data-active="false">问题 2 · 复杂度代理</button>
    <button class="tab-btn px-4 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-sm font-medium cursor-pointer" data-tab="t3" data-active="false">问题 3 · 断层与几何</button>
    <button class="tab-btn px-4 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-sm font-medium cursor-pointer" data-tab="t4" data-active="false">问题 4 · PDE 与预警</button>
  </nav>

  <!-- Tab 1: 数论 -->
  <section id="panel-t1" class="tab-panel space-y-4">
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <div class="flex items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">7 尺度极值统计量 W_max 演化（p = 11 → 131）</h2>
          <label class="text-xs text-[var(--muted-foreground)] flex items-center gap-1.5">
            <input type="checkbox" id="t1-log" class="cursor-pointer"> 对数纵轴
          </label>
        </div>
        <canvas id="c-t1-wmax" height="270"></canvas>
        <p class="text-xs text-[var(--muted-foreground)]">legendre_parabola_field 在线性通道中完全隐身（峰均比精准等于 (p+1)/p），抛物线去切变通道瞬间暴冲至 W_max=99.005（p=131）。</p>
      </div>
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <h2 class="text-sm font-semibold">Gumbel 理论期望 vs 白噪声 Monte Carlo 经验分布</h2>
        <canvas id="c-t1-gumbel" height="270"></canvas>
        <p class="text-xs text-[var(--muted-foreground)]">误差棒表示 ±1 Std。p ≥ 23 全部满足 |Δ均值| &lt; 0.35 与 |Δ标准差| &lt; 0.15。</p>
      </div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 overflow-x-auto">
      <h3 class="text-sm font-semibold mb-2">素数塔定量指标明细（M(p) = 2p² − p + 1）</h3>
      <table id="tbl-t1" class="w-full text-xs border-collapse"></table>
    </div>
  </section>

  <!-- Tab 2: 复杂度 -->
  <section id="panel-t2" class="tab-panel hidden space-y-4">
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-sm font-semibold">12 类对象 vs 等功率谱相位随机化代理（ADPC-v3）</h2>
        <select id="t2-metric" class="text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)]">
          <option value="c3">展示 C_AD^(3)（原场 vs 代理均值）</option>
          <option value="Z">展示对抗分离 Z-score</option>
          <option value="phi">展示相位相干因子 Φ_phase</option>
          <option value="c2">对比旧版 C_AD^(2)</option>
        </select>
      </div>
      <canvas id="c-t2-bar" height="310"></canvas>
      <p class="text-xs text-[var(--muted-foreground)]">110 个非平凡相位代理最大 2D 功率谱误差 9.100e-16；常数/单频/双频正弦场严格归零，白噪声与 SHA-256 被压制至 0.00013 以下。</p>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 overflow-x-auto">
      <h3 class="text-sm font-semibold mb-2">复杂度排序与相位对抗分离明细表</h3>
      <table id="tbl-t2" class="w-full text-xs border-collapse"></table>
    </div>
  </section>

  <!-- Tab 3: 逆问题与几何 -->
  <section id="panel-t3" class="tab-panel hidden space-y-4">
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">含噪断层重建相变曲线（PSNR vs 视角数 K）</h2>
          <div class="flex items-center gap-2 text-xs">
            <select id="t3-field" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)]">
              <option value="shock_vortex_field">shock_vortex_field</option>
              <option value="structured_scene">structured_scene</option>
              <option value="ulam_prime_spiral">ulam_prime_spiral</option>
            </select>
            <select id="t3-sigma" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)]">
              <option value="0">σ = 0.0</option>
              <option value="2">σ = 2.0</option>
              <option value="5" selected>σ = 5.0</option>
              <option value="10">σ = 10.0</option>
            </select>
          </div>
        </div>
        <canvas id="c-t3-pt" height="270"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">重构切片热力图对比（23 × 23）</h2>
          <select id="t3-snap" class="text-xs px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] text-[var(--foreground)]"></select>
        </div>
        <div class="grid grid-cols-4 gap-2 text-center text-xs">
          <div><canvas id="c-t3-h0" height="120"></canvas><div class="text-[var(--muted-foreground)] mt-1">真值 Orig</div></div>
          <div><canvas id="c-t3-h1" height="120"></canvas><div class="text-[var(--muted-foreground)] mt-1">min_norm</div></div>
          <div><canvas id="c-t3-h2" height="120"></canvas><div class="text-[var(--muted-foreground)] mt-1">pocs_adtc</div></div>
          <div><canvas id="c-t3-h3" height="120"></canvas><div class="text-[var(--muted-foreground)] mt-1 font-medium">admm_tv_adtc</div></div>
        </div>
        <div id="t3-calib-box" class="mt-3 p-3 rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-xs space-y-1"></div>
      </div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 overflow-x-auto">
      <h3 class="text-sm font-semibold mb-2">多视角 Huber-IRLS 鲁棒三角测量误差对比</h3>
      <table id="tbl-t3" class="w-full text-xs border-collapse"></table>
    </div>
  </section>

  <!-- Tab 4: PDE 与预警 -->
  <section id="panel-t4" class="tab-panel hidden space-y-4">
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <h2 class="text-sm font-semibold">Swift–Hohenberg 慢坡临界预警（Var 与 AC(1)）</h2>
        <canvas id="c-t4-ews" height="250"></canvas>
        <p id="t4-ews-note" class="text-xs text-[var(--muted-foreground)]"></p>
      </div>
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <h2 class="text-sm font-semibold">2D 不可压 Navier–Stokes 径向能谱（对数双轴，k⁻³ 参考线）</h2>
        <canvas id="c-t4-spec" height="250"></canvas>
        <p id="t4-ns-note" class="text-xs text-[var(--muted-foreground)]"></p>
      </div>
    </div>
    <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
      <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <h2 class="text-sm font-semibold">Gray–Scott 12 点 4 相态自动分类缩略图（12 / 12 准确）</h2>
        <div id="gs-grid" class="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5 text-xs"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-2">
        <h2 class="text-sm font-semibold">2D NS 间歇性涡丝末态与曲率演化</h2>
        <canvas id="c-t4-vort" height="170"></canvas>
        <canvas id="c-t4-kurt" height="120"></canvas>
      </div>
    </div>
  </section>

  <!-- 底部断言总览 -->
  <footer class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-4 space-y-3">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2 class="text-sm font-semibold">v3.0 全量断言与隔离回归自检面板（D1..G5）</h2>
      <span id="summary-meta" class="text-xs text-[var(--muted-foreground)]"></span>
    </div>
    <div id="assertions-grid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2 text-xs"></div>
  </footer>
</div>

<script id="adtc-v3-data" type="application/json">__PAYLOAD__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("adtc-v3-data").textContent);

  function getTheme() {
    const cs = getComputedStyle(document.documentElement);
    const pick = (name, fallback) => (cs.getPropertyValue(name) || "").trim() || fallback;
    return {
      fg: pick("--foreground", "#222222"),
      muted: pick("--muted-foreground", "#666666"),
      border: pick("--border", "#cccccc"),
      card: pick("--card", "#f7f7f7"),
      bg: pick("--background", "#f2f2f2"),
      primary: pick("--primary", "#2f6feb"),
      c1: pick("--chart-1", "#2f6feb"),
      c2: pick("--chart-2", "#d97706"),
      c3: pick("--chart-3", "#0f766e"),
      c4: pick("--chart-4", "#be123c"),
    };
  }

  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(160, Math.floor(rect.width));
    const h = Math.max(100, Math.floor(canvas.getAttribute("height") || rect.height || 240));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawAxes(ctx, pad, w, h, th, xLabels, yMin, yMax, yFmt) {
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    ctx.strokeStyle = th.border;
    ctx.lineWidth = 1;
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillStyle = th.muted;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ph * (1 - i / 4);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      const val = yMin + (yMax - yMin) * (i / 4);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(yFmt ? yFmt(val) : val.toFixed(1), pad.l - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const n = xLabels.length;
    xLabels.forEach((lbl, i) => {
      if (lbl === null || lbl === undefined || lbl === "") return;
      const x = n === 1 ? pad.l + pw / 2 : pad.l + (pw * i) / (n - 1);
      ctx.fillText(String(lbl), x, h - pad.b + 6);
    });
    return { pw, ph };
  }

  function renderHeatmap(canvas, mat, th, diverging) {
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const rows = mat.length, cols = mat[0].length;
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = mat[i][j];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    const span = Math.max(1e-9, mx - mn);
    const cw = w / cols, ch = h / rows;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const t = (mat[i][j] - mn) / span;
        if (diverging) {
          const r = Math.round(45 + 195 * Math.max(0, t - 0.5) * 2);
          const b = Math.round(45 + 195 * Math.max(0, 0.5 - t) * 2);
          const g = Math.round(45 + 165 * (1 - Math.abs(t - 0.5) * 2));
          ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")";
        } else {
          const lum = Math.round(28 + 215 * t);
          ctx.fillStyle = "rgb(" + lum + "," + Math.round(lum * 0.92 + 12) + "," + Math.round(255 - (255 - lum) * 0.55) + ")";
        }
        ctx.fillRect(j * cw, i * ch, cw + 0.6, ch + 0.6);
      }
    }
    ctx.strokeStyle = th.border;
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  }

  // ---- KPI 与底部断言 ----
  function renderStaticShell() {
    const s = DATA.summary;
    document.getElementById("badge-all").textContent = s.all_passed ? "19/19 断言 PASS" : "存在失败项";
    const lastM1 = DATA.m1.scales[DATA.m1.scales.length - 1];
    const kpis = [
      { label: "M1 抛物线通道 / Ulam W_max", val: lastM1.objects.ulam_prime_spiral.W.toFixed(2), sub: "p=131, M=" + lastM1.M.toLocaleString() },
      { label: "M2 structured_scene 对抗 Z", val: "+21.33σ", sub: "110 代理谱误差 ≤ 9.10e-16" },
      { label: "M3 5-DoF 自校准 RMSE 降幅", val: DATA.m3.calibration.rmse_red.toFixed(1) + "%", sub: "基线恒为 " + DATA.m3.calibration.B_after.toFixed(1) },
      { label: "M4 EWS / NS 能谱斜率", val: DATA.m4.ns2d.alpha.toFixed(3), sub: "τ(AC1)=" + DATA.m4.sh_ews.tau_ac1.toFixed(3) + " · GS 12/12" },
    ];
    document.getElementById("kpi-row").innerHTML = kpis.map(k =>
      '<div class="rounded-lg border border-[var(--border)] bg-[var(--background)] px-3.5 py-2.5">' +
        '<div class="text-xs text-[var(--muted-foreground)]">' + k.label + '</div>' +
        '<div class="text-lg font-bold mt-0.5">' + k.val + '</div>' +
        '<div class="text-xs text-[var(--muted-foreground)] mt-0.5">' + k.sub + '</div>' +
      '</div>'
    ).join("");

    document.getElementById("summary-meta").textContent =
      "v3 断言 " + s.v3_passed + "/" + s.v3_total + " · v1/v2 隔离回归 " + s.reg_passed + "/" + s.reg_total + " · 受保护文件 " + s.prot_ok + "/" + s.prot_total + " 零改动";
    document.getElementById("assertions-grid").innerHTML = s.assertions.map(a =>
      '<div class="rounded-lg border border-[var(--border)] bg-[var(--background)] px-3 py-2 flex items-start justify-between gap-2">' +
        '<div><div class="font-medium">' + a.milestone + ' · ' + a.id + '</div>' +
        '<div class="text-[var(--muted-foreground)] mt-0.5 leading-snug">' + a.detail.slice(0, 88) + (a.detail.length > 88 ? "…" : "") + '</div></div>' +
        '<span class="shrink-0 px-2 py-0.5 rounded-full text-xs font-semibold ' +
          (a.passed ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'bg-[var(--secondary)] text-[var(--foreground)]') + '">' +
          (a.passed ? "PASS" : "FAIL") + '</span>' +
      '</div>'
    ).join("");

    // T1 table
    document.getElementById("tbl-t1").innerHTML =
      '<thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">' +
      '<th class="py-1.5 pr-2">p</th><th class="py-1.5 pr-2">M(p)</th><th class="py-1.5 pr-2">Ulam 线谱 P/M</th>' +
      '<th class="py-1.5 pr-2">Ulam W_max</th><th class="py-1.5 pr-2">Legendre 线谱 P/M</th>' +
      '<th class="py-1.5 pr-2">Legendre W_max</th><th class="py-1.5 pr-2">π p_G</th><th class="py-1.5 pr-2">SHA-256 p_G</th><th class="py-1.5">μ p_G</th>' +
      '</tr></thead><tbody>' + DATA.m1.scales.map(s =>
        '<tr class="border-b border-[var(--border)]/50">' +
        '<td class="py-1.5 pr-2 font-medium">' + s.p + '</td>' +
        '<td class="py-1.5 pr-2">' + s.M.toLocaleString() + '</td>' +
        '<td class="py-1.5 pr-2">' + s.objects.ulam_prime_spiral.linPM.toFixed(4) + '</td>' +
        '<td class="py-1.5 pr-2">' + s.objects.ulam_prime_spiral.W.toFixed(3) + '</td>' +
        '<td class="py-1.5 pr-2">' + s.objects.legendre_parabola_field.linPM.toFixed(6) + '</td>' +
        '<td class="py-1.5 pr-2 font-medium">' + s.objects.legendre_parabola_field.W.toFixed(3) + '</td>' +
        '<td class="py-1.5 pr-2">' + Number(s.objects.pi_digits.pG).toFixed(4) + '</td>' +
        '<td class="py-1.5 pr-2">' + Number(s.objects.sha256_prng.pG).toFixed(4) + '</td>' +
        '<td class="py-1.5">' + Number(s.objects.mobius_mu.pG).toFixed(4) + '</td></tr>'
      ).join("") + '</tbody>';

    // T2 table
    document.getElementById("tbl-t2").innerHTML =
      '<thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">' +
      '<th class="py-1.5 pr-2">对象</th><th class="py-1.5 pr-2">C_AD^(2)</th><th class="py-1.5 pr-2">Φ_phase</th>' +
      '<th class="py-1.5 pr-2">Θ_topo</th><th class="py-1.5 pr-2">C_AD^(3)</th><th class="py-1.5 pr-2">代理均值</th>' +
      '<th class="py-1.5 pr-2">倍比 R</th><th class="py-1.5">Z-score</th></tr></thead><tbody>' +
      DATA.m2.objects.map(o =>
        '<tr class="border-b border-[var(--border)]/50">' +
        '<td class="py-1.5 pr-2 font-medium">' + o.name + '</td>' +
        '<td class="py-1.5 pr-2">' + o.c2.toFixed(5) + '</td>' +
        '<td class="py-1.5 pr-2">' + o.phi.toFixed(4) + '</td>' +
        '<td class="py-1.5 pr-2">' + o.theta.toFixed(4) + '</td>' +
        '<td class="py-1.5 pr-2 font-semibold">' + o.c3.toFixed(6) + '</td>' +
        '<td class="py-1.5 pr-2">' + o.mu_surr.toFixed(6) + '</td>' +
        '<td class="py-1.5 pr-2">' + (o.R === null ? "—" : o.R.toFixed(2) + "x") + '</td>' +
        '<td class="py-1.5">' + o.Z.toFixed(2) + '</td></tr>'
      ).join("") + '</tbody>';

    // T3 snapshots dropdown & calib box & table
    const snapSel = document.getElementById("t3-snap");
    snapSel.innerHTML = Object.keys(DATA.m3.snapshots).map(k => '<option value="' + k + '">' + k + '</option>').join("");
    const c = DATA.m3.calibration;
    document.getElementById("t3-calib-box").innerHTML =
      '<div class="font-semibold">5-DoF 无塌缩双零点外参自校准（' + c.n_points + ' 点 / ' + c.n_outliers + ' 外点 / ' + c.lm_iters + ' 次 LM）</div>' +
      '<div>内点 3D RMSE：' + c.rmse_before.toFixed(4) + ' → <strong>' + c.rmse_after.toFixed(4) + '</strong>（降幅 ' + c.rmse_red.toFixed(2) + '%）</div>' +
      '<div>中位对极残差：' + c.epi_before.toFixed(4) + ' → <strong>' + c.epi_after.toFixed(4) + '</strong>（降幅 ' + c.epi_red.toFixed(2) + '%）</div>' +
      '<div>基线方向误差：' + c.dir_before.toFixed(3) + '° → ' + c.dir_after.toFixed(3) + '° · 旋转误差：' + c.rot_before.toFixed(3) + '° → ' + c.rot_after.toFixed(3) + '° · 基线长度恒为 ' + c.B_after.toFixed(6) + '</div>';

    document.getElementById("tbl-t3").innerHTML =
      '<thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">' +
      '<th class="py-1.5 pr-2">视角数</th><th class="py-1.5 pr-2">σ_pix</th><th class="py-1.5 pr-2">离群视角</th>' +
      '<th class="py-1.5 pr-2">普通 L2 误差</th><th class="py-1.5 pr-2">Huber-IRLS 误差</th><th class="py-1.5">误差降幅</th></tr></thead><tbody>' +
      DATA.m3.triangulation.map(r =>
        '<tr class="border-b border-[var(--border)]/50">' +
        '<td class="py-1.5 pr-2">' + r.n_cam + '</td><td class="py-1.5 pr-2">' + r.sigma.toFixed(2) + '</td>' +
        '<td class="py-1.5 pr-2">' + r.out + '</td><td class="py-1.5 pr-2">' + r.l2.toFixed(4) + '</td>' +
        '<td class="py-1.5 pr-2 font-medium">' + r.huber.toFixed(4) + '</td><td class="py-1.5">' + r.red.toFixed(2) + '%</td></tr>'
      ).join("") + '</tbody>';

    // T4 notes & GS cards
    document.getElementById("t4-ews-note").textContent =
      "静态扫描 γ_SH=" + DATA.m4.sh_static.gamma.toFixed(6) + " (R²=" + DATA.m4.sh_static.gamma_r2.toFixed(6) + "), β=" + DATA.m4.sh_static.beta.toFixed(6) +
      " | 慢坡预警 τ(Var)=" + DATA.m4.sh_ews.tau_var.toFixed(4) + ", τ(AC1)=" + DATA.m4.sh_ews.tau_ac1.toFixed(4);
    document.getElementById("t4-ns-note").textContent =
      "能量耗散平均相对残差 " + DATA.m4.ns2d.mean_res.toExponential(2) + " · 末段斜率 α_NS=" + DATA.m4.ns2d.alpha.toFixed(4) +
      " (R²=" + DATA.m4.ns2d.alpha_r2.toFixed(4) + ") · max Kurt(|∇ω|)=" + DATA.m4.ns2d.kurt_max.toFixed(3) + " (" + DATA.m4.ns2d.kurt_ratio.toFixed(2) + "x)";

    document.getElementById("gs-grid").innerHTML = DATA.m4.gray_scott.records.map(rec =>
      '<div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-1.5 text-center">' +
        '<canvas id="gs-c-' + rec.i + '" height="68"></canvas>' +
        '<div class="font-medium mt-1">' + rec.pred + '</div>' +
        '<div class="text-[var(--muted-foreground)]">(' + rec.F.toFixed(3) + ', ' + rec.k.toFixed(3) + ')</div>' +
      '</div>'
    ).join("");
  }

  // ---- 图表渲染 ----
  function drawTab1(th) {
    const useLog = document.getElementById("t1-log").checked;
    const scales = DATA.m1.scales;
    const c1 = document.getElementById("c-t1-wmax");
    const { ctx, w, h } = prepCanvas(c1);
    ctx.clearRect(0, 0, w, h);
    const series = [
      { key: "legendre_parabola_field", label: "Legendre", color: th.c4 },
      { key: "ulam_prime_spiral", label: "Ulam", color: th.c1 },
      { key: "pi_digits", label: "π", color: th.c2 },
      { key: "sha256_prng", label: "SHA-256", color: th.c3 },
    ];
    const tx = v => useLog ? Math.log10(Math.max(1, v)) : v;
    let ymax = 0;
    scales.forEach(s => series.forEach(sr => { if (s.objects[sr.key]) ymax = Math.max(ymax, tx(s.objects[sr.key].W)); }));
    ymax = Math.ceil(ymax * 1.12 * 10) / 10;
    const pad = { l: 48, r: 16, t: 26, b: 28 };
    const { pw, ph } = drawAxes(ctx, pad, w, h, th, scales.map(s => "p=" + s.p), 0, ymax, v => useLog ? Math.pow(10, v).toFixed(0) : v.toFixed(0));
    series.forEach((sr, idx) => {
      ctx.strokeStyle = sr.color; ctx.fillStyle = sr.color; ctx.lineWidth = 2;
      ctx.beginPath();
      scales.forEach((s, i) => {
        const x = pad.l + (pw * i) / (scales.length - 1);
        const y = pad.t + ph * (1 - tx(s.objects[sr.key].W) / ymax);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      scales.forEach((s, i) => {
        const x = pad.l + (pw * i) / (scales.length - 1);
        const y = pad.t + ph * (1 - tx(s.objects[sr.key].W) / ymax);
        ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
      });
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("● " + sr.label, pad.l + idx * 82, 12);
    });

    const c2 = document.getElementById("c-t1-gumbel");
    const gctx = prepCanvas(c2);
    gctx.ctx.clearRect(0, 0, gctx.w, gctx.h);
    const pad2 = { l: 48, r: 16, t: 24, b: 28 };
    const g2 = drawAxes(gctx.ctx, pad2, gctx.w, gctx.h, th, scales.map(s => "p=" + s.p), 2.0, 4.8, v => v.toFixed(1));
    scales.forEach((s, i) => {
      const x = pad2.l + (g2.pw * i) / (scales.length - 1);
      const yT = pad2.t + g2.ph * (1 - (s.theo_mean - 2.0) / 2.8);
      const yE = pad2.t + g2.ph * (1 - (s.emp_mean - 2.0) / 2.8);
      const yLo = pad2.t + g2.ph * (1 - (s.emp_mean - s.emp_std - 2.0) / 2.8);
      const yHi = pad2.t + g2.ph * (1 - (s.emp_mean + s.emp_std - 2.0) / 2.8);
      gctx.ctx.strokeStyle = th.c1; gctx.ctx.lineWidth = 2;
      gctx.ctx.beginPath(); gctx.moveTo(x, yLo); gctx.lineTo(x, yHi); gctx.stroke();
      gctx.ctx.fillStyle = th.c1; gctx.ctx.beginPath(); gctx.ctx.arc(x, yE, 4, 0, Math.PI * 2); gctx.ctx.fill();
      gctx.ctx.fillStyle = th.c2; gctx.ctx.fillRect(x - 3.5, yT - 3.5, 7, 7);
    });
    gctx.ctx.font = "12px system-ui, sans-serif"; gctx.ctx.textAlign = "left";
    gctx.ctx.fillStyle = th.c1; gctx.ctx.fillText("● 经验均值±Std", pad2.l, 12);
    gctx.ctx.fillStyle = th.c2; gctx.ctx.fillText("■ Gumbel 理论期望", pad2.l + 118, 12);
  }

  function drawTab2(th) {
    const mode = document.getElementById("t2-metric").value;
    const c = document.getElementById("c-t2-bar");
    const { ctx, w, h } = prepCanvas(c);
    ctx.clearRect(0, 0, w, h);
    const items = DATA.m2.objects;
    let ymin = 0, ymax = 0;
    items.forEach(o => {
      const v = o[mode];
      if (v < ymin) ymin = v;
      if (v > ymax) ymax = v;
      if (mode === "c3" && o.mu_surr > ymax) ymax = o.mu_surr;
    });
    if (ymin < 0) ymin = Math.floor(ymin * 1.15);
    ymax = ymax * 1.15 || 1;
    const pad = { l: 54, r: 16, t: 24, b: 86 };
    const { pw, ph } = drawAxes(ctx, pad, w, h, th, items.map(() => ""), ymin, ymax, v => mode === "c3" || mode === "c2" ? v.toFixed(3) : v.toFixed(1));
    const slot = pw / items.length;
    const bw = Math.max(8, mode === "c3" ? slot * 0.36 : slot * 0.6);
    const y0 = pad.t + ph * (1 - (0 - ymin) / (ymax - ymin));
    items.forEach((o, i) => {
      const cx = pad.l + slot * (i + 0.5);
      const val = o[mode];
      const y = pad.t + ph * (1 - (val - ymin) / (ymax - ymin));
      ctx.fillStyle = th.c1;
      ctx.fillRect(mode === "c3" ? cx - bw - 1 : cx - bw / 2, Math.min(y, y0), bw, Math.abs(y0 - y));
      if (mode === "c3") {
        const ys = pad.t + ph * (1 - (o.mu_surr - ymin) / (ymax - ymin));
        ctx.fillStyle = th.c2;
        ctx.fillRect(cx + 1, Math.min(ys, y0), bw, Math.abs(y0 - ys));
      }
      ctx.save();
      ctx.translate(cx, h - pad.b + 8);
      ctx.rotate(-0.48);
      ctx.fillStyle = th.muted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(o.name.replace("_field", ""), 0, 0);
      ctx.restore();
    });
    ctx.font = "12px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillStyle = th.c1; ctx.fillText("■ 原场 " + mode, pad.l, 12);
    if (mode === "c3") { ctx.fillStyle = th.c2; ctx.fillText("■ 相位代理均值", pad.l + 100, 12); }
  }

  function drawTab3(th) {
    const field = document.getElementById("t3-field").value;
    const sig = Number(document.getElementById("t3-sigma").value);
    const rows = (DATA.m3.phase_transition[field] || []).filter(r => Math.abs(r.s - sig) < 0.01).sort((a, b) => a.k - b.k);
    const c = document.getElementById("c-t3-pt");
    const { ctx, w, h } = prepCanvas(c);
    ctx.clearRect(0, 0, w, h);
    if (rows.length > 0) {
      const series = [
        { k: "p_admm", label: "ADMM-TV+ADTC", color: th.c1 },
        { k: "p_iso", label: "ADMM-TV-Iso", color: th.c3 },
        { k: "p_pocs", label: "POCS+ADTC", color: th.c2 },
        { k: "p_mn", label: "min_norm", color: th.c4 },
      ];
      let ymin = Infinity, ymax = -Infinity;
      rows.forEach(r => series.forEach(sr => { ymin = Math.min(ymin, r[sr.k]); ymax = Math.max(ymax, r[sr.k]); }));
      ymin = Math.floor(ymin - 1.5); ymax = Math.ceil(ymax + 1.5);
      const pad = { l: 48, r: 16, t: 26, b: 28 };
      const { pw, ph } = drawAxes(ctx, pad, w, h, th, rows.map(r => "K=" + r.k), ymin, ymax, v => v.toFixed(0) + "dB");
      series.forEach((sr, idx) => {
        ctx.strokeStyle = sr.color; ctx.fillStyle = sr.color; ctx.lineWidth = 2;
        ctx.beginPath();
        rows.forEach((r, i) => {
          const x = rows.length === 1 ? pad.l + pw / 2 : pad.l + (pw * i) / (rows.length - 1);
          const y = pad.t + ph * (1 - (r[sr.k] - ymin) / (ymax - ymin));
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.font = "12px system-ui, sans-serif"; ctx.textAlign = "left";
        ctx.fillText("● " + sr.label, pad.l + idx * 102, 12);
      });
    }
    const snap = DATA.m3.snapshots[document.getElementById("t3-snap").value];
    if (snap) {
      renderHeatmap(document.getElementById("c-t3-h0"), snap.orig, th, false);
      renderHeatmap(document.getElementById("c-t3-h1"), snap.min_norm, th, false);
      renderHeatmap(document.getElementById("c-t3-h2"), snap.pocs_adtc, th, false);
      renderHeatmap(document.getElementById("c-t3-h3"), snap.admm_tv_adtc, th, false);
    }
  }

  function drawTab4(th) {
    // EWS
    const ews = DATA.m4.sh_ews.series;
    const c1 = document.getElementById("c-t4-ews");
    const e1 = prepCanvas(c1); e1.ctx.clearRect(0, 0, e1.w, e1.h);
    const pad1 = { l: 46, r: 16, t: 24, b: 28 };
    const g1 = drawAxes(e1.ctx, pad1, e1.w, e1.h, th, ews.t.map((v, i) => i % 50 === 0 ? v.toFixed(0) : ""), 0, 1.05, v => v.toFixed(2));
    e1.ctx.strokeStyle = th.c1; e1.ctx.lineWidth = 2; e1.ctx.beginPath();
    let started = false;
    ews.ac1.forEach((v, i) => {
      if (v === null) return;
      const x = pad1.l + (g1.pw * i) / (ews.t.length - 1);
      const y = pad1.t + g1.ph * (1 - Math.max(0, Math.min(1.05, v)) / 1.05);
      if (!started) { e1.ctx.moveTo(x, y); started = true; } else e1.ctx.lineTo(x, y);
    });
    e1.ctx.stroke();
    let vmax = 0; ews.var.forEach(v => { if (v !== null && v > vmax) vmax = v; }); vmax = vmax || 1;
    e1.ctx.strokeStyle = th.c2; e1.ctx.lineWidth = 2; e1.ctx.beginPath(); started = false;
    ews.var.forEach((v, i) => {
      if (v === null) return;
      const x = pad1.l + (g1.pw * i) / (ews.t.length - 1);
      const y = pad1.t + g1.ph * (1 - v / vmax);
      if (!started) { e1.ctx.moveTo(x, y); started = true; } else e1.ctx.lineTo(x, y);
    });
    e1.ctx.stroke();
    e1.ctx.font = "12px system-ui, sans-serif"; e1.ctx.textAlign = "left";
    e1.ctx.fillStyle = th.c1; e1.ctx.fillText("— AC(1)", pad1.l, 12);
    e1.ctx.fillStyle = th.c2; e1.ctx.fillText("— 归一化 Var", pad1.l + 74, 12);

    // NS radial spectrum (log-log)
    const ns = DATA.m4.ns2d;
    const c2 = document.getElementById("c-t4-spec");
    const e2 = prepCanvas(c2); e2.ctx.clearRect(0, 0, e2.w, e2.h);
    const pts = ns.spec_k.map((k, i) => ({ lk: Math.log10(k), le: Math.log10(Math.max(1e-12, ns.spec_tail[i])), k })).filter(p => p.k >= 1);
    const xmin = Math.min(...pts.map(p => p.lk)), xmax = Math.max(...pts.map(p => p.lk));
    const ymin = Math.min(...pts.map(p => p.le)), ymax = Math.max(...pts.map(p => p.le));
    const pad2 = { l: 48, r: 16, t: 24, b: 28 };
    const g2 = drawAxes(e2.ctx, pad2, e2.w, e2.h, th, ["k=1", "k=3", "k=10", "k=30"], ymin, ymax, v => v.toFixed(1));
    e2.ctx.strokeStyle = th.c1; e2.ctx.lineWidth = 2; e2.ctx.beginPath();
    pts.forEach((p, i) => {
      const x = pad2.l + g2.pw * (p.lk - xmin) / (xmax - xmin);
      const y = pad2.t + g2.ph * (1 - (p.le - ymin) / (ymax - ymin));
      if (i === 0) e2.ctx.moveTo(x, y); else e2.ctx.lineTo(x, y);
    });
    e2.ctx.stroke();
    // k^-3 reference over k in [6,18]
    const refK1 = 6, refK2 = 18;
    const baseP = pts.find(p => p.k === 6) || pts[0];
    e2.ctx.setLineDash([5, 4]); e2.ctx.strokeStyle = th.c4; e2.ctx.lineWidth = 1.6;
    e2.ctx.beginPath();
    e2.ctx.moveTo(pad2.l + g2.pw * (Math.log10(refK1) - xmin) / (xmax - xmin), pad2.t + g2.ph * (1 - (baseP.le - ymin) / (ymax - ymin)));
    e2.ctx.lineTo(pad2.l + g2.pw * (Math.log10(refK2) - xmin) / (xmax - xmin), pad2.t + g2.ph * (1 - (baseP.le - 3 * Math.log10(refK2 / refK1) - ymin) / (ymax - ymin)));
    e2.ctx.stroke(); e2.ctx.setLineDash([]);
    e2.ctx.font = "12px system-ui, sans-serif"; e2.ctx.textAlign = "left";
    e2.ctx.fillStyle = th.c1; e2.ctx.fillText("— 末段平均谱", pad2.l, 12);
    e2.ctx.fillStyle = th.c4; e2.ctx.fillText("-- k⁻³ 参考", pad2.l + 100, 12);

    // Gray-Scott thumbs
    DATA.m4.gray_scott.records.forEach(rec => {
      const cv = document.getElementById("gs-c-" + rec.i);
      if (cv) renderHeatmap(cv, rec.thumb, th, false);
    });

    // Vorticity thumb + kurtosis
    renderHeatmap(document.getElementById("c-t4-vort"), ns.thumb, th, true);
    const ck = document.getElementById("c-t4-kurt");
    const ek = prepCanvas(ck); ek.ctx.clearRect(0, 0, ek.w, ek.h);
    const kmin = Math.min(...ns.frames_kurt) * 0.9, kmax = Math.max(...ns.frames_kurt) * 1.08;
    const padk = { l: 42, r: 10, t: 18, b: 22 };
    const gk = drawAxes(ek.ctx, padk, ek.w, ek.h, th, ns.frames_t.map((v, i) => i % 13 === 0 ? v.toFixed(1) : ""), kmin, kmax, v => v.toFixed(1));
    ek.ctx.strokeStyle = th.c3; ek.ctx.lineWidth = 2; ek.ctx.beginPath();
    ns.frames_kurt.forEach((v, i) => {
      const x = padk.l + (gk.pw * i) / (ns.frames_kurt.length - 1);
      const y = padk.t + gk.ph * (1 - (v - kmin) / (kmax - kmin));
      if (i === 0) ek.ctx.moveTo(x, y); else ek.ctx.lineTo(x, y);
    });
    ek.ctx.stroke();
    ek.ctx.font = "12px system-ui, sans-serif"; ek.ctx.fillStyle = th.c3; ek.ctx.textAlign = "left";
    ek.ctx.fillText("Kurt(|∇ω|)", padk.l, 10);
  }

  let activeTab = "t1";
  function renderActive() {
    const th = getTheme();
    if (activeTab === "t1") drawTab1(th);
    else if (activeTab === "t2") drawTab2(th);
    else if (activeTab === "t3") drawTab3(th);
    else if (activeTab === "t4") drawTab4(th);
  }

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      activeTab = btn.getAttribute("data-tab");
      document.querySelectorAll(".tab-btn").forEach(b => b.setAttribute("data-active", b === btn ? "true" : "false"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("hidden", p.id !== "panel-" + activeTab));
      renderActive();
    });
  });

  ["t1-log", "t2-metric", "t3-field", "t3-sigma", "t3-snap"].forEach(id => {
    document.getElementById(id).addEventListener("change", renderActive);
  });
  window.addEventListener("themechange", renderActive);
  window.addEventListener("resize", renderActive);

  renderStaticShell();
  renderActive();
})();
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    json_str = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    json_str = json_str.replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD__", json_str)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    size = os.path.getsize(OUT_HTML)
    print(f"Generated {OUT_HTML} ({size} bytes = {size/1024:.2f} KB)")
    if size >= 400 * 1024:
        raise SystemExit(f"HTML exceeds 400 KB limit: {size}")


if __name__ == "__main__":
    main()
