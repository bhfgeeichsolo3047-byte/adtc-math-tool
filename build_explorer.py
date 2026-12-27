# -*- coding: utf-8 -*-
"""构建 ADTC 交互式数学探索器 ``adtc_explorer.html``（自包含单文件）。

运行方式::

    python build_explorer.py

数据来源：直接 import 现有 ``adtc_core`` 与 ``run_benchmarks``，对 9 类 23x23
基准对象计算真实精确指标（ADPC / D₄ 对称破缺 / SL(2,F₂₃) 24 方向谱 / 扩散轨迹），
并把初始场 H0（保留 3 位小数）、自适应扩散系数 kappa/gamma 与全部精确指标内联进
HTML；浏览器端用 60 行等价 JS（周期结构张量 + 各向异性扩散流）逐帧重建 0..35 步
的 H / K / FA / 主特征向量张量，支持零卡顿拖动与播放。
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

import adtc_core as core
import run_benchmarks as rb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_HTML = os.path.join(HERE, "adtc_explorer.html")

P = rb.P
STEPS = rb.STEPS
DT = rb.DT
VMAX = rb.VMAX
K_HALF = rb.K_HALF
SIGMA = 1.0
ALPHA = 0.04
THEORY_B_D4 = 451.0 / 528.0          # p=23 奇环面 D4 轨道计数理论值 ≈ 0.85417
PARSEVAL_DIR = 1.0 / 24.0            # 24 个素斜率方向的 Parseval 均值口径 1/24 ≈ 0.0417

OBJECT_SPECS = [
    ("random_white_noise", "随机白噪声", "白噪声", rb.gen_random_white_noise),
    ("pi_digits", "π 数字矩阵", "π 数字", rb.gen_pi_digits),
    ("ulam_prime_spiral", "乌拉姆素数螺旋", "素数螺旋", rb.gen_ulam_prime_spiral),
    ("mobius_mu", "莫比乌斯 μ(n)", "μ(n)", rb.gen_mobius_mu),
    ("rule30_ca", "Rule 30 元胞自动机", "Rule 30", rb.gen_rule30_ca),
    ("rule110_ca", "Rule 110 元胞自动机", "Rule 110", rb.gen_rule110_ca),
    ("sha256_prng", "SHA-256 伪随机", "SHA-256", rb.gen_sha256_prng),
    ("structured_scene", "强结构多尺度场", "强结构场", rb.gen_structured_scene),
    ("shock_vortex_field", "激波涡旋奇点场", "激波旋涡", rb.gen_shock_vortex_field),
]


# ---------------------------------------------------------------------------
# 精确数据提取（全部来自 adtc_core / run_benchmarks 的真实计算）
# ---------------------------------------------------------------------------

def build_object(key: str, label: str, short: str, fn) -> Dict[str, Any]:
    """对单个基准对象计算全部指标并打包为紧凑 JSON 结构。"""
    H = np.asarray(fn(), dtype=np.float64)
    st = core.compute_structure_tensor(H, sigma=SIGMA)
    sl2 = core.sl2_arithmetic_spectrum(H)
    sym = core.symmetry_breaking_d4(H)
    diff = core.run_tensor_diffusion(H, steps=STEPS, dt=DT, sigma=SIGMA, k_half=K_HALF)
    ent = core.spectral_entropy(H)

    mean_abs_k0 = float(st["mean_abs_K"])
    k_norm0 = mean_abs_k0 / (mean_abs_k0 + K_HALF)
    h0 = [round(float(v), 3) for v in H.ravel()]
    traj = [
        [round(float(pt["energy_surv"]), 6), round(float(pt["mean_FA"]), 6),
         round(float(pt["K_norm"]), 6)]
        for pt in diff["trajectory"]
    ]
    metrics = {
        "ADPC": round(float(diff["ADPC"]), 6),
        "B_D4": round(float(sym["B_D4"]), 6),
        "B_mirror_x": round(float(sym["B_mirror_x"]), 6),
        "anisotropy_lr": round(float(sym["anisotropy_lr"]), 6),
        "mean_FA0": round(float(st["mean_FA"]), 6),
        "final_energy_surv": round(float(diff["final_energy_surv"]), 6),
        "peak_ratio": round(float(sl2["peak_ratio"]), 6),
        "mean_ratio": round(float(sl2["mean_ratio"]), 6),
        "peak_to_mean": round(float(sl2["peak_to_mean"]), 4),
        "dominant_index": int(sl2["dominant_index"]),
        "dominant_direction": sl2["dominant_direction"],
        "mean_abs_K0": float(f"{mean_abs_k0:.6g}"),
        "K_norm0": round(float(k_norm0), 6),
        "spec_entropy": round(float(ent), 6),
    }
    print(
        f"  [build] {label:<14s} ADPC={metrics['ADPC']:.4f} B_D4={metrics['B_D4']:.4f} "
        f"P/M={metrics['peak_to_mean']:.2f} E_fin={metrics['final_energy_surv']:.4f} "
        f"FA0={metrics['mean_FA0']:.3f} dir={sl2['dominant_index']}",
        flush=True,
    )
    return {
        "key": key,
        "label": label,
        "short": short,
        "H0": h0,
        "kappa": round(float(diff["kappa"]), 6),
        "gamma": round(float(diff["gamma"]), 6),
        "metrics": metrics,
        "sl2": [round(float(v), 6) for v in sl2["ratios"]],
        "traj": traj,
    }


def build_payload() -> Dict[str, Any]:
    objects = [build_object(*spec) for spec in OBJECT_SPECS]
    meta = {
        "p": P,
        "vmax": VMAX,
        "steps": STEPS,
        "dt": DT,
        "alpha": ALPHA,
        "sigma": SIGMA,
        "k_half": K_HALF,
        "n_dir": P + 1,
        "theory_bd4": round(THEORY_B_D4, 8),
        "parseval_dir": round(PARSEVAL_DIR, 8),
        "theory_bd4_label": "451/528 ≈ 0.854",
    }
    return {"meta": meta, "objects": objects}


# ---------------------------------------------------------------------------
# HTML 模板（全部 UI 颜色走注入的语义变量，无硬编码颜色）
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ADTC 数学可视化探索器 · 23×23 场论实验室</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)]">
<main class="max-w-[1440px] mx-auto px-4 py-5 flex flex-col gap-4">

  <header class="flex flex-col gap-1.5">
    <h1 class="text-[22px] font-semibold tracking-tight">ADTC 数学可视化探索器 · 23×23 素数网格场论实验室</h1>
    <p class="text-[13px] text-[var(--muted-foreground)]">周期环面 T²（23×23 = 529 像素）上的局部结构张量、D₄ 对称破缺、SL(2, F₂₃) 24 素斜率方向谱与各向异性扩散流 ADPC 实时探索；指标由 Python 基准精确计算后内联，画布张量逐帧等价重建。</p>
  </header>

  <section class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-wrap items-center gap-x-4 gap-y-2">
    <div class="flex items-center gap-2">
      <label for="selObj" class="text-[13px] text-[var(--muted-foreground)]">对象</label>
      <select id="selObj" class="bg-[var(--secondary)] text-[var(--secondary-foreground)] border border-[var(--border)] rounded-lg px-2 py-1.5 text-[13px]"></select>
    </div>
    <button id="btnReroll" class="bg-[var(--secondary)] text-[var(--secondary-foreground)] border border-[var(--border)] rounded-lg px-3 py-1.5 text-[13px] cursor-pointer">重新随机</button>
    <div class="flex items-center gap-2 grow min-w-[220px]">
      <label for="rngT" class="text-[13px] text-[var(--muted-foreground)] whitespace-nowrap">扩散时间 t</label>
      <input id="rngT" type="range" min="0" max="35" step="1" value="0" class="grow accent-[var(--primary)] cursor-pointer">
      <span id="lblT" class="text-[13px] font-mono w-[56px] text-right">t = 0</span>
    </div>
    <button id="btnPlay" class="bg-[var(--primary)] text-[var(--primary-foreground)] border border-[var(--border)] rounded-lg px-3 py-1.5 text-[13px] cursor-pointer">▶ 播放扩散流</button>
    <div class="flex items-center gap-1.5">
      <span class="text-[13px] text-[var(--muted-foreground)]">图层</span>
      <button id="btnLyrH" class="bg-[var(--primary)] text-[var(--primary-foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 text-[13px] cursor-pointer">高度场 H</button>
      <button id="btnLyrK" class="bg-[var(--secondary)] text-[var(--secondary-foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 text-[13px] cursor-pointer">高斯曲率 K</button>
      <button id="btnLyrFA" class="bg-[var(--secondary)] text-[var(--secondary-foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 text-[13px] cursor-pointer">各向异性 FA</button>
    </div>
    <label class="flex items-center gap-2 text-[13px] cursor-pointer select-none">
      <input id="chkDti" type="checkbox" checked class="accent-[var(--primary)] w-4 h-4">
      <span>叠加张量椭圆 (DTI)</span>
    </label>
  </section>

  <section class="grid grid-cols-2 lg:grid-cols-4 gap-3">
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-1">
      <div class="text-[12px] text-[var(--muted-foreground)]">ADPC 综合不变量</div>
      <div id="kpiAdpc" class="text-[24px] font-semibold font-mono leading-tight">—</div>
      <div id="kpiAdpcSub" class="text-[12px] text-[var(--muted-foreground)]">—</div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-1">
      <div class="text-[12px] text-[var(--muted-foreground)]">D₄ 对称破缺度（理论 0.854）</div>
      <div id="kpiD4" class="text-[24px] font-semibold font-mono leading-tight">—</div>
      <div id="kpiD4Sub" class="text-[12px] text-[var(--muted-foreground)]">—</div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-1">
      <div class="text-[12px] text-[var(--muted-foreground)]">SL(2, F₂₃) 峰均比</div>
      <div id="kpiSl2" class="text-[24px] font-semibold font-mono leading-tight">—</div>
      <div id="kpiSl2Sub" class="text-[12px] text-[var(--muted-foreground)]">—</div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-1">
      <div class="text-[12px] text-[var(--muted-foreground)]">当前帧能量留存 / 平均 FA</div>
      <div id="kpiFrame" class="text-[24px] font-semibold font-mono leading-tight">—</div>
      <div id="kpiFrameSub" class="text-[12px] text-[var(--muted-foreground)]">—</div>
    </div>
  </section>

  <section class="grid grid-cols-1 lg:grid-cols-2 gap-4">
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-2 min-w-0">
      <div class="flex items-baseline justify-between gap-2">
        <h2 class="text-[14px] font-semibold">当前帧 23×23 场热力图 + DTI 张量椭圆</h2>
        <span class="text-[12px] text-[var(--muted-foreground)]">张量主方向 v₁</span>
      </div>
      <div class="h-[320px] w-full"><canvas id="cvField" class="w-full h-full block rounded-lg"></canvas></div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-2 min-w-0">
      <div class="flex items-baseline justify-between gap-2">
        <h2 class="text-[14px] font-semibold">SL(2, F₂₃) 24 素斜率方向极坐标方向谱</h2>
        <span class="text-[12px] text-[var(--muted-foreground)]">sqrt 径向压缩</span>
      </div>
      <div class="h-[320px] w-full"><canvas id="cvRadar" class="w-full h-full block rounded-lg"></canvas></div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-2 min-w-0">
      <div class="flex items-baseline justify-between gap-2">
        <h2 class="text-[14px] font-semibold">t = 0..35 扩散演化曲线</h2>
        <span class="text-[12px] text-[var(--muted-foreground)]">点击画布跳转到对应 t</span>
      </div>
      <div class="h-[260px] w-full"><canvas id="cvEvo" class="w-full h-full block rounded-lg cursor-pointer"></canvas></div>
    </div>
    <div class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-2 min-w-0">
      <div class="flex items-baseline justify-between gap-2">
        <h2 class="text-[14px] font-semibold">9 类对象相图：D₄ 对称破缺度 × ADPC</h2>
        <span class="text-[12px] text-[var(--muted-foreground)]">点击散点切换对象</span>
      </div>
      <div class="h-[260px] w-full"><canvas id="cvPhase" class="w-full h-full block rounded-lg cursor-pointer"></canvas></div>
    </div>
  </section>

  <section class="bg-[var(--card)] border border-[var(--card-border)] rounded-xl p-3 flex flex-col gap-2 min-w-0">
    <h2 class="text-[14px] font-semibold">9 类对象汇总指标对比（点击行切换对象）</h2>
    <div class="overflow-x-auto">
      <table class="w-full text-[13px] border-collapse" id="tblSummary">
        <thead>
          <tr class="text-left text-[var(--muted-foreground)] border-b border-[var(--border)]">
            <th class="px-3 py-2 whitespace-nowrap font-medium">对象</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">ADPC</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">B_D4</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">B_mirror_x</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">左右手性 A_LR</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">初始平均 FA</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">末端能量留存</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">SL(2) 峰均比</th>
            <th class="px-3 py-2 whitespace-nowrap font-medium">主导方向</th>
          </tr>
        </thead>
        <tbody id="tblBody"></tbody>
      </table>
    </div>
  </section>

</main>
<script id="adtc-data" type="application/json">__ADTC_DATA__</script>
<script>
(function () {
  'use strict';
  var DATA = JSON.parse(document.getElementById('adtc-data').textContent);
  var META = DATA.meta;
  var P = META.p;
  var NPIX = P * P;
  var STEPS = META.steps;

  // ---------------------------------------------------------------- 主题色解析
  var probeEl = document.createElement('span');
  probeEl.style.display = 'none';
  document.body.appendChild(probeEl);
  function parseCssColor(str) {
    if (!str) return null;
    var m = str.match(/rgba?\\(([^)]+)\\)/);
    if (m) {
      var p = m[1].split(/[,\\s\\/]+/).filter(Boolean).map(Number);
      if (p.length >= 3 && isFinite(p[0]) && isFinite(p[1]) && isFinite(p[2])) return [p[0], p[1], p[2]];
    }
    m = str.match(/color\\(srgb\\s+([\\d.]+)\\s+([\\d.]+)\\s+([\\d.]+)/);
    if (m) return [parseFloat(m[1]) * 255, parseFloat(m[2]) * 255, parseFloat(m[3]) * 255];
    m = str.match(/^#([0-9a-fA-F]{6})$/);
    if (m) { var v = parseInt(m[1], 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; }
    m = str.match(/^#([0-9a-fA-F]{3})$/);
    if (m) return [parseInt(m[1][0] + m[1][0], 16), parseInt(m[1][1] + m[1][1], 16), parseInt(m[1][2] + m[1][2], 16)];
    return null;
  }
  function readVarColor(name) {
    probeEl.style.color = '';
    probeEl.style.color = 'var(' + name + ')';
    return parseCssColor(getComputedStyle(probeEl).color);
  }
  function rgbToHsl(c) {
    var r = c[0] / 255, g = c[1] / 255, b = c[2] / 255;
    var mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    var h = 0, s = 0, l = (mx + mn) / 2, d = mx - mn;
    if (d > 1e-9) {
      s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
      if (mx === r) h = (g - b) / d + (g < b ? 6 : 0);
      else if (mx === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h *= 60;
    }
    return { h: h, s: s, l: l };
  }
  function hslToRgb(h, s, l) {
    h = ((h % 360) + 360) % 360;
    s = Math.max(0, Math.min(1, s));
    l = Math.max(0, Math.min(1, l));
    var c = (1 - Math.abs(2 * l - 1)) * s;
    var hp = h / 60;
    var xx = c * (1 - Math.abs((hp % 2) - 1));
    var r = 0, g = 0, b = 0;
    if (hp < 1) { r = c; g = xx; }
    else if (hp < 2) { r = xx; g = c; }
    else if (hp < 3) { g = c; b = xx; }
    else if (hp < 4) { g = xx; b = c; }
    else if (hp < 5) { r = xx; b = c; }
    else { r = c; b = xx; }
    var m = l - c / 2;
    return [(r + m) * 255, (g + m) * 255, (b + m) * 255];
  }
  function rgbCss(c, a) {
    var al = (a === undefined) ? 1 : a;
    return 'rgba(' + Math.round(c[0]) + ',' + Math.round(c[1]) + ',' + Math.round(c[2]) + ',' + al + ')';
  }
  var THEME = null;
  function refreshTheme() {
    var fg = readVarColor('--foreground') || [0, 0, 0];
    var bg = readVarColor('--background') || fg;
    var card = readVarColor('--card') || bg;
    var muted = readVarColor('--muted-foreground') || fg;
    var border = readVarColor('--border') || muted;
    var primary = readVarColor('--primary') || fg;
    var secondary = readVarColor('--secondary') || border;
    var cands = [primary, fg, muted, secondary, border];
    var acc = { h: 210, s: 0.5, l: 0.55 };
    for (var i = 0; i < cands.length; i++) {
      var hsl = rgbToHsl(cands[i]);
      if (hsl.s >= 0.15) { acc = hsl; break; }
    }
    if (rgbToHsl(primary).s < 0.15 && rgbToHsl(muted).s < 0.15 && rgbToHsl(fg).s < 0.15) acc = { h: 210, s: 0, l: 0.55 };
    THEME = { fg: fg, bg: bg, card: card, muted: muted, border: border, primary: primary,
      secondary: secondary, accentHsl: acc, bgHsl: rgbToHsl(bg) };
  }
  function seqColor(t, hueShift) {
    t = Math.max(0, Math.min(1, t));
    var A = THEME.accentHsl;
    var bgL = THEME.bgHsl.l;
    var lT = A.l;
    var l;
    if (t <= 0.7) l = bgL + (lT - bgL) * (t / 0.7);
    else {
      var dir = lT >= bgL ? 1 : -1;
      l = lT + dir * 0.22 * ((t - 0.7) / 0.3);
    }
    l = Math.max(0.05, Math.min(0.96, l));
    var sat = A.s * Math.min(1, 0.12 + t * 2.2);
    return hslToRgb(A.h + (hueShift || 0), sat, l);
  }
  function divColor(v) {
    v = Math.max(-1, Math.min(1, v));
    var a = Math.abs(v);
    if (a < 0.025) return seqColor(0);
    return seqColor(a, v >= 0 ? 0 : 180);
  }

  // ---------------------------------------------------------------- 26x26 周期场运算（与 adtc_core 等价）
  function variance(H) {
    var s = 0, i;
    for (i = 0; i < H.length; i++) s += H[i];
    var m = s / H.length, v = 0;
    for (i = 0; i < H.length; i++) { var d = H[i] - m; v += d * d; }
    return v / H.length;
  }
  function gaussKernel(sigma) {
    var r = Math.max(1, Math.ceil(3 * sigma));
    var k = new Float64Array(2 * r + 1), s = 0, i;
    for (i = -r; i <= r; i++) { var v = Math.exp(-0.5 * (i / sigma) * (i / sigma)); k[i + r] = v; s += v; }
    for (i = 0; i < k.length; i++) k[i] /= s;
    return { k: k, r: r };
  }
  var KERN = gaussKernel(META.sigma);
  function conv1d(a, kern, axis) {
    var k = kern.k, r = kern.r, out = new Float64Array(NPIX);
    for (var y = 0; y < P; y++) {
      for (var x = 0; x < P; x++) {
        var acc = 0;
        for (var i = -r; i <= r; i++) {
          var sx = axis === 1 ? (x + i + P * 2) % P : x;
          var sy = axis === 0 ? (y + i + P * 2) % P : y;
          acc += k[i + r] * a[sy * P + sx];
        }
        out[y * P + x] = acc;
      }
    }
    return out;
  }
  function structureTensor(H) {
    var hx = new Float64Array(NPIX), hy = new Float64Array(NPIX);
    var y, x, i;
    for (y = 0; y < P; y++) {
      var ym = (y - 1 + P) % P, yp = (y + 1) % P;
      for (x = 0; x < P; x++) {
        var xm = (x - 1 + P) % P, xp = (x + 1) % P;
        i = y * P + x;
        hx[i] = 0.5 * (H[y * P + xp] - H[y * P + xm]);
        hy[i] = 0.5 * (H[yp * P + x] - H[ym * P + x]);
      }
    }
    var jxx0 = new Float64Array(NPIX), jxy0 = new Float64Array(NPIX), jyy0 = new Float64Array(NPIX);
    for (i = 0; i < NPIX; i++) {
      jxx0[i] = hx[i] * hx[i];
      jxy0[i] = hx[i] * hy[i];
      jyy0[i] = hy[i] * hy[i];
    }
    var Jxx = conv1d(conv1d(jxx0, KERN, 1), KERN, 0);
    var Jxy = conv1d(conv1d(jxy0, KERN, 1), KERN, 0);
    var Jyy = conv1d(conv1d(jyy0, KERN, 1), KERN, 0);
    var lambda1 = new Float64Array(NPIX), lambda2 = new Float64Array(NPIX);
    var v1x = new Float64Array(NPIX), v1y = new Float64Array(NPIX);
    var FA = new Float64Array(NPIX), K = new Float64Array(NPIX);
    for (i = 0; i < NPIX; i++) {
      var tr = Jxx[i] + Jyy[i], df = Jxx[i] - Jyy[i];
      var disc = Math.sqrt(df * df + 4 * Jxy[i] * Jxy[i]);
      var l1 = 0.5 * (tr + disc), l2 = Math.max(0, 0.5 * (tr - disc));
      if (l1 < l2) l1 = l2;
      var th = 0.5 * Math.atan2(2 * Jxy[i], df);
      lambda1[i] = l1;
      lambda2[i] = l2;
      v1x[i] = Math.cos(th);
      v1y[i] = Math.sin(th);
      FA[i] = (l1 - l2) / (l1 + l2 + 1e-9);
    }
    for (y = 0; y < P; y++) {
      var ym2 = (y - 1 + P) % P, yp2 = (y + 1) % P;
      for (x = 0; x < P; x++) {
        var xm2 = (x - 1 + P) % P, xp2 = (x + 1) % P;
        i = y * P + x;
        var c = H[i];
        var Hxx = H[y * P + xp2] - 2 * c + H[y * P + xm2];
        var Hyy = H[yp2 * P + x] - 2 * c + H[ym2 * P + x];
        var Hxy = (H[yp2 * P + xp2] - H[yp2 * P + xm2] - H[ym2 * P + xp2] + H[ym2 * P + xm2]) * 0.25;
        var detg = 1 + hx[i] * hx[i] + hy[i] * hy[i];
        K[i] = (Hxx * Hyy - Hxy * Hxy) / (detg * detg);
      }
    }
    return { H: H, hx: hx, hy: hy, Jxx: Jxx, Jxy: Jxy, Jyy: Jyy, lambda1: lambda1,
      lambda2: lambda2, v1x: v1x, v1y: v1y, FA: FA, K: K };
  }
  function diffuseStep(H, st, kappa, gamma) {
    var fx = new Float64Array(NPIX), fy = new Float64Array(NPIX), i;
    var alpha = META.alpha;
    for (i = 0; i < NPIX; i++) {
      var l1 = st.lambda1[i], l2 = st.lambda2[i];
      var c1 = alpha + (1 - alpha) / (1 + (l1 / kappa) * (l1 / kappa));
      var d = l1 - l2;
      var c2 = alpha + (1 - alpha) * (1 - Math.exp(-(d * d) / (2 * gamma * gamma)));
      var vx = st.v1x[i], vy = st.v1y[i];
      var Dxx = c1 * vx * vx + c2 * vy * vy;
      var Dxy = c1 * vx * vy - c2 * vy * vx;
      var Dyy = c1 * vy * vy + c2 * vx * vx;
      fx[i] = Dxx * st.hx[i] + Dxy * st.hy[i];
      fy[i] = Dxy * st.hx[i] + Dyy * st.hy[i];
    }
    var out = new Float64Array(NPIX);
    for (var y = 0; y < P; y++) {
      var ym = (y - 1 + P) % P, yp = (y + 1) % P;
      for (var x = 0; x < P; x++) {
        var xm = (x - 1 + P) % P, xp = (x + 1) % P;
        var div = 0.5 * (fx[y * P + xp] - fx[y * P + xm]) + 0.5 * (fy[yp * P + x] - fy[ym * P + x]);
        out[y * P + x] = H[y * P + x] + META.dt * div;
      }
    }
    return out;
  }
  function sl2Spectrum(H) {
    var varH = variance(H) + 1e-12;
    var ratios = [], k, y, x;
    for (k = 0; k < P; k++) {
      var sums = new Float64Array(P), cnt = new Float64Array(P);
      for (y = 0; y < P; y++) for (x = 0; x < P; x++) {
        var b = ((x - k * y) % P + P) % P;
        sums[b] += H[y * P + x];
        cnt[b] += 1;
      }
      var tot = 0, sq = 0;
      for (b = 0; b < P; b++) { var lm = sums[b] / Math.max(cnt[b], 1); tot += lm; sq += lm * lm; }
      var mean = tot / P;
      ratios.push(Math.max(0, sq / P - mean * mean) / varH);
    }
    var rtot = 0, rsq = 0;
    for (y = 0; y < P; y++) {
      var rs = 0;
      for (x = 0; x < P; x++) rs += H[y * P + x];
      var rm = rs / P;
      rtot += rm; rsq += rm * rm;
    }
    var rmean = rtot / P;
    ratios.push(Math.max(0, rsq / P - rmean * rmean) / varH);
    var peakIdx = 0;
    for (k = 1; k < ratios.length; k++) if (ratios[k] > ratios[peakIdx]) peakIdx = k;
    var meanR = ratios.reduce(function (a, b) { return a + b; }, 0) / ratios.length;
    return { ratios: ratios, peak_index: peakIdx, peak_ratio: ratios[peakIdx], mean_ratio: meanR,
      peak_to_mean: meanR > 1e-30 ? ratios[peakIdx] / meanR : 0 };
  }
  function rot90(a) {
    var out = new Float64Array(NPIX);
    for (var y = 0; y < P; y++) for (var x = 0; x < P; x++) out[(P - 1 - x) * P + y] = a[y * P + x];
    return out;
  }
  function fliplr(a) {
    var out = new Float64Array(NPIX);
    for (var y = 0; y < P; y++) for (var x = 0; x < P; x++) out[y * P + (P - 1 - x)] = a[y * P + x];
    return out;
  }
  function symmetryMetrics(H, st) {
    var mean = 0, i;
    for (i = 0; i < NPIX; i++) mean += H[i];
    mean /= NPIX;
    var Hc = new Float64Array(NPIX), energy = 0;
    for (i = 0; i < NPIX; i++) { Hc[i] = H[i] - mean; energy += Hc[i] * Hc[i]; }
    var acc = new Float64Array(NPIX), rk = Hc;
    for (var k = 0; k < 4; k++) {
      var fl = fliplr(rk);
      for (i = 0; i < NPIX; i++) { acc[i] += rk[i] + fl[i]; }
      rk = rot90(rk);
    }
    var res = 0;
    for (i = 0; i < NPIX; i++) { acc[i] /= 8; var d0 = Hc[i] - acc[i]; res += d0 * d0; }
    var B_D4 = energy > 1e-12 ? res / energy : 0;
    var flH = fliplr(Hc), resM = 0;
    for (i = 0; i < NPIX; i++) { var dm = Hc[i] - 0.5 * (Hc[i] + flH[i]); resM += dm * dm; }
    var B_mirror = energy > 1e-12 ? resM / energy : 0;
    var half = Math.floor(P / 2), lsum = 0, rsum = 0, y, x;
    for (y = 0; y < P; y++) {
      for (x = 0; x < half; x++) lsum += st.FA[y * P + x];
      for (x = P - half; x < P; x++) rsum += st.FA[y * P + x];
    }
    var regL = lsum / (P * half), regR = rsum / (P * half);
    var aLR = Math.abs(regL - regR) / (regL + regR + 1e-12);
    return { B_D4: Math.min(1, Math.max(0, B_D4)), B_mirror_x: Math.min(1, Math.max(0, B_mirror)),
      anisotropy_lr: Math.min(1, Math.max(0, aLR)) };
  }
  function percentileLinear(sorted, q) {
    var pos = (sorted.length - 1) * q;
    var lo = Math.floor(pos), hi = Math.ceil(pos);
    if (lo === hi) return sorted[lo];
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  function dirLabel(idx) {
    return idx < P ? ('c ≡ ' + idx + '·r + b (mod ' + P + ')') : ('r ≡ b (mod ' + P + ')（斜率 ∞）');
  }

  // ---------------------------------------------------------------- 帧缓存与扩散求解
  var frameCache = new Map();
  function getFrames(obj) {
    var cached = frameCache.get(obj.key);
    if (cached) return cached;
    var Hs = [];
    var E = new Float64Array(STEPS + 1), MFA = new Float64Array(STEPS + 1), KN = new Float64Array(STEPS + 1);
    var H = Float64Array.from(obj.H0);
    var var0 = variance(H);
    var st = structureTensor(H);
    for (var s = 0; s <= STEPS; s++) {
      Hs.push(H);
      var sumFA = 0, sumAbsK = 0, i;
      for (i = 0; i < NPIX; i++) { sumFA += st.FA[i]; sumAbsK += Math.abs(st.K[i]); }
      var mfa = sumFA / NPIX, mk = sumAbsK / NPIX;
      E[s] = var0 > 1e-12 ? variance(H) / var0 : 1;
      MFA[s] = mfa;
      KN[s] = mk > 0 ? Math.min(1, Math.max(0, mk / (mk + META.k_half))) : 0;
      if (s < STEPS) {
        H = diffuseStep(H, st, obj.kappa, obj.gamma);
        st = structureTensor(H);
      }
    }
    var fr = { Hs: Hs, E: E, MFA: MFA, KN: KN };
    frameCache.set(obj.key, fr);
    return fr;
  }
  function makeRandomObject() {
    var H0 = new Float64Array(NPIX), i;
    for (i = 0; i < NPIX; i++) H0[i] = Math.random() * META.vmax;
    var st0 = structureTensor(H0);
    var sorted = Array.from(st0.lambda1).sort(function (a, b) { return a - b; });
    var kappa = Math.max(1.0, percentileLinear(sorted, 0.75));
    var gamma = Math.max(0.5, 0.5 * kappa);
    var sl2 = sl2Spectrum(H0);
    var sym = symmetryMetrics(H0, st0);
    var sFA = 0, sK = 0, sH = 0;
    for (i = 0; i < NPIX; i++) { sFA += st0.FA[i]; sK += Math.abs(st0.K[i]); sH += H0[i]; }
    var meanFA0 = sFA / NPIX, meanAbsK0 = sK / NPIX;
    var obj = {
      key: 'random_white_noise', label: '随机白噪声', short: '白噪声',
      H0: Array.from(H0), kappa: kappa, gamma: gamma,
      metrics: {
        ADPC: 0, B_D4: sym.B_D4, B_mirror_x: sym.B_mirror_x, anisotropy_lr: sym.anisotropy_lr,
        mean_FA0: meanFA0, final_energy_surv: 0,
        peak_ratio: sl2.peak_ratio, mean_ratio: sl2.mean_ratio, peak_to_mean: sl2.peak_to_mean,
        dominant_index: sl2.peak_index, dominant_direction: dirLabel(sl2.peak_index),
        mean_abs_K0: meanAbsK0, K_norm0: meanAbsK0 / (meanAbsK0 + META.k_half)
      },
      sl2: sl2.ratios,
      traj: []
    };
    frameCache.delete('random_white_noise');
    var fr = getFrames(obj);
    var series = [], area = 0, s2;
    for (s2 = 0; s2 <= STEPS; s2++) {
      series.push(fr.MFA[s2] * fr.E[s2] * fr.KN[s2]);
      obj.traj.push([fr.E[s2], fr.MFA[s2], fr.KN[s2]]);
    }
    for (s2 = 0; s2 < STEPS; s2++) area += 0.5 * (series[s2] + series[s2 + 1]) * META.dt;
    obj.metrics.ADPC = area / (STEPS * META.dt);
    obj.metrics.final_energy_surv = fr.E[STEPS];
    return obj;
  }

  // ---------------------------------------------------------------- 画布与状态
  var state = { objects: DATA.objects, selected: 0, t: 0, layer: 'H', overlay: true, playing: false, timer: null };
  function el(id) { return document.getElementById(id); }
  function setupCanvas(cv) {
    var dpr = window.devicePixelRatio || 1;
    var rect = cv.getBoundingClientRect();
    var w = Math.max(200, Math.round(rect.width)), h = Math.max(140, Math.round(rect.height));
    var pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    var ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = rgbCss(THEME.card);
    ctx.fillRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  var FONT = 'px system-ui, -apple-system, "Segoe UI", sans-serif';
  function setFont(ctx, size, weight) {
    ctx.font = (weight ? weight + ' ' : '') + size + FONT;
  }
  function drawColorbar(ctx, x, y, w, hgt, kind, minLabel, maxLabel) {
    var g = ctx.createLinearGradient(x, 0, x + w, 0);
    for (var i = 0; i <= 24; i++) {
      var t = i / 24;
      g.addColorStop(t, rgbCss(kind === 'div' ? divColor(t * 2 - 1) : seqColor(t)));
    }
    ctx.fillStyle = g;
    ctx.fillRect(x, y, w, hgt);
    ctx.strokeStyle = rgbCss(THEME.border, 0.9);
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, hgt - 1);
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.muted);
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText(minLabel, x, y + hgt + 4);
    ctx.textAlign = 'right';
    ctx.fillText(maxLabel, x + w, y + hgt + 4);
  }

  // ---------------------------------------------------------------- 主热力图
  function drawField() {
    var cvs = setupCanvas(el('cvField')), ctx = cvs.ctx, w = cvs.w, h = cvs.h;
    var obj = state.objects[state.selected];
    var fr = getFrames(obj);
    var H = fr.Hs[state.t];
    var st = structureTensor(H);
    var padT = 34, padB = 52, padX = 10;
    var size = Math.max(80, Math.floor(Math.min(w - 2 * padX, h - padT - padB)));
    var x0 = Math.round((w - size) / 2), y0 = padT;
    var cell = size / P;
    var layerName = state.layer === 'H' ? '高度场 H' : (state.layer === 'K' ? '高斯曲率 K' : '各向异性 FA');
    setFont(ctx, 13, '600');
    ctx.fillStyle = rgbCss(THEME.fg);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(obj.label + ' · t = ' + state.t + ' · ' + layerName, x0, 16);
    ctx.fillStyle = rgbCss(THEME.bg);
    ctx.fillRect(x0, y0, size, size);
    var vmin = Infinity, vmax = -Infinity, amax = 0, i, x, y;
    if (state.layer === 'H') {
      for (i = 0; i < NPIX; i++) { var v = H[i]; if (v < vmin) vmin = v; if (v > vmax) vmax = v; }
    } else if (state.layer === 'K') {
      for (i = 0; i < NPIX; i++) { var ak = Math.abs(st.K[i]); if (ak > amax) amax = ak; }
    }
    var span = vmax - vmin;
    for (y = 0; y < P; y++) {
      for (x = 0; x < P; x++) {
        i = y * P + x;
        var col;
        if (state.layer === 'H') {
          col = seqColor(span > 1e-12 ? (H[i] - vmin) / span : 0.5);
        } else if (state.layer === 'K') {
          var kk = st.K[i];
          var tt = amax > 1e-12 ? Math.sqrt(Math.abs(kk) / amax) : 0;
          col = divColor(kk >= 0 ? tt : -tt);
        } else {
          col = seqColor(clamp(st.FA[i], 0, 1));
        }
        ctx.fillStyle = rgbCss(col);
        ctx.fillRect(x0 + x * cell, y0 + y * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
    if (state.overlay && cell > 3.2) {
      ctx.save();
      ctx.strokeStyle = rgbCss(THEME.fg, 0.62);
      ctx.lineWidth = 1;
      for (y = 0; y < P; y++) {
        for (x = 0; x < P; x++) {
          i = y * P + x;
          var fa = clamp(st.FA[i], 0, 1);
          if (fa < 0.07) continue;
          var a = cell * (0.34 + 0.15 * fa);
          var b = Math.max(0.7, a * (1 - 0.85 * fa));
          var ang = Math.atan2(st.v1y[i], st.v1x[i]);
          ctx.beginPath();
          ctx.ellipse(x0 + (x + 0.5) * cell, y0 + (y + 0.5) * cell, a, b, ang, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();
    }
    ctx.strokeStyle = rgbCss(THEME.border, 0.9);
    ctx.lineWidth = 1;
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, size - 1, size - 1);
    var cbY = y0 + size + 12;
    if (state.layer === 'H') drawColorbar(ctx, x0, cbY, size, 8, 'seq', vmin.toFixed(1), vmax.toFixed(1));
    else if (state.layer === 'K') drawColorbar(ctx, x0, cbY, size, 8, 'div', '-' + amax.toExponential(1), '+' + amax.toExponential(1));
    else drawColorbar(ctx, x0, cbY, size, 8, 'seq', 'FA 0.0', '1.0');
  }

  // ---------------------------------------------------------------- SL(2) 极坐标方向谱
  function drawRadar() {
    var cvs = setupCanvas(el('cvRadar')), ctx = cvs.ctx, w = cvs.w, h = cvs.h;
    var obj = state.objects[state.selected];
    var ratios = obj.sl2, nD = ratios.length;
    setFont(ctx, 13, '600');
    ctx.fillStyle = rgbCss(THEME.fg);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('SL(2, F₂₃) 方向投影方差比 · ' + obj.label, 12, 16);
    var cx = Math.round(w / 2), cy = Math.round(h / 2) + 14;
    var R = Math.max(40, Math.min(w, h) / 2 - 64);
    var parseval = META.parseval_dir;
    var maxRat = Math.max.apply(null, ratios);
    var rmax = Math.max(maxRat * 1.08, parseval * 1.9, 0.04);
    function rOf(v) { return R * Math.sqrt(Math.max(0, v) / rmax); }
    function angOf(k) { return -Math.PI / 2 + (2 * Math.PI * k) / nD; }
    var k, a;
    ctx.strokeStyle = rgbCss(THEME.border, 0.5);
    ctx.lineWidth = 1;
    for (k = 0; k < nD; k++) {
      a = angOf(k);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + R * Math.cos(a), cy + R * Math.sin(a));
      ctx.stroke();
    }
    var rings = [0.25, 0.5, 0.75, 1.0];
    for (k = 0; k < rings.length; k++) {
      ctx.beginPath();
      ctx.arc(cx, cy, R * Math.sqrt(rings[k]), 0, Math.PI * 2);
      ctx.strokeStyle = rgbCss(THEME.border, rings[k] === 1 ? 0.9 : 0.36);
      ctx.stroke();
    }
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.muted);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText((rmax * 1.0).toFixed(3), cx - 6, cy - R + 2);
    ctx.fillText((rmax * 0.5).toFixed(3), cx - 6, cy - R * Math.sqrt(0.5) + 2);
    ctx.fillText((rmax * 0.25).toFixed(3), cx - 6, cy - R * Math.sqrt(0.25) + 2);
    var rp = rOf(parseval);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = rgbCss(THEME.muted, 0.95);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, rp, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    var pa = -Math.PI / 4;
    var plx = clamp(cx + (rp + 8) * Math.cos(pa), 8, w - 96);
    var ply = clamp(cy + (rp + 8) * Math.sin(pa), 34, h - 16);
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.muted);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('1/24 ≈ 0.0417', plx, ply);
    ctx.beginPath();
    for (k = 0; k < nD; k++) {
      a = angOf(k);
      var r = rOf(ratios[k]);
      var px = cx + r * Math.cos(a), py = cy + r * Math.sin(a);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = rgbCss(THEME.primary, 0.16);
    ctx.fill();
    ctx.strokeStyle = rgbCss(THEME.primary, 0.95);
    ctx.lineWidth = 1.8;
    ctx.stroke();
    for (k = 0; k < nD; k++) {
      a = angOf(k);
      var r2 = rOf(ratios[k]);
      ctx.beginPath();
      ctx.arc(cx + r2 * Math.cos(a), cy + r2 * Math.sin(a), 2.4, 0, Math.PI * 2);
      ctx.fillStyle = rgbCss(THEME.primary);
      ctx.fill();
    }
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.muted);
    for (k = 0; k < nD; k++) {
      if (!(k % 4 === 0 || k === nD - 1)) continue;
      a = angOf(k);
      var lx = cx + (R + 16) * Math.cos(a), ly = cy + (R + 16) * Math.sin(a);
      var ca = Math.cos(a);
      ctx.textAlign = Math.abs(ca) < 0.3 ? 'center' : (ca > 0 ? 'left' : 'right');
      ctx.textBaseline = 'middle';
      ctx.fillText(k === nD - 1 ? '∞' : ('k=' + k), lx, ly);
    }
    var di = obj.metrics.dominant_index;
    var aD = angOf(di), rD = rOf(ratios[di]);
    var pxD = cx + rD * Math.cos(aD), pyD = cy + rD * Math.sin(aD);
    ctx.strokeStyle = rgbCss(THEME.fg, 0.9);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(pxD, pyD);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(pxD, pyD, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = rgbCss(THEME.primary);
    ctx.fill();
    ctx.strokeStyle = rgbCss(THEME.fg);
    ctx.lineWidth = 1.2;
    ctx.stroke();
    var txt1 = (di < P ? ('c ≡ ' + di + '·r + b (mod ' + P + ')') : 'r ≡ b（斜率 ∞）') + ' · 峰值 ' + ratios[di].toFixed(4);
    var txt2 = '主方向峰均比 ' + obj.metrics.peak_to_mean.toFixed(2) + ' · 均值 ' + obj.metrics.mean_ratio.toFixed(4);
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.fg);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(txt1, 12, 36);
    ctx.fillStyle = rgbCss(THEME.muted);
    ctx.fillText(txt2, 12, 52);
  }

  // ---------------------------------------------------------------- 扩散演化曲线
  function drawEvo() {
    var cvs = setupCanvas(el('cvEvo')), ctx = cvs.ctx, w = cvs.w, h = cvs.h;
    var obj = state.objects[state.selected];
    var traj = obj.traj;
    var padL = 40, padR = 14, padT = 42, padB = 28;
    var x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
    var T = STEPS;
    function xOf(t) { return x0 + (x1 - x0) * (t / T); }
    function yOf(v) { return y1 - (y1 - y0) * clamp(v, 0, 1); }
    setFont(ctx, 13, '600');
    ctx.fillStyle = rgbCss(THEME.fg);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('扩散演化 · ' + obj.label, 12, 16);
    var colors = [rgbCss(THEME.primary), rgbCss(THEME.fg), rgbCss(THEME.muted)];
    var names = ['E 能量留存', '平均 FA', 'K_norm 曲率'];
    setFont(ctx, 12);
    var lx = 12, k;
    for (k = 0; k < 3; k++) {
      ctx.strokeStyle = colors[k];
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(lx, 33);
      ctx.lineTo(lx + 14, 33);
      ctx.stroke();
      ctx.fillStyle = rgbCss(THEME.muted);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(names[k], lx + 18, 33);
      lx += 18 + ctx.measureText(names[k]).width + 12;
    }
    ctx.strokeStyle = rgbCss(THEME.border, 0.45);
    ctx.lineWidth = 1;
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.muted);
    var yt;
    for (yt = 0; yt <= 4; yt++) {
      var yv = yt / 4, yy = yOf(yv);
      ctx.beginPath();
      ctx.moveTo(x0, yy);
      ctx.lineTo(x1, yy);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(yv.toFixed(2), x0 - 6, yy);
    }
    var t;
    for (t = 0; t <= T; t += 5) {
      var xx = xOf(t);
      ctx.beginPath();
      ctx.moveTo(xx, y0);
      ctx.lineTo(xx, y1);
      ctx.stroke();
      ctx.textAlign = t === 0 ? 'left' : (t >= T - 2 ? 'right' : 'center');
      ctx.textBaseline = 'top';
      ctx.fillText(String(t), xx, y1 + 6);
    }
    ctx.strokeStyle = rgbCss(THEME.border, 0.9);
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
    for (k = 0; k < 3; k++) {
      ctx.strokeStyle = colors[k];
      ctx.lineWidth = k === 0 ? 2.2 : 1.6;
      ctx.beginPath();
      for (t = 0; t <= T; t++) {
        var px = xOf(t), py = yOf(traj[t][k]);
        if (t === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    var cxT = xOf(state.t);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = rgbCss(THEME.fg, 0.55);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cxT, y0);
    ctx.lineTo(cxT, y1);
    ctx.stroke();
    ctx.restore();
    for (k = 0; k < 3; k++) {
      ctx.beginPath();
      ctx.arc(cxT, yOf(traj[state.t][k]), 3.6, 0, Math.PI * 2);
      ctx.fillStyle = colors[k];
      ctx.fill();
    }
  }

  // ---------------------------------------------------------------- 相图
  function phaseLayout(w, h) {
    var padL = 46, padR = 18, padT = 42, padB = 34;
    var x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
    var minB = 1, maxA = 0, i;
    for (i = 0; i < state.objects.length; i++) {
      minB = Math.min(minB, state.objects[i].metrics.B_D4);
      maxA = Math.max(maxA, state.objects[i].metrics.ADPC);
    }
    var xmin = Math.max(0, Math.min(0.35, minB - 0.08)), xmax = 1.0;
    var ymax = Math.max(0.05, maxA * 1.18);
    return {
      x0: x0, x1: x1, y0: y0, y1: y1, xmin: xmin, xmax: xmax, ymax: ymax,
      xOf: function (v) { return x0 + (x1 - x0) * ((v - xmin) / (xmax - xmin)); },
      yOf: function (v) { return y1 - (y1 - y0) * (v / ymax); }
    };
  }
  function drawPhase() {
    var cvs = setupCanvas(el('cvPhase')), ctx = cvs.ctx, w = cvs.w, h = cvs.h;
    var L = phaseLayout(w, h);
    setFont(ctx, 13, '600');
    ctx.fillStyle = rgbCss(THEME.fg);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('D₄ 对称破缺度 × ADPC 相图', 12, 16);
    ctx.strokeStyle = rgbCss(THEME.border, 0.45);
    ctx.lineWidth = 1;
    setFont(ctx, 12);
    ctx.fillStyle = rgbCss(THEME.muted);
    var xstep = (L.xmax - L.xmin) > 0.5 ? 0.2 : 0.1;
    var v;
    for (v = Math.ceil(L.xmin / xstep) * xstep; v <= L.xmax + 1e-9; v += xstep) {
      var xx = L.xOf(v);
      ctx.beginPath();
      ctx.moveTo(xx, L.y0);
      ctx.lineTo(xx, L.y1);
      ctx.stroke();
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(v.toFixed(2), xx, L.y1 + 6);
    }
    var yi;
    for (yi = 0; yi <= 4; yi++) {
      var yv = L.ymax * yi / 4, yy = L.yOf(yv);
      ctx.beginPath();
      ctx.moveTo(L.x0, yy);
      ctx.lineTo(L.x1, yy);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(yv.toFixed(3), L.x0 - 6, yy);
    }
    ctx.strokeStyle = rgbCss(THEME.border, 0.9);
    ctx.strokeRect(L.x0 + 0.5, L.y0 + 0.5, L.x1 - L.x0 - 1, L.y1 - L.y0 - 1);
    var TH = META.theory_bd4;
    if (TH >= L.xmin && TH <= L.xmax) {
      var xt = L.xOf(TH);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = rgbCss(THEME.primary, 0.9);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(xt, L.y0);
      ctx.lineTo(xt, L.y1);
      ctx.stroke();
      ctx.restore();
      setFont(ctx, 12);
      ctx.fillStyle = rgbCss(THEME.primary);
      ctx.textAlign = xt > w * 0.6 ? 'right' : 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(META.theory_bd4_label, xt + (xt > w * 0.6 ? -5 : 5), L.y0 + 5);
    }
    for (var i = 0; i < state.objects.length; i++) {
      var o = state.objects[i];
      var px = L.xOf(o.metrics.B_D4), py = L.yOf(o.metrics.ADPC);
      var sel = i === state.selected;
      ctx.beginPath();
      ctx.arc(px, py, sel ? 6.5 : 5, 0, Math.PI * 2);
      ctx.fillStyle = sel ? rgbCss(THEME.primary) : rgbCss(THEME.card);
      ctx.fill();
      ctx.lineWidth = sel ? 2 : 1.4;
      ctx.strokeStyle = sel ? rgbCss(THEME.primary) : rgbCss(THEME.muted);
      ctx.stroke();
      setFont(ctx, 12, sel ? '600' : '');
      ctx.fillStyle = sel ? rgbCss(THEME.fg) : rgbCss(THEME.muted);
      var rightSide = px < L.x0 + (L.x1 - L.x0) * 0.78;
      ctx.textAlign = rightSide ? 'left' : 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(o.short, px + (rightSide ? 10 : -10), py);
    }
  }

  // ---------------------------------------------------------------- KPI 与表格
  function updateKPIs() {
    var obj = state.objects[state.selected];
    var fr = getFrames(obj);
    var m = obj.metrics;
    el('kpiAdpc').textContent = m.ADPC.toFixed(4);
    el('kpiAdpcSub').textContent = '初始 FA ' + m.mean_FA0.toFixed(3) + ' · 末端能量留存 ' + m.final_energy_surv.toFixed(3);
    el('kpiD4').textContent = m.B_D4.toFixed(4);
    var dev = m.B_D4 - META.theory_bd4;
    el('kpiD4Sub').textContent = '理论 451/528 ≈ 0.8542 · 偏差 ' + (dev >= 0 ? '+' : '') + dev.toFixed(4) + ' · 镜像破缺 ' + m.B_mirror_x.toFixed(3);
    el('kpiSl2').textContent = m.peak_to_mean.toFixed(2);
    el('kpiSl2Sub').textContent = '峰值 ' + m.peak_ratio.toFixed(4) + ' · 均值 ' + m.mean_ratio.toFixed(4) + ' · ' + dirLabel(m.dominant_index);
    el('kpiFrame').textContent = 'E ' + fr.E[state.t].toFixed(3) + ' / FA ' + fr.MFA[state.t].toFixed(3);
    el('kpiFrameSub').textContent = 't = ' + state.t + ' / ' + STEPS + ' · K_norm ' + fr.KN[state.t].toFixed(3);
  }
  function renderTable() {
    var body = el('tblBody');
    body.textContent = '';
    state.objects.forEach(function (o, i) {
      var tr = document.createElement('tr');
      var base = 'border-t border-[var(--border)] cursor-pointer ';
      tr.className = base + (i === state.selected
        ? 'bg-[var(--secondary)] text-[var(--secondary-foreground)]'
        : 'bg-[var(--card)] hover:bg-[var(--secondary)]');
      var cells = [o.label, o.metrics.ADPC.toFixed(4), o.metrics.B_D4.toFixed(4),
        o.metrics.B_mirror_x.toFixed(4), o.metrics.anisotropy_lr.toFixed(4),
        o.metrics.mean_FA0.toFixed(3), o.metrics.final_energy_surv.toFixed(4),
        o.metrics.peak_to_mean.toFixed(2), dirLabel(o.metrics.dominant_index)];
      cells.forEach(function (txt, ci) {
        var td = document.createElement('td');
        td.textContent = txt;
        td.className = 'px-3 py-2 whitespace-nowrap' + (ci === 0 ? ' font-medium' : ' font-mono');
        tr.appendChild(td);
      });
      tr.addEventListener('click', function () { selectObject(i); });
      body.appendChild(tr);
    });
  }
  function renderAll() {
    updateKPIs();
    drawField();
    drawRadar();
    drawEvo();
    drawPhase();
  }
  function setT(t) {
    state.t = clamp(Math.round(t), 0, STEPS);
    el('rngT').value = String(state.t);
    el('lblT').textContent = 't = ' + state.t;
    updateKPIs();
    drawField();
    drawEvo();
  }
  function selectObject(i) {
    state.selected = clamp(i, 0, state.objects.length - 1);
    el('selObj').value = String(state.selected);
    renderTable();
    renderAll();
  }
  function stopPlay() {
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    state.playing = false;
    el('btnPlay').textContent = '▶ 播放扩散流';
  }
  function togglePlay() {
    if (state.playing) { stopPlay(); return; }
    state.playing = true;
    el('btnPlay').textContent = '⏸ 暂停';
    state.timer = setInterval(function () {
      setT((state.t + 1) % (STEPS + 1));
    }, 85);
  }
  function updateLayerButtons() {
    var map = { H: 'btnLyrH', K: 'btnLyrK', FA: 'btnLyrFA' };
    ['H', 'K', 'FA'].forEach(function (key) {
      var b = el(map[key]);
      b.className = (state.layer === key
        ? 'bg-[var(--primary)] text-[var(--primary-foreground)]'
        : 'bg-[var(--secondary)] text-[var(--secondary-foreground)]')
        + ' border border-[var(--border)] rounded-lg px-2.5 py-1.5 text-[13px] cursor-pointer';
    });
  }

  // ---------------------------------------------------------------- 初始化与事件
  function init() {
    refreshTheme();
    var sel = el('selObj');
    sel.textContent = '';
    state.objects.forEach(function (o, i) {
      var op = document.createElement('option');
      op.value = String(i);
      op.textContent = o.label;
      sel.appendChild(op);
    });
    sel.addEventListener('change', function () { stopPlay(); selectObject(Number(sel.value)); });
    el('btnReroll').addEventListener('click', function () {
      stopPlay();
      var obj = makeRandomObject();
      state.objects[0] = obj;
      if (state.selected === 0) { renderTable(); renderAll(); } else { selectObject(0); }
    });
    el('rngT').addEventListener('input', function (e) { stopPlay(); setT(Number(e.target.value)); });
    el('btnPlay').addEventListener('click', togglePlay);
    el('btnLyrH').addEventListener('click', function () { state.layer = 'H'; updateLayerButtons(); drawField(); });
    el('btnLyrK').addEventListener('click', function () { state.layer = 'K'; updateLayerButtons(); drawField(); });
    el('btnLyrFA').addEventListener('click', function () { state.layer = 'FA'; updateLayerButtons(); drawField(); });
    el('chkDti').addEventListener('change', function (e) { state.overlay = e.target.checked; drawField(); });
    el('cvEvo').addEventListener('click', function (ev) {
      var rect = ev.currentTarget.getBoundingClientRect();
      var x0 = 40, x1 = rect.width - 14;
      var fx = (ev.clientX - rect.left - x0) / (x1 - x0);
      stopPlay();
      setT(fx * STEPS);
    });
    el('cvPhase').addEventListener('click', function (ev) {
      var rect = ev.currentTarget.getBoundingClientRect();
      var L = phaseLayout(rect.width, rect.height);
      var mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      var best = -1, bestD = 24;
      for (var i = 0; i < state.objects.length; i++) {
        var o = state.objects[i];
        var dx = L.xOf(o.metrics.B_D4) - mx, dy = L.yOf(o.metrics.ADPC) - my;
        var d = Math.sqrt(dx * dx + dy * dy);
        if (d < bestD) { bestD = d; best = i; }
      }
      if (best >= 0) { stopPlay(); selectObject(best); }
    });
    window.addEventListener('resize', function () { refreshTheme(); renderAll(); });
    document.addEventListener('themechange', function () { refreshTheme(); renderAll(); });
    renderTable();
    selectObject(0);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
</script>
</body>
</html>
"""


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    t0 = time.perf_counter()
    print("=" * 92)
    print("构建 adtc_explorer.html：从 adtc_core / run_benchmarks 提取 9 类 23x23 对象精确数据")
    print("=" * 92)
    payload = build_payload()
    data_json = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__ADTC_DATA__", data_json)
    with open(OUT_HTML, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    size_kb = os.path.getsize(OUT_HTML) / 1024.0
    json_kb = len(data_json.encode("utf-8")) / 1024.0
    print("-" * 92)
    print(f"OK 已写入 {OUT_HTML}")
    print(f"   HTML 总大小 : {size_kb:.1f} KB（内联数据 {json_kb:.1f} KB，模板 {size_kb - json_kb:.1f} KB）")
    print(f"   对象数      : {len(payload['objects'])}，每对象 {P}x{P} 初始场 + 24 方向谱 + 36 点轨迹")
    print(f"   耗时        : {time.perf_counter() - t0:.2f} s")
    if size_kb >= 250.0:
        print(f"   警告：HTML 体积 {size_kb:.1f} KB 超过 250 KB 预算")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
