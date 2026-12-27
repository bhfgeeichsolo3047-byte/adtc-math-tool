# -*- coding: utf-8 -*-
"""ADTC v3.0 全量门控回归脚本（M5 交付件）。

运行方式::

    python run_benchmarks_v3.py

职责（严格只读引用 M1–M4 产物，绝不修改任何既有文件）：

1. **独立复核 M1–M4 的 19 项验收断言**（``D1..D5`` / ``E1..E5`` / ``F1..F4`` /
   ``G1..G5``）：不直接信任 JSON 里的 ``passed`` 布尔值，而是从 ``metrics``
   原始实测数字出发、逐条按 SPEC_V3.md 的定量判据重新求值，并把每一个判据的
   实测值 / 阈值 / 结论写入 ``benchmark_v3_summary.json`` 供审计。
2. **v1.0 / v2.0 零回归**：把 ``adtc_core.py``、``run_benchmarks.py``、
   ``adtc_v2_complexity.py``、``adtc_v2_inverse_pde.py`` 复制到
   ``tempfile.TemporaryDirectory()`` 隔离目录中执行（``cwd`` 指向隔离目录），
   因此三个脚本原地覆写 ``benchmark_results.json`` /
   ``prime_tower_results.json`` / ``inverse_pde_results.json`` 的行为**只会发生在
   临时目录内**，主工作区的 13 个受保护文件字节级零改动。
   期望结果：v1.0 ``6/6``、v2.0 复杂度 ``7/7``、v2.0 逆问题+PDE ``5/5``，合计
   ``18/18``；并额外交叉校验隔离副本产出的断言集合与工作区基线 JSON 完全一致。
3. **13 个受保护文件 SHA-256 门控**：回归执行前后各计算一次摘要，并与内嵌基线
   （以及外部 ``protected_hashes.json`` 参考文件，若存在）逐项比对，断言
   ``13/13`` 零改动；同时断言工作区顶层文件名集合在整轮执行前后完全不变。

输出：``benchmark_v3_summary.json``（``allow_nan=False``，零 ``NaN``/``Inf``）。
退出码：全部门控通过为 ``0``，否则为 ``1``。

本脚本只依赖 Python 3.11 标准库与 NumPy（仅用于记录版本号），不 import 任何
工作区模块，因此不会在工作区产生 ``__pycache__`` 副作用。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "benchmark_v3_summary.json")

# M1–M4 实测产物（只读）
V3_SOURCES: List[Dict[str, str]] = [
    {"milestone": "M1", "module": "adtc_v3_number_theory", "script": "adtc_v3_number_theory.py",
     "json": "number_theory_v3_results.json", "prefix": "D"},
    {"milestone": "M2", "module": "adtc_v3_complexity", "script": "adtc_v3_complexity.py",
     "json": "complexity_v3_results.json", "prefix": "E"},
    {"milestone": "M3", "module": "adtc_v3_inverse", "script": "adtc_v3_inverse.py",
     "json": "inverse_v3_results.json", "prefix": "F"},
    {"milestone": "M4", "module": "adtc_v3_pde_ews", "script": "adtc_v3_pde_ews.py",
     "json": "pde_ews_v3_results.json", "prefix": "G"},
]

# 19 项断言的期望 ID 全集（顺序即报告顺序）
EXPECTED_ASSERTION_IDS: List[str] = [
    "D1_parabolic_fft_equivalence",
    "D2_gumbel_calibration_accuracy",
    "D3_ulam_gumbel_significance",
    "D4_weil_parabola_stealth_breakthrough",
    "D5_pseudorandom_null_band",
    "E1_surrogate_spectrum_invariance",
    "E2_trivial_and_sine_eliminated",
    "E3_noise_and_prng_suppressed",
    "E4_surrogate_adversarial_separation",
    "E5_complexity_ordering_preserved",
    "F1_radon_gram_fft_identity",
    "F2_noisy_tomography_phase_gain",
    "F3_multi_view_robust_triangulation",
    "F4_noisy_extrinsic_self_calibration",
    "G1_sh_critical_slowing_down",
    "G2_sh_ews_detection",
    "G3_gray_scott_phase_classification",
    "G4_ns2d_cascade_and_conservation",
    "G5_ns2d_intermittency_curvature",
]

# 13 个受保护文件的基线 SHA-256（取自 SPEC_V3 配套 protected_hashes.json）
PROTECTED_BASELINE: Dict[str, str] = {
    "THEORY.md": "4ac2a2b68675a1a1ba3334c378b88552f1de2e0a6a47d8a5c591bca5a0a5d595",
    "adtc_core.py": "8aedf612b6a2e7a5506016916755a53f8a89fd0c9a3d671b2b612a726408f6d9",
    "run_benchmarks.py": "c0c51d134be5e1d03dfc1c3dafde97735e93d3ea02d57424167dd54c58ba455c",
    "benchmark_results.json": "f56d9b964e072792e9744a831d9939734b3c32ab9737ec847ecbbf0717a003d9",
    "build_explorer.py": "accf77af6e2b729844f8fe4e8f2a31dc68b58469ffb911ff7f6a5dbc623d0919",
    "adtc_explorer.html": "3968ffc573ca04c5f84b55c4906d00e024fefe0ad9484553c45bc9e163b9a2c7",
    "THEORY_V2.md": "1a4c34bac66f8402197d257e80b8bb07e8172222ee1042a70ecc3e24885763cd",
    "adtc_v2_complexity.py": "60edd5a9bc7d688bf56564b1a1c05bf07d88242665fe2c4d632204aef1c866a6",
    "prime_tower_results.json": "72232fd60beedd334873e7c6e3429f7ddc933488c05d0f0e26d4512a7b2ca5c7",
    "adtc_v2_inverse_pde.py": "aa55efada4f99a2323fcf19cda30b9a5a6fed7c42238287a4d2c7c64ee683410",
    "inverse_pde_results.json": "132beb30ffcee19a4fbbbd8dec60bbac44d132b79588ee42c9a8eaa1320d3e37",
    "build_explorer_v2.py": "96f0257a265d24dbea1a6840bc29eb4754177425db37d8588320a36cf5e516a6",
    "adtc_v2_lab.html": "5b53b5eef86e849d72fe0bc577ffe735a08fa3b32681641f2a4f4695a7dade2e",
}

# 外部基线参考（可选，通过环境变量 ADTC_PROTECTED_HASHES_REF 指定；未指定时使用内嵌基线）
BASELINE_REF = os.environ.get("ADTC_PROTECTED_HASHES_REF", "")

# 隔离回归：需要复制到临时目录的 .py 依赖
REGRESSION_DEPS: List[str] = [
    "adtc_core.py",
    "run_benchmarks.py",
    "adtc_v2_complexity.py",
    "adtc_v2_inverse_pde.py",
]

# 隔离回归：三个基准脚本及其产物、期望断言数与工作区基线 JSON
REGRESSION_SPECS: List[Dict[str, Any]] = [
    {"key": "v1_run_benchmarks", "label": "v1.0 run_benchmarks.py",
     "script": "run_benchmarks.py", "output": "benchmark_results.json",
     "baseline_json": "benchmark_results.json", "expected_total": 6,
     "expected_prefix": "A"},
    {"key": "v2_complexity", "label": "v2.0 adtc_v2_complexity.py",
     "script": "adtc_v2_complexity.py", "output": "prime_tower_results.json",
     "baseline_json": "prime_tower_results.json", "expected_total": 7,
     "expected_prefix": "B"},
    {"key": "v2_inverse_pde", "label": "v2.0 adtc_v2_inverse_pde.py",
     "script": "adtc_v2_inverse_pde.py", "output": "inverse_pde_results.json",
     "baseline_json": "inverse_pde_results.json", "expected_total": 5,
     "expected_prefix": "C"},
]

REGRESSION_TIMEOUT_SEC = 1800


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    """计算文件 SHA-256 十六进制摘要（分块读取）。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str) -> Any:
    """以 UTF-8 读取 JSON。"""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def assert_finite(obj: Any, path: str = "$") -> None:
    """递归断言对象中不存在 NaN / Inf；发现即抛错。"""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("非有限浮点数出现在 %s: %r" % (path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, "%s.%s" % (path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite(v, "%s[%d]" % (path, i))


def num(v: Any) -> float:
    """转成 float 并断言有限。"""
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("非有限数值: %r" % (v,))
    return f


class Checker:
    """单个断言的独立复核器：逐条记录判据名称、实测值、阈值与结论。"""

    def __init__(self, aid: str, criteria: str) -> None:
        self.aid = aid
        self.criteria = criteria
        self.checks: List[Dict[str, Any]] = []

    def add(self, name: str, value: Any, ok: bool, bound: str) -> None:
        if isinstance(value, float):
            value = num(value)
        self.checks.append({"name": name, "value": value, "bound": bound, "ok": bool(ok)})

    def done(self) -> Dict[str, Any]:
        return {
            "id": self.aid,
            "criteria": self.criteria,
            "checks": self.checks,
            "recheck_passed": all(c["ok"] for c in self.checks),
        }


def _tower(m1: Dict[str, Any]) -> Dict[str, Any]:
    return m1["metrics"]["prime_tower"]


def _primes(m1: Dict[str, Any]) -> List[int]:
    return [int(p) for p in m1["parameters"]["primes"]]


# ---------------------------------------------------------------------------
# M1：问题 1 —— 抛物线 Radon / Gumbel 校准（D1..D5）
# ---------------------------------------------------------------------------

def recheck_m1(m1: Dict[str, Any]) -> List[Dict[str, Any]]:
    m = m1["metrics"]
    primes = _primes(m1)
    tower = _tower(m1)
    out: List[Dict[str, Any]] = []

    # ---- D1：FFT 抛物线谱 vs 直接采样 + 全切片 Parseval 残差
    c = Checker("D1_parabolic_fft_equivalence",
                "p∈{11,23}：FFT 抛物线谱与直接像素采样最大绝对偏差 < 1e-12，"
                "且全切片 Parseval 残差 < 1e-12")
    fe = m["fft_equivalence"]
    c.add("direct_check_primes", fe["primes"], list(fe["primes"]) == [11, 23], "== [11, 23]")
    c.add("max_abs_dev_fft_vs_direct", num(fe["max_abs_dev_fft_vs_direct"]),
          num(fe["max_abs_dev_fft_vs_direct"]) < 1e-12, "< 1e-12")
    c.add("max_parseval_residual", num(fe["max_parseval_residual"]),
          num(fe["max_parseval_residual"]) < 1e-12, "< 1e-12")
    for p, row in sorted(fe["per_scale"].items(), key=lambda kv: int(kv[0])):
        c.add("parseval_residual_max@p=%s" % p, num(row["parseval_residual_max"]),
              num(row["parseval_residual_max"]) < 1e-12, "< 1e-12")
    out.append(c.done())

    # ---- D2：白噪声系综 W_max 的 Gumbel 校准精度（p >= 23）
    c = Checker("D2_gumbel_calibration_accuracy",
                "p>=23：白噪声系综经验 W_max 均值与理论 mu_M+gamma_EM*beta_M 绝对差 < 0.35，"
                "标准差绝对差 < 0.15")
    for p in primes:
        if p < 23:
            continue
        e = m["gumbel_calibration"][str(p)]["empirical"]
        c.add("|Δ均值|@p=%d" % p, num(e["abs_diff_mean"]), num(e["abs_diff_mean"]) < 0.35, "< 0.35")
        c.add("|Δ标准差|@p=%d" % p, num(e["abs_diff_std"]), num(e["abs_diff_std"]) < 0.15, "< 0.15")
    out.append(c.done())

    # ---- D3：Ulam 螺旋的 Gumbel 显著性与跨尺度严格递增
    c = Checker("D3_ulam_gumbel_significance",
                "ulam_prime_spiral 在 p=131 处 W_max > 15.0 且 -log10 p_Gumbel > 10；"
                "最大线谱峰均比自 p=11 至 p=131 严格递增")
    u131 = tower[str(primes[-1])]["objects"]["ulam_prime_spiral"]
    c.add("W_max@p=%d" % primes[-1], num(u131["W_max"]), num(u131["W_max"]) > 15.0, "> 15.0")
    c.add("-log10 p_Gumbel@p=%d" % primes[-1], num(u131["neg_log10_p_gumbel"]),
          num(u131["neg_log10_p_gumbel"]) > 10.0, "> 10.0")
    seq = [num(tower[str(p)]["objects"]["ulam_prime_spiral"]["linear_peak_to_mean"]) for p in primes]
    c.add("linear_peak_to_mean 序列", seq,
          all(b > a for a, b in zip(seq, seq[1:])), "严格递增（p=11→131）")
    out.append(c.done())

    # ---- D4：Weil/Jacobsthal 抛物线反例：线性盲区 + 抛物线聚能
    c = Checker("D4_weil_parabola_stealth_breakthrough",
                "p>=23：legendre_parabola_field 全部线性方向最大峰均比精确等于 (p+1)/p < 1.5"
                "（误差 < 1e-12），但抛物线谱 (p+1)*rho_max > 0.5p 且 W_max > 15.0、"
                "-log10 p_Gumbel > 10")
    for p in primes:
        if p < 23:
            continue
        o = tower[str(p)]["objects"]["legendre_parabola_field"]
        lin = num(o["linear_peak_to_mean"])
        c.add("线性峰均比@p=%d" % p, lin, abs(lin - (p + 1.0) / p) < 1e-12, "== (p+1)/p，误差 < 1e-12")
        c.add("线性峰均比 < 1.5@p=%d" % p, lin, lin < 1.5, "< 1.5")
        c.add("抛物线 (p+1)rho_max@p=%d" % p, num(o["parabolic_max_r"]),
              num(o["parabolic_max_r"]) > 0.5 * p, "> 0.5p = %.1f" % (0.5 * p))
        c.add("W_max@p=%d" % p, num(o["W_max"]), num(o["W_max"]) > 15.0, "> 15.0")
        c.add("-log10 p_Gumbel@p=%d" % p, num(o["neg_log10_p_gumbel"]),
              num(o["neg_log10_p_gumbel"]) > 10.0, "> 10.0")
    out.append(c.done())

    # ---- D5：伪随机对象零假设带 + p=131 分离度
    c = Checker("D5_pseudorandom_null_band",
                "全 7 尺度上 pi_digits / sha256_prng / mobius_mu 的 p_Gumbel > 0.01；"
                "p=131 处 ΔW_max = W_max(Ulam) - max{W_max(π), W_max(SHA256)} > 10.0")
    pseudo = ["pi_digits", "sha256_prng", "mobius_mu"]
    min_p = None
    for p in primes:
        for n in pseudo:
            v = num(tower[str(p)]["objects"][n]["p_gumbel"])
            if min_p is None or v < min_p[0]:
                min_p = (v, n, p)
    c.add("min p_Gumbel（7 尺度 × 3 对象）", min_p[0], min_p[0] > 0.01, "> 0.01")
    c.add("min p_Gumbel 出现位置", "%s@p=%d" % (min_p[1], min_p[2]), True, "记录项")
    ptop = primes[-1]
    w_ulam = num(tower[str(ptop)]["objects"]["ulam_prime_spiral"]["W_max"])
    w_pi = num(tower[str(ptop)]["objects"]["pi_digits"]["W_max"])
    w_sha = num(tower[str(ptop)]["objects"]["sha256_prng"]["W_max"])
    delta = w_ulam - max(w_pi, w_sha)
    c.add("ΔW_max@p=%d" % ptop, delta, delta > 10.0, "> 10.0")
    out.append(c.done())

    return out


# ---------------------------------------------------------------------------
# M2：问题 2 —— 相位随机化代理对抗 / ADPC-v3（E1..E5）
# ---------------------------------------------------------------------------

def recheck_m2(m2: Dict[str, Any]) -> List[Dict[str, Any]]:
    m = m2["metrics"]
    c3 = m["C_AD_3"]
    sep = m["separation"]
    inv = m["surrogate_spectrum_invariance"]
    out: List[Dict[str, Any]] = []

    # ---- E1：代理场 2D 功率谱与 H_2D 严格不变
    c = Checker("E1_surrogate_spectrum_invariance",
                "全部非零方差代理场（显式排除零方差 constant_field）的 2D 功率谱相对 L2 误差 < 1e-12，"
                "且 |H_2D(H) - H_2D(H_surr)| < 1e-12")
    c.add("参与对象数（已排除 constant_field）", len(inv), len(inv) == 11, "== 11")
    max_ps = max(num(v["max_power_spectrum_rel_l2"]) for v in inv.values())
    max_h = max(num(v["max_H_2D_abs_diff"]) for v in inv.values())
    c.add("max 功率谱相对 L2 误差", max_ps, max_ps < 1e-12, "< 1e-12")
    c.add("max |ΔH_2D|", max_h, max_h < 1e-12, "< 1e-12")
    out.append(c.done())

    # ---- E2：平凡场与正弦波被彻底消除
    c = Checker("E2_trivial_and_sine_eliminated",
                "constant_field / single_sine_wave / dual_sine_grid 的 C_AD^(3) < 1e-5")
    for n in ["constant_field", "single_sine_wave", "dual_sine_grid"]:
        v = num(c3[n])
        c.add("C_AD^(3)[%s]" % n, v, v < 1e-5, "< 1e-5")
    out.append(c.done())

    # ---- E3：白噪声与 SHA-256 PRNG 被三重压制
    c = Checker("E3_noise_and_prng_suppressed",
                "random_white_noise 与 sha256_prng 的 C_AD^(3) 均 < "
                "0.25*min{C_AD^(3)(structured_scene), C_AD^(3)(rule110_ca)}")
    ref = min(num(c3["structured_scene"]), num(c3["rule110_ca"]))
    thr = 0.25 * ref
    c.add("min{structured_scene, rule110_ca}", ref, True, "记录项")
    c.add("压制阈值 0.25*min", thr, True, "记录项")
    for n in ["random_white_noise", "sha256_prng"]:
        v = num(c3[n])
        c.add("C_AD^(3)[%s]" % n, v, v < thr, "< %.6f" % thr)
    out.append(c.done())

    # ---- E4：代理对抗分离
    c = Checker("E4_surrogate_adversarial_separation",
                "structured_scene / shock_vortex_field / rule110_ca / ulam_prime_spiral 均满足 "
                "R_surr >= 2.0 且 Z_surr > 3.0；random_white_noise 与其代理场同量级"
                "（|Z_surr| < 3.0 或绝对差 < 1e-3）")
    for n in ["structured_scene", "shock_vortex_field", "rule110_ca", "ulam_prime_spiral"]:
        s = sep[n]
        r = num(s["R_surr"])
        z = num(s["Z_surr"])
        c.add("R_surr[%s]" % n, r, r >= 2.0, ">= 2.0")
        c.add("Z_surr[%s]" % n, z, z > 3.0, "> 3.0")
    s = sep["random_white_noise"]
    z = num(s["Z_surr"])
    ad = num(s["abs_diff"])
    c.add("random_white_noise |Z_surr| 或绝对差", {"Z_surr": z, "abs_diff": ad},
          (abs(z) < 3.0) or (ad < 1e-3), "|Z| < 3.0 或 abs_diff < 1e-3")
    out.append(c.done())

    # ---- E5：复杂度黄金序保持
    c = Checker("E5_complexity_ordering_preserved",
                "C_AD^(3)(rule110_ca) > C_AD^(3)(rule30_ca) > C_AD^(3)(random_white_noise) "
                "> C_AD^(3)(single_sine_wave)")
    a = num(c3["rule110_ca"])
    b = num(c3["rule30_ca"])
    d = num(c3["random_white_noise"])
    e = num(c3["single_sine_wave"])
    c.add("rule110_ca", a, a > b, "> rule30_ca")
    c.add("rule30_ca", b, b > d, "> random_white_noise")
    c.add("random_white_noise", d, d > e, "> single_sine_wave")
    c.add("single_sine_wave", e, True, "记录项")
    out.append(c.done())

    return out


# ---------------------------------------------------------------------------
# M3：问题 3 —— ADMM TV+ADTC / 鲁棒标定（F1..F4）
# ---------------------------------------------------------------------------

def recheck_m3(m3: Dict[str, Any]) -> List[Dict[str, Any]]:
    m = m3["metrics"]
    out: List[Dict[str, Any]] = []

    # ---- F1：Radon Gram 算子 2D DFT 对角化恒等式
    c = Checker("F1_radon_gram_fft_identity",
                "R_K^T R_K H 与 F^-1(M_K F(H)) 最大绝对误差 < 1e-12，且 M_K(0,0)=k/p 全部成立")
    g = m["radon_gram_identity"]
    c.add("max_abs_error", num(g["max_abs_error"]), num(g["max_abs_error"]) < 1e-12, "< 1e-12")
    c.add("dc_multiplier_ok", bool(g["dc_multiplier_ok"]), bool(g["dc_multiplier_ok"]), "== True")
    c.add("n_checks", int(g["n_checks"]), int(g["n_checks"]) >= 1, ">= 1")
    out.append(c.done())

    # ---- F2：含噪断层相变增益
    c = Checker("F2_noisy_tomography_phase_gain",
                "shock_vortex_field 与 structured_scene 上 sigma∈{2,5,10}、K∈{8,12,24} 共 18 工况："
                "admm_tv_adtc 的 PSNR 严格高于 pocs_adtc 与 min_norm；sigma>=5 时 PSNR 增益 >= 3.0 dB、"
                "SSIM 增益 >= 0.08")
    rows = m["f2_gain_table"]
    c.add("工况数", len(rows), len(rows) == 18, "== 18")
    want = {(f, k, s) for f in ("shock_vortex_field", "structured_scene")
            for k in (8, 12, 24) for s in (2.0, 5.0, 10.0)}
    got = {(r["field"], int(r["k"]), float(r["sigma"])) for r in rows}
    c.add("工况集合覆盖", sorted(got), got == want, "== 2 场 × 3 K × 3 sigma")
    min_psnr_all = min(min(num(r["psnr_gain_vs_pocs"]), num(r["psnr_gain_vs_min_norm"])) for r in rows)
    c.add("全 18 工况最小 PSNR 增益（dB）", min_psnr_all, min_psnr_all > 0.0, "> 0（严格高于）")
    hi = [r for r in rows if float(r["sigma"]) >= 5.0]
    min_psnr_hi = min(min(num(r["psnr_gain_vs_pocs"]), num(r["psnr_gain_vs_min_norm"])) for r in hi)
    min_ssim_hi = min(min(num(r["ssim_gain_vs_pocs"]), num(r["ssim_gain_vs_min_norm"])) for r in hi)
    c.add("sigma>=5 工况数", len(hi), len(hi) == 12, "== 12")
    c.add("sigma>=5 最小 PSNR 增益（dB）", min_psnr_hi, min_psnr_hi >= 3.0, ">= 3.0")
    c.add("sigma>=5 最小 SSIM 增益", min_ssim_hi, min_ssim_hi >= 0.08, ">= 0.08")
    c.add("全部工况 passed 标记", all(bool(r["passed"]) for r in rows),
          all(bool(r["passed"]) for r in rows), "== True")
    out.append(c.done())

    # ---- F3：多视角 Huber-IRLS 鲁棒三角测量
    c = Checker("F3_multi_view_robust_triangulation",
                "N_cam=6、sigma_pix=0.3 且每点 1 个外点视角下，Huber-IRLS 三角重建平均欧氏误差"
                "较普通 L2 降低 >= 70%")
    target = None
    for cfg in m["multiview_triangulation"]["configs"]:
        if (int(cfg["n_cam"]) == 6 and abs(float(cfg["sigma_pix"]) - 0.3) < 1e-12
                and int(cfg["n_outlier_views_per_point"]) == 1):
            target = cfg
            break
    c.add("目标工况存在", target is not None, target is not None, "== True")
    if target is not None:
        c.add("mean_err_l2", num(target["mean_err_l2"]), True, "记录项")
        c.add("mean_err_huber", num(target["mean_err_huber"]), True, "记录项")
        c.add("reduction_pct", num(target["reduction_pct"]), num(target["reduction_pct"]) >= 70.0, ">= 70.0")
    out.append(c.done())

    # ---- F4：含噪 5-DoF 外参自校准
    c = Checker("F4_noisy_extrinsic_self_calibration",
                "保持基线长度 B0=23.0 的 5-DoF 外参扰动 + sigma_pix=0.15 + 10% 外点下，"
                "Huber-IRLS 5-DoF 自校准使内点 3D 重建 RMSE 与全点中位对极残差均降低 >= 60%")
    e = m["extrinsic_self_calibration"]
    b0 = num(e["B0"])
    c.add("B0", b0, abs(b0 - 23.0) < 1e-12, "== 23.0")
    c.add("校准后基线长度", num(e["baseline_length_calibrated"]),
          abs(num(e["baseline_length_calibrated"]) - b0) < 1e-9, "|Δ| < 1e-9（无塌缩）")
    c.add("after.baseline_length", num(e["after"]["baseline_length"]),
          abs(num(e["after"]["baseline_length"]) - b0) < 1e-9, "|Δ| < 1e-9")
    c.add("内点 3D 重建 RMSE 降幅（%）", num(e["rmse_reduction_pct"]),
          num(e["rmse_reduction_pct"]) >= 60.0, ">= 60.0")
    c.add("全点中位对极残差降幅（%）", num(e["median_epipolar_reduction_pct"]),
          num(e["median_epipolar_reduction_pct"]) >= 60.0, ">= 60.0")
    out.append(c.done())

    return out


# ---------------------------------------------------------------------------
# M4：问题 4 —— SH / Gray–Scott / 2D NS（G1..G5）
# ---------------------------------------------------------------------------

def recheck_m4(m4: Dict[str, Any]) -> List[Dict[str, Any]]:
    m = m4["metrics"]
    out: List[Dict[str, Any]] = []

    # ---- G1：SH 临界慢化与超临界振幅标度
    c = Checker("G1_sh_critical_slowing_down",
                "亚临界弛豫标度指数 gamma_SH ∈ [0.90, 1.10]（R^2 > 0.98）；"
                "超临界振幅标度指数 beta ∈ [0.42, 0.58]（R^2 > 0.96）")
    s = m["sh_static_scan"]
    g = num(s["gamma_SH"])
    gr2 = num(s["gamma_SH_R2"])
    b = num(s["beta"])
    br2 = num(s["beta_R2"])
    c.add("gamma_SH", g, 0.90 <= g <= 1.10, "∈ [0.90, 1.10]")
    c.add("gamma_SH R^2", gr2, gr2 > 0.98, "> 0.98")
    c.add("beta", b, 0.42 <= b <= 0.58, "∈ [0.42, 0.58]")
    c.add("beta R^2", br2, br2 > 0.96, "> 0.96")
    out.append(c.done())

    # ---- G2：慢坡 EWS 探测
    c = Checker("G2_sh_ews_detection",
                "慢坡穿越 r_c=0 前的预警窗内 Kendall tau(Var) > 0.65 且 tau(AC1) > 0.65（双侧 p < 1e-3）")
    r = m["sh_slow_ramp"]
    for key, label in (("kendall_var", "Var"), ("kendall_ac1", "AC(1)")):
        k = r[key]
        tau = num(k["tau"])
        pv = num(k["p_value"])
        c.add("tau(%s)" % label, tau, tau > 0.65, "> 0.65")
        c.add("p_value(%s)" % label, pv, pv < 1e-3, "< 1e-3")
    out.append(c.done())

    # ---- G3：Gray–Scott 12 点相图自动分类
    c = Checker("G3_gray_scott_phase_classification",
                "12 组 Gray–Scott 参数全部数值有限（无 NaN/Inf），自动分类器识别 4 类相态"
                "且分类一致率 >= 10/12（>= 83.3%）")
    gs = m["gray_scott"]
    c.add("all_finite", bool(gs["all_finite"]), bool(gs["all_finite"]), "== True")
    c.add("n_total", int(gs["n_total"]), int(gs["n_total"]) == 12, "== 12")
    c.add("n_correct", int(gs["n_correct"]), int(gs["n_correct"]) >= 10, ">= 10")
    c.add("accuracy", num(gs["accuracy"]), num(gs["accuracy"]) >= 10.0 / 12.0 - 1e-12, ">= 10/12")
    phases = ["extinction", "spots", "stripes", "labyrinth"]
    covered = all(int(gs["confusion"][ph][ph]) >= 1 for ph in phases)
    c.add("4 类相态均被正确识别", covered, covered, "== True")
    out.append(c.done())

    # ---- G4：2D NS 耗散守恒与能谱斜率
    c = Checker("G4_ns2d_cascade_and_conservation",
                "2D NS 能量耗散平衡平均相对残差 < 0.03；末段惯性区能谱斜率 alpha_NS ∈ [-3.9, -2.3]")
    n = m["ns2d"]
    res = num(n["mean_rel_residual"])
    al = num(n["alpha_NS"])
    c.add("mean_rel_residual", res, res < 0.03, "< 0.03")
    c.add("alpha_NS", al, -3.9 <= al <= -2.3, "∈ [-3.9, -2.3]")
    out.append(c.done())

    # ---- G5：涡丝拉伸与曲率间歇性
    c = Checker("G5_ns2d_intermittency_curvature",
                "max_t Kurt(|grad omega|) > 5.0 且相对初态提升 >= 1.8x")
    km = num(n["kurt_max"])
    kr = num(n["kurt_ratio"])
    c.add("max_t Kurt(|grad omega|)", km, km > 5.0, "> 5.0")
    c.add("相对初态提升倍数", kr, kr >= 1.8, ">= 1.8")
    out.append(c.done())

    return out


RECHECK_BY_MILESTONE = {
    "M1": recheck_m1,
    "M2": recheck_m2,
    "M3": recheck_m3,
    "M4": recheck_m4,
}


# ---------------------------------------------------------------------------
# 步骤 1：独立复核 19 项 v3.0 断言
# ---------------------------------------------------------------------------

def verify_v3_assertions() -> Dict[str, Any]:
    """读取 4 份实测 JSON，逐条独立复核 19 项断言。"""
    modules: List[Dict[str, Any]] = []
    flat: List[Dict[str, Any]] = []
    for src in V3_SOURCES:
        path = os.path.join(HERE, src["json"])
        data = load_json(path)
        assert_finite(data, src["json"])
        declared = {a["id"]: a for a in data["assertions"]}
        rechecked = RECHECK_BY_MILESTONE[src["milestone"]](data)
        items: List[Dict[str, Any]] = []
        for rc in rechecked:
            aid = rc["id"]
            if aid not in declared:
                raise AssertionError("模块 %s 缺少断言 %s" % (src["module"], aid))
            d = declared[aid]
            passed = bool(d["passed"]) and bool(rc["recheck_passed"])
            item = {
                "id": aid,
                "module": src["module"],
                "milestone": src["milestone"],
                "declared_passed": bool(d["passed"]),
                "recheck_passed": bool(rc["recheck_passed"]),
                "passed": passed,
                "criteria": rc["criteria"],
                "detail": d.get("detail", ""),
                "checks": rc["checks"],
            }
            items.append(item)
            flat.append(item)
        modules.append({
            "milestone": src["milestone"],
            "module": data.get("module", src["module"]),
            "script": src["script"],
            "json": src["json"],
            "json_bytes": os.path.getsize(path),
            "json_sha256": sha256_file(path),
            "schema_version": data.get("schema_version"),
            "meta": data.get("meta", {}),
            "all_passed_declared": bool(data.get("all_passed")),
            "runtime_sec": num(data.get("runtime_sec", 0.0)),
            "assertions_total": len(items),
            "assertions_passed": sum(1 for i in items if i["passed"]),
            "assertions": items,
        })
    ids = [i["id"] for i in flat]
    if ids != EXPECTED_ASSERTION_IDS:
        raise AssertionError("断言 ID 集合与 SPEC_V3 契约不一致：%r" % (ids,))
    return {
        "modules": modules,
        "assertions": flat,
        "total": len(flat),
        "passed": sum(1 for i in flat if i["passed"]),
    }


# ---------------------------------------------------------------------------
# 步骤 2：隔离临时目录中的 v1.0 / v2.0 零回归
# ---------------------------------------------------------------------------

def run_isolated_regression() -> Dict[str, Any]:
    """在 ``tempfile.TemporaryDirectory()`` 隔离副本中回归执行 v1.0 与 v2.0 基准脚本。"""
    runs: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="adtc_v3_regression_") as td:
        copied: List[str] = []
        for name in REGRESSION_DEPS:
            shutil.copy2(os.path.join(HERE, name), os.path.join(td, name))
            copied.append(name)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = td
        for spec in REGRESSION_SPECS:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, spec["script"]],
                cwd=td, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=REGRESSION_TIMEOUT_SEC,
            )
            elapsed = time.perf_counter() - t0
            out_path = os.path.join(td, spec["output"])
            assertions: List[Dict[str, Any]] = []
            finite_ok = False
            out_bytes = 0
            summary_declared: Dict[str, Any] = {}
            if os.path.isfile(out_path):
                out_bytes = os.path.getsize(out_path)
                produced = load_json(out_path)
                assert_finite(produced, spec["output"])
                finite_ok = True
                assertions = [
                    {"name": a["name"], "passed": bool(a["passed"]), "detail": a.get("detail", "")}
                    for a in produced.get("assertions", [])
                ]
                summary_declared = produced.get("assertions_summary", {})
            n_pass = sum(1 for a in assertions if a["passed"])
            # 与工作区受保护基线 JSON 交叉校验（断言名 + 通过标记必须完全一致）
            base = load_json(os.path.join(HERE, spec["baseline_json"]))
            base_pairs = [(a["name"], bool(a["passed"])) for a in base.get("assertions", [])]
            prod_pairs = [(a["name"], a["passed"]) for a in assertions]
            consistent = base_pairs == prod_pairs
            prefix_ok = all(a["name"].startswith(spec["expected_prefix"]) for a in assertions)
            ok = (
                proc.returncode == 0
                and len(assertions) == spec["expected_total"]
                and n_pass == spec["expected_total"]
                and finite_ok
                and consistent
                and prefix_ok
            )
            runs.append({
                "key": spec["key"],
                "label": spec["label"],
                "script": spec["script"],
                "output_json": spec["output"],
                "output_json_bytes": out_bytes,
                "exit_code": int(proc.returncode),
                "runtime_sec": round(elapsed, 4),
                "expected_total": spec["expected_total"],
                "assertions_total": len(assertions),
                "assertions_passed": n_pass,
                "output_finite": finite_ok,
                "baseline_consistent": consistent,
                "id_prefix_ok": prefix_ok,
                "declared_summary": summary_declared,
                "assertions": assertions,
                "stderr_tail": proc.stderr[-2000:] if proc.stderr else "",
                "passed": ok,
            })
    return {
        "isolation": "tempfile.TemporaryDirectory(prefix='adtc_v3_regression_')",
        "cwd": "临时目录（脚本产物只写入临时目录，不触碰主工作区）",
        "copied_dependencies": REGRESSION_DEPS,
        "runs": runs,
        "total": sum(r["assertions_total"] for r in runs),
        "passed": sum(r["assertions_passed"] for r in runs),
        "all_runs_ok": all(r["passed"] for r in runs),
    }


# ---------------------------------------------------------------------------
# 步骤 3：13 个受保护文件 SHA-256 门控
# ---------------------------------------------------------------------------

def snapshot_workspace() -> List[str]:
    """工作区顶层文件名集合（用于断言整轮执行零副作用）。"""
    return sorted(os.listdir(HERE))


def hash_protected() -> Dict[str, str]:
    return {name: sha256_file(os.path.join(HERE, name)) for name in sorted(PROTECTED_BASELINE)}


def compare_protected(before: Dict[str, str], after: Dict[str, str]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for name in sorted(PROTECTED_BASELINE):
        exp = PROTECTED_BASELINE[name]
        rows.append({
            "file": name,
            "expected_sha256": exp,
            "before_sha256": before[name],
            "after_sha256": after[name],
            "match_baseline": before[name] == exp and after[name] == exp,
            "unchanged": before[name] == after[name],
        })
    # 外部参考文件交叉校验（可选，仅在设置了 ADTC_PROTECTED_HASHES_REF 且文件存在时执行）
    if BASELINE_REF and os.path.isfile(BASELINE_REF):
        ref = load_json(BASELINE_REF)
        ref_state = "present"
        ref_file = BASELINE_REF
        ref_match: Optional[bool] = all(ref.get(k) == v for k, v in PROTECTED_BASELINE.items()) and \
            set(ref.keys()) == set(PROTECTED_BASELINE.keys())
    else:
        ref_state = "embedded_only"
        ref_file = "embedded:PROTECTED_BASELINE"
        ref_match = True
    return {
        "baseline_source": "内嵌 PROTECTED_BASELINE（13 个 v1.0/v2.0 受保护基线文件 SHA-256）",
        "baseline_reference_file": ref_file,
        "baseline_reference_state": ref_state,
        "baseline_reference_match": ref_match,
        "files": rows,
        "total": len(rows),
        "matched_baseline": sum(1 for r in rows if r["match_baseline"]),
        "unchanged": sum(1 for r in rows if r["unchanged"]),
        "all_ok": all(r["match_baseline"] and r["unchanged"] for r in rows)
        and (ref_match is not False),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()
    print("=" * 104)
    print("ADTC v3.0 全量门控回归（M5）：19 项 v3 断言独立复核 + v1/v2 隔离零回归 + 13 文件 SHA-256 门控")
    print("  工作目录：%s" % HERE)
    print("  Python %s · NumPy %s" % (platform.python_version(), np.__version__))
    print("=" * 104)

    # ---- 门控前置：受保护文件摘要 + 工作区文件清单
    before_hash = hash_protected()
    before_files = snapshot_workspace()
    print("\n[1/4] 已记录 13 个受保护文件的回归前 SHA-256 摘要")

    # ---- 步骤 1：19 项 v3 断言
    print("\n[2/4] 独立复核 M1–M4 的 19 项验收断言 ...")
    v3 = verify_v3_assertions()
    for item in v3["assertions"]:
        flag = "PASS" if item["passed"] else "FAIL"
        print("  [%s] %-42s 声明=%s 复核=%s" % (
            flag, item["id"],
            "通过" if item["declared_passed"] else "未通过",
            "通过" if item["recheck_passed"] else "未通过"))
        if not item["passed"]:
            for ck in item["checks"]:
                if not ck["ok"]:
                    print("        未达标判据：%s = %r（要求 %s）" % (ck["name"], ck["value"], ck["bound"]))
    print("  v3.0 断言：%d/%d 通过" % (v3["passed"], v3["total"]))

    # ---- 步骤 2：隔离回归
    print("\n[3/4] 在 tempfile.TemporaryDirectory() 隔离副本中回归执行 v1.0 / v2.0 ...")
    reg = run_isolated_regression()
    for r in reg["runs"]:
        flag = "PASS" if r["passed"] else "FAIL"
        print("  [%s] %-30s 退出码=%d 断言=%d/%d（期望 %d）产物=%d 字节 用时=%.2fs" % (
            flag, r["label"], r["exit_code"], r["assertions_passed"], r["assertions_total"],
            r["expected_total"], r["output_json_bytes"], r["runtime_sec"]))
        if not r["passed"] and r["stderr_tail"]:
            print("        stderr 尾部：%s" % r["stderr_tail"][-400:])
    print("  v1.0 + v2.0 回归：%d/%d 断言通过" % (reg["passed"], reg["total"]))

    # ---- 步骤 3：受保护文件门控
    print("\n[4/4] 校验 13 个受保护文件 SHA-256（回归前后 + 基线）...")
    after_hash = hash_protected()
    after_files = snapshot_workspace()
    prot = compare_protected(before_hash, after_hash)
    for row in prot["files"]:
        flag = "PASS" if (row["match_baseline"] and row["unchanged"]) else "FAIL"
        print("  [%s] %-28s %s" % (flag, row["file"], row["after_sha256"][:16] + "…"))
    files_set_unchanged = before_files == after_files
    print("  受保护文件：基线一致 %d/%d，前后零改动 %d/%d" % (
        prot["matched_baseline"], prot["total"], prot["unchanged"], prot["total"]))
    print("  工作区顶层文件名集合前后一致：%s" % ("是" if files_set_unchanged else "否"))

    all_passed = (
        v3["passed"] == v3["total"]
        and reg["all_runs_ok"]
        and prot["all_ok"]
        and files_set_unchanged
    )

    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "module": "run_benchmarks_v3",
        "meta": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "seed_policy": "本脚本不产生随机数；v1/v2 回归沿用各自脚本的固定种子，"
                           "隔离副本与主工作区结果应逐断言一致",
            "isolation_policy": "v1.0 / v2.0 基准脚本全部在 tempfile.TemporaryDirectory() "
                                "隔离副本中执行，产物只写入临时目录",
            "read_only_sources": [s["json"] for s in V3_SOURCES],
        },
        "v3_assertions": {
            "total": v3["total"],
            "passed": v3["passed"],
            "all_passed": v3["passed"] == v3["total"],
            "expected_ids": EXPECTED_ASSERTION_IDS,
            "modules": v3["modules"],
            "assertions": v3["assertions"],
        },
        "regression_v1_v2": {
            "total": reg["total"],
            "passed": reg["passed"],
            "all_runs_ok": reg["all_runs_ok"],
            "isolation": reg["isolation"],
            "cwd": reg["cwd"],
            "copied_dependencies": reg["copied_dependencies"],
            "runs": reg["runs"],
        },
        "protected_files": {
            "total": prot["total"],
            "matched_baseline": prot["matched_baseline"],
            "unchanged": prot["unchanged"],
            "all_ok": prot["all_ok"],
            "baseline_source": prot["baseline_source"],
            "baseline_reference_file": prot["baseline_reference_file"],
            "baseline_reference_state": prot["baseline_reference_state"],
            "baseline_reference_match": prot["baseline_reference_match"],
            "workspace_file_set_unchanged": files_set_unchanged,
            "files": prot["files"],
        },
        "gates": {
            "v3_assertions_all_green": v3["passed"] == v3["total"],
            "v1_v2_regression_all_green": reg["all_runs_ok"],
            "protected_13_of_13_unchanged": prot["all_ok"],
            "workspace_file_set_unchanged": files_set_unchanged,
        },
        "all_passed": all_passed,
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }

    assert_finite(payload, "benchmark_v3_summary")
    text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")

    size = os.path.getsize(OUT_JSON)
    print("\n已写入 %s：%d 字节（%.1f KB）" % (os.path.basename(OUT_JSON), size, size / 1024.0))
    print("总耗时：%.2f s" % (time.perf_counter() - t0))
    print("全部门控：%s" % ("全部通过" if all_passed else "存在未通过项"))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
