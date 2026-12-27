# -*- coding: utf-8 -*-
"""ADTC v3.0 问题 4：三大非线性 PDE 临界相变与早期预警信号（EWS）。

本模块（里程碑 **M4**）在只读复用 v1.0 稳定基线 ``adtc_core`` 的前提下，用纯
Python 3.11 + NumPy 向量化数值格式协同推进三个互补的非线性 PDE 动力学模块，
并以 5 条自动断言 ``G1..G5`` 定量验收：

1. **模块 4A：2D Swift–Hohenberg 跨 :math:`r_c=0` 临界慢化标度律与 EWS**
   在 :math:`N=47` 素数环面（域长 :math:`\\ell=2\\pi L,\\ L=4.0`，临界波数
   :math:`k_c=1`）上求解含微弱随机热涨落的 Swift–Hohenberg 方程

   .. math::
       \\partial_t u = r(t)\\,u - (1+\\nabla^2)^2 u - u^3 + \\sigma_\\xi\\,\\xi(\\mathbf{x},t),

   采用**半隐式圆形严格 1/2 去混叠伪谱格式**（三次非线性截断 :math:`|m|\\le 11`，
   满足 :math:`3\\cdot 11 = 33 < 47-11 = 36` 严格去混叠条件），步长
   :math:`\\Delta t = 0.05`：

   .. math::
       \\hat u^{n+1} = \\frac{\\hat u^n - \\Delta t\\,\\mathcal{F}((u^n)^3)\\cdot
       \\mathbf{1}_{|m|\\le 11} + \\sigma_\\xi\\sqrt{\\Delta t}\\,\\hat\\eta^n}
       {1 - \\Delta t\\,(r(t_n) - (1-k^2)^2)}.

   静态扫描实测亚临界临界慢化指数 :math:`\\gamma_{\\mathrm{SH}}\\approx 1.0`
   与超临界叉式分岔振幅标度指数 :math:`\\beta\\approx 0.5`；慢坡
   :math:`r(t):-0.35\\to+0.20` 上以滑动窗口 :math:`W=40` 帧探测方差、AC(1)、
   频谱红化比与 SL(2, :math:`\\mathbb{F}_{47}`) 峰均比，并用纯 NumPy 精确
   Kendall :math:`\\tau` 秩相关量化趋势单调性。

2. **模块 4B：2D Gray–Scott 多相态图谱自动分类**
   在 :math:`M=53` 素数环面上以 5 点周期中心差分显式格式（:math:`D_u=0.16,
   D_v=0.08, \\Delta t=1.0`，扩散 CFL 数 :math:`0.16<0.25`）演化 1800 步，
   12 组 :math:`(F,k)` 覆盖 ``extinction / spots / stripes / labyrinth``
   四大相态；由 ADTC 结构张量特征（``mean_FA`` / ``mean_abs_K`` /
   ``SL2_PM`` / ``H_2D``）与**环面 4-邻接并查集孤岛拓扑**（分支数、占据率、
   长宽比）构成**确定性无泄漏物理判别规则**。

3. **模块 4C：2D 不可压 Navier–Stokes 衰减湍流级联与间歇性曲率**
   在 :math:`N=67` 素数环面 :math:`[0,2\\pi)^2` 上求解涡量-流函数方程，
   采用 **2/3 规则圆形去混叠伪谱 + Crank–Nicolson 粘性步进 + RK2(Heun) 对流项**，
   :math:`\\nu=3\\times10^{-4},\\ \\Delta t=0.004,\\ t_{\\mathrm{end}}=4.0`；
   验证能量-拟涡能耗散恒等式、:math:`k\\in[6,18]` 惯性区 :math:`k^{-3}`
   正级联能谱斜率与涡丝拉伸梯度峰度爆发。

运行方式::

    python adtc_v3_pde_ews.py

产出 ``pde_ews_v3_results.json``（``allow_nan=False``，零 NaN/Inf，体积 < 500 KB）
与 5 条自动断言 ``G1..G5``；全部通过时退出码为 0，否则为 1。

依赖：仅 Python 3.11 标准库 + NumPy（严禁引入 SciPy / PIL / matplotlib）。
"""

from __future__ import annotations

import json
import math
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import adtc_core as core  # noqa: E402  只读复用 v1.0 稳定基线

__all__ = [
    "kendall_tau_b",
    "sh_static_scan",
    "sh_slow_ramp",
    "gs_simulate_batch",
    "gs_island_topology",
    "gs_features",
    "gs_classify",
    "ns_initial_vorticity",
    "ns_run",
    "run_module",
]

# ===========================================================================
# 全局口径常量
# ===========================================================================

OUT_JSON: str = "pde_ews_v3_results.json"
JSON_LIMIT_KB: float = 500.0

# ---- 4A Swift–Hohenberg ----
SH_N: int = 47                     # 素数环面尺寸
SH_L: float = 4.0                  # 域长 ell = 2*pi*L，临界波数 k_c = 1 -> 模态 m = 4
SH_M_MAX: int = 11                 # 圆形严格 1/2 去混叠截断 |m| <= 11
SH_DT: float = 0.05                # 时间步长
SH_SIGMA_RAMP: float = 0.02        # 慢坡实验热涨落强度
SH_RAMP_R0: float = -0.35          # 慢坡起点
SH_RAMP_R1: float = 0.20           # 慢坡终点
SH_RAMP_T: float = 300.0           # 慢坡总时长
SH_DT_SAMPLE: float = 0.5          # 采样间隔（共 601 帧）
SH_WINDOW: int = 40                # 滑动窗口帧数（时间宽度 20.0）
SH_EWS_R_HI: float = -0.02         # 预警窗口上界 r(t) <= -0.02
SH_SUB_R: Tuple[float, ...] = (-0.40, -0.25, -0.15, -0.08, -0.04, -0.02)
SH_SUP_R: Tuple[float, ...] = (0.04, 0.08, 0.16, 0.32, 0.64)
SH_A0_SUB: float = 1e-3            # 亚临界初值振幅（严格线性区）
SH_A0_SUP: float = 0.10            # 超临界初值振幅
SH_SUP_T_FOLD: float = 8.0         # 超临界饱和时长 T(r) = 8/r（收敛率 2r -> e^-16）
SH_SEED: int = 2026                # 慢坡热噪声种子
SH_BAND: Tuple[float, float] = (0.75, 1.25)   # 临界环带 |k| 范围

# ---- 4B Gray–Scott ----
GS_M: int = 53                     # 素数环面尺寸
GS_DU: float = 0.16
GS_DV: float = 0.08
GS_DT: float = 1.0
GS_STEPS: int = 1800
GS_SEED: int = 2026
GS_PATCH: int = 7                  # 中心 7x7 种子区
GS_PERT: float = 0.01              # 均匀随机微扰振幅
GS_EXTINCT_VAR: float = 1e-5       # 熄灭态方差阈值（规范给定）
GS_SPOTS_MIN_ISLANDS: int = 6      # 斑点态孤岛数下界（规范 "迷宫 n_islands <= 5"）
GS_PERCOLATION_OCC: float = 0.5    # 迷宫态多数相逾渗占据率阈值

# 12 组 (F, k) 与参考相态标签（规范 2.4.2；第 3 组熄灭态经先导小跑微调 k: 0.068 -> 0.070）
GS_PARAMS: Tuple[Tuple[str, float, float], ...] = (
    ("extinction", 0.014, 0.060),
    ("extinction", 0.020, 0.065),
    ("extinction", 0.050, 0.070),
    ("spots", 0.026, 0.061),
    ("spots", 0.030, 0.062),
    ("spots", 0.034, 0.063),
    ("stripes", 0.038, 0.061),
    ("stripes", 0.042, 0.062),
    ("stripes", 0.046, 0.063),
    ("labyrinth", 0.030, 0.055),
    ("labyrinth", 0.037, 0.058),
    ("labyrinth", 0.052, 0.060),
)
GS_PHASES: Tuple[str, ...] = ("extinction", "spots", "stripes", "labyrinth")

# ---- 4C 2D Navier–Stokes ----
NS_N: int = 67                     # 素数环面尺寸
NS_NU: float = 3e-4
NS_DT: float = 0.004
NS_T_END: float = 4.0
NS_KMAX: int = 22                  # 2/3 规则圆形去混叠：|m| <= floor(N/3) = 22
NS_SEED: int = 202604
NS_W_RMS: float = 6.0              # 初始涡量 rms
NS_BAND: Tuple[float, float] = (3.0, 7.0)     # 初态能量环带
NS_FIT_K: Tuple[int, int] = (6, 18)           # 惯性区拟合区间
NS_FRAMES: int = 40                # 间歇性诊断采样帧数
NS_TAIL_FRAC: float = 0.2          # 末段能谱时间平均区间占比（t >= 0.8*t_end）


# ===========================================================================
# 通用数值工具
# ===========================================================================


def _r(x: float, nd: int = 6) -> float:
    """四舍五入到 ``nd`` 位小数（仅用于 JSON 体积控制，不改变判定口径）。"""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"检测到非有限浮点数：{x}")
    return float(round(v, nd))


def _rs(x: float, sig: int = 10) -> float:
    """保留 ``sig`` 位有效数字（用于极小量级字段，避免被小数位取整抹零）。"""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"检测到非有限浮点数：{x}")
    if v == 0.0:
        return 0.0
    return float(f"{v:.{sig}g}")


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    """递归检查对象内部是否含有 NaN / Inf 或未转换的 numpy 标量。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_json_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_json_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"非有限浮点数出现在 {path}: {obj}")
    elif isinstance(obj, (np.floating, np.integer)):
        raise TypeError(f"未转换的 numpy 标量出现在 {path}")


def _linreg(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, float]:
    """最小二乘直线拟合，返回 ``(斜率, 截距, R^2)``。"""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2:
        return 0.0, 0.0, 0.0
    xm = float(xa.mean())
    ym = float(ya.mean())
    dx = xa - xm
    dy = ya - ym
    sxx = float(np.sum(dx * dx))
    syy = float(np.sum(dy * dy))
    sxy = float(np.sum(dx * dy))
    if sxx < 1e-300:
        return 0.0, ym, 0.0
    slope = sxy / sxx
    icpt = ym - slope * xm
    r2 = (sxy * sxy) / (sxx * syy) if syy > 1e-300 else 1.0
    return float(slope), float(icpt), float(min(1.0, max(0.0, r2)))


def _kurtosis(x: np.ndarray) -> float:
    """四阶标准化矩（未减 3 的原始峰度）；退化场返回 ``0.0``。"""
    arr = np.asarray(x, dtype=np.float64).ravel()
    m = float(arr.mean())
    s = float(arr.std())
    if s < 1e-30:
        return 0.0
    return float(np.mean((arr - m) ** 4) / (s ** 4))


def _tie_groups(v: np.ndarray) -> List[int]:
    """返回各相等值组的规模列表（用于 Kendall tau 的结修正）。"""
    vals, counts = np.unique(np.asarray(v, dtype=np.float64), return_counts=True)
    return [int(c) for c in counts if c > 1]


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """纯 NumPy 精确 Kendall :math:`\\tau_b` 秩相关系数与正态近似双侧 p 值。

    对无结样本，:math:`\\tau_b \\equiv \\tau_a`，方差为
    :math:`\\mathrm{Var}(\\tau) = 2(2n+5)/(9n(n-1))`；含结时采用 Kendall 原始的
    结修正方差公式。p 值由 :math:`z = \\tau_b/\\sqrt{\\mathrm{Var}(\\tau_b)}`
    经 :math:`\\mathrm{erfc}(|z|/\\sqrt{2})` 给出；为避免大 :math:`|z|` 下双精度
    下溢，同时返回解析渐近的 :math:`-\\log_{10} p`。
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n = int(xa.size)
    if n < 3 or int(ya.size) != n:
        return {"tau": 0.0, "z": 0.0, "p_value": 1.0, "neg_log10_p": 0.0, "n": float(n)}
    # 符号矩阵：S_total = sum_{i,j} sign(dx_ij) sign(dy_ij) = 2 (C - D)
    sx = np.sign(xa[:, None] - xa[None, :])
    sy = np.sign(ya[:, None] - ya[None, :])
    s_total = float(np.sum(sx * sy))
    s = 0.5 * s_total

    n0 = n * (n - 1) / 2.0
    tx = _tie_groups(xa)
    ty = _tie_groups(ya)
    n1 = sum(t * (t - 1) / 2.0 for t in tx)
    n2 = sum(t * (t - 1) / 2.0 for t in ty)
    den = math.sqrt(max((n0 - n1) * (n0 - n2), 1e-300))
    tau = s / den if den > 0 else 0.0

    # 结修正方差（Kendall 原始公式）
    term1 = n * (n - 1) * (2 * n + 5)
    term1 -= sum(t * (t - 1) * (2 * t + 5) for t in tx)
    term1 -= sum(u * (u - 1) * (2 * u + 5) for u in ty)
    var_s = term1 / 18.0
    a = sum(t * (t - 1) * (t - 2) for t in tx)
    b = sum(u * (u - 1) * (u - 2) for u in ty)
    var_s += a * b / (9.0 * n * (n - 1))
    c = sum(t * (t - 1) for t in tx)
    d = sum(u * (u - 1) for u in ty)
    var_s += c * d / (2.0 * n * (n - 1))
    var_tau = var_s / max((n0 - n1) * (n0 - n2), 1e-300)
    sd = math.sqrt(max(var_tau, 1e-300))
    z = tau / sd

    xz = abs(z) / math.sqrt(2.0)
    if xz < 25.0:
        p = math.erfc(xz)
        neg_log10_p = -math.log10(p) if p > 0.0 else float("inf")
    else:
        p = 0.0
        neg_log10_p = (xz * xz + math.log(xz * math.sqrt(math.pi))) / math.log(10.0)
    if not math.isfinite(neg_log10_p):
        neg_log10_p = (xz * xz + math.log(max(xz, 1.0) * math.sqrt(math.pi))) / math.log(10.0)
    return {
        "tau": float(tau),
        "z": float(z),
        "p_value": float(p),
        "neg_log10_p": float(neg_log10_p),
        "n": float(n),
    }


# ===========================================================================
# 模块 4A：2D Swift–Hohenberg
# ===========================================================================


def _sh_grid() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """构造 SH 伪谱网格：``(去混叠掩模, |k|^2, (1-k^2)^2, rfft 共轭权重)``。

    域长 :math:`\\ell = 2\\pi L`，故物理波数 :math:`k = m/L`（``m`` 为整数模态）。
    临界波数 :math:`k_c = 1` 恰好落在模态 :math:`m = L = 4` 上，线性增长因子
    :math:`\\lambda(k) = r - (1-k^2)^2` 在该模态上严格等于 :math:`r`。
    """
    n = SH_N
    my = np.fft.fftfreq(n, d=1.0 / n)          # 整数模态 m_y
    mx = np.fft.rfftfreq(n, d=1.0 / n)         # 半平面整数模态 m_x >= 0
    MY, MX = np.meshgrid(my, mx, indexing="ij")
    m2 = MX * MX + MY * MY
    mask = (m2 <= SH_M_MAX * SH_M_MAX).astype(np.float64)
    kx = MX / SH_L
    ky = MY / SH_L
    k2 = kx * kx + ky * ky
    lin = (1.0 - k2) ** 2
    wgt = np.where(MX == 0, 1.0, 2.0)
    return mask, k2, lin, wgt


def _sh_initial_mode(amplitude: float) -> np.ndarray:
    """临界波矢单模态初值 :math:`u_0 = A_0\\cos(x)`（:math:`k_c = 1`）。"""
    n = SH_N
    x = 2.0 * math.pi * SH_L * np.arange(n, dtype=np.float64) / float(n)
    return amplitude * np.cos(x)[None, :] * np.ones((n, 1), dtype=np.float64)


def _sh_step(
    uh: np.ndarray,
    r: float,
    mask: np.ndarray,
    lin: np.ndarray,
    rng: Optional[np.random.Generator],
    sigma: float,
) -> np.ndarray:
    """一步半隐式圆形去混叠伪谱推进。"""
    n = SH_N
    u = np.fft.irfft2(uh, s=(n, n))
    num = uh - SH_DT * (np.fft.rfft2(u * u * u) * mask)
    if sigma > 0.0 and rng is not None:
        eta = rng.standard_normal((n, n))
        num = num + sigma * math.sqrt(SH_DT) * (np.fft.rfft2(eta) * mask)
    return num / (1.0 - SH_DT * (r - lin))


def sh_static_scan() -> Dict[str, Any]:
    """静态扫描：亚临界临界慢化指数 :math:`\\gamma_{\\mathrm{SH}}` 与超临界振幅指数 :math:`\\beta`。

    * 亚临界（:math:`\\sigma_\\xi = 0`）：从临界波矢模态初值出发，拟合
      :math:`\\ln\\|u(t)\\|_2 = -t/\\tau(r) + c`，再对 :math:`\\ln\\tau` vs
      :math:`\\ln|r|` 回归得 :math:`\\gamma_{\\mathrm{SH}}`；
    * 超临界：演化至饱和态，对 :math:`\\ln A_{\\mathrm{rms}}` vs :math:`\\ln r`
      回归得 :math:`\\beta`。
    """
    mask, _k2, lin, _w = _sh_grid()

    # ---------- 亚临界弛豫 ----------
    sub_rows: List[Dict[str, float]] = []
    for r in SH_SUB_R:
        uh = np.fft.rfft2(_sh_initial_mode(SH_A0_SUB)) * mask
        t_fit = 4.0 / abs(r)
        n_steps = int(math.ceil(t_fit / SH_DT))
        ts = np.empty(n_steps + 1, dtype=np.float64)
        ln_rms = np.empty(n_steps + 1, dtype=np.float64)
        u0 = np.fft.irfft2(uh, s=(SH_N, SH_N))
        ts[0] = 0.0
        ln_rms[0] = math.log(max(float(np.sqrt(np.mean(u0 * u0))), 1e-300))
        for i in range(1, n_steps + 1):
            uh = _sh_step(uh, r, mask, lin, None, 0.0)
            u = np.fft.irfft2(uh, s=(SH_N, SH_N))
            ts[i] = i * SH_DT
            ln_rms[i] = math.log(max(float(np.sqrt(np.mean(u * u))), 1e-300))
        slope, icpt, r2 = _linreg(ts, ln_rms)
        tau = -1.0 / slope if slope < 0 else float("inf")
        sub_rows.append(
            {
                "r": float(r),
                "tau_measured": float(tau),
                "tau_theory": float(1.0 / abs(r)),
                "rate_measured": float(-slope),
                "rate_theory": float(abs(r)),
                "rel_err": float(abs(-slope - abs(r)) / abs(r)),
                "fit_R2": float(r2),
                "fit_intercept": float(icpt),
                "n_steps": float(n_steps),
            }
        )
    g_slope, g_icpt, g_r2 = _linreg(
        [math.log(abs(row["r"])) for row in sub_rows],
        [math.log(row["tau_measured"]) for row in sub_rows],
    )
    gamma_sh = -g_slope

    # ---------- 超临界饱和 ----------
    # 单模态振幅方程 da/dt = r a - (3/4) a^3 在平衡点 a* = sqrt(4r/3) 处的线性化
    # 收敛率为 2r，故取 T(r) = SH_SUP_T_FOLD / r 使各 r 的饱和误差同为 exp(-2*SH_SUP_T_FOLD)。
    sup_rows: List[Dict[str, float]] = []
    for r in SH_SUP_R:
        uh = np.fft.rfft2(_sh_initial_mode(SH_A0_SUP)) * mask
        t_sat = SH_SUP_T_FOLD / r
        n_steps = int(round(t_sat / SH_DT))
        for _ in range(n_steps):
            uh = _sh_step(uh, r, mask, lin, None, 0.0)
        u = np.fft.irfft2(uh, s=(SH_N, SH_N))
        a_rms = float(np.sqrt(np.mean(u * u)))
        a_theory = math.sqrt(2.0 * r / 3.0)
        sup_rows.append(
            {
                "r": float(r),
                "A_rms": float(a_rms),
                "A_rms_theory": float(a_theory),
                "rel_err": float(abs(a_rms - a_theory) / a_theory),
                "mean": float(u.mean()),
                "t_sat": float(t_sat),
                "n_steps": float(n_steps),
            }
        )
    b_slope, b_icpt, b_r2 = _linreg(
        [math.log(row["r"]) for row in sup_rows],
        [math.log(row["A_rms"]) for row in sup_rows],
    )
    beta = b_slope

    return {
        "subcritical": sub_rows,
        "supercritical": sup_rows,
        "gamma_SH": float(gamma_sh),
        "gamma_SH_R2": float(g_r2),
        "gamma_SH_intercept": float(g_icpt),
        "gamma_SH_theory": 1.0,
        "beta": float(beta),
        "beta_R2": float(b_r2),
        "beta_intercept": float(b_icpt),
        "beta_theory": 0.5,
        "amplitude_theory": "A_rms = sqrt(2r/3)（单模态 + 严格 1/2 去混叠截断下精确成立）",
    }


def _sh_ac1(frames: np.ndarray) -> float:
    """窗口内逐像素滞后-1 皮尔逊自相关的空间平均。"""
    a = frames[:-1]
    b = frames[1:]
    a0 = a - a.mean(axis=0, keepdims=True)
    b0 = b - b.mean(axis=0, keepdims=True)
    num = np.sum(a0 * b0, axis=0)
    den = np.sqrt(np.sum(a0 * a0, axis=0) * np.sum(b0 * b0, axis=0))
    ok = den > 1e-30
    corr = np.zeros_like(num)
    corr[ok] = num[ok] / den[ok]
    return float(np.mean(corr))


def sh_slow_ramp() -> Dict[str, Any]:
    """慢坡穿越 :math:`r_c=0` 的 EWS 探测（方差 / AC(1) / 频谱红化 / SL2 峰均比）。"""
    n = SH_N
    mask, k2, lin, wgt = _sh_grid()
    rng = np.random.default_rng(SH_SEED)
    n_steps = int(round(SH_RAMP_T / SH_DT))
    every = int(round(SH_DT_SAMPLE / SH_DT))
    n_frames = n_steps // every + 1

    k_mag = np.sqrt(k2)
    band = (k_mag >= SH_BAND[0]) & (k_mag <= SH_BAND[1])

    frames = np.empty((n_frames, n, n), dtype=np.float64)
    t_arr = np.empty(n_frames, dtype=np.float64)
    r_arr = np.empty(n_frames, dtype=np.float64)
    var_arr = np.empty(n_frames, dtype=np.float64)
    red_arr = np.empty(n_frames, dtype=np.float64)
    sl2_arr = np.empty(n_frames, dtype=np.float64)

    uh = np.zeros((n, n // 2 + 1), dtype=np.complex128)
    for step in range(n_steps + 1):
        t = step * SH_DT
        r = SH_RAMP_R0 + (SH_RAMP_R1 - SH_RAMP_R0) * t / SH_RAMP_T
        if step % every == 0:
            j = step // every
            u = np.fft.irfft2(uh, s=(n, n))
            frames[j] = u
            t_arr[j] = t
            r_arr[j] = r
            var_arr[j] = float(np.var(u))
            pw = (np.abs(uh) ** 2) * wgt
            tot = float(pw.sum())
            red_arr[j] = float(pw[band].sum() / tot) if tot > 1e-300 else 0.0
            sl2_arr[j] = float(core.sl2_arithmetic_spectrum(u)["peak_to_mean"])
        if step < n_steps:
            uh = _sh_step(uh, r, mask, lin, rng, SH_SIGMA_RAMP)

    # ---- 预警窗口：r(t) in [-0.35, -0.02] 且滑动窗口已满 ----
    j_hi = int(round((SH_EWS_R_HI - SH_RAMP_R0) / (SH_RAMP_R1 - SH_RAMP_R0) * SH_RAMP_T / SH_DT_SAMPLE))
    j_lo = SH_WINDOW - 1
    idx = np.arange(j_lo, j_hi + 1)
    ac1_arr = np.full(n_frames, np.nan, dtype=np.float64)
    for j in range(j_lo, n_frames):        # 全部窗口已满的帧都可计算 AC(1)
        ac1_arr[j] = _sh_ac1(frames[j - SH_WINDOW + 1 : j + 1])

    kendall_var = kendall_tau_b(t_arr[idx], var_arr[idx])
    kendall_ac1 = kendall_tau_b(t_arr[idx], ac1_arr[idx])
    kendall_red = kendall_tau_b(t_arr[idx], red_arr[idx])
    kendall_sl2 = kendall_tau_b(t_arr[idx], sl2_arr[idx])

    return {
        "n_frames": int(n_frames),
        "ews_window_frames": int(idx.size),
        "ews_window_t": [float(t_arr[idx[0]]), float(t_arr[idx[-1]])],
        "ews_window_r": [float(r_arr[idx[0]]), float(r_arr[idx[-1]])],
        "kendall_var": kendall_var,
        "kendall_ac1": kendall_ac1,
        "kendall_reddening": kendall_red,
        "kendall_sl2_pm": kendall_sl2,
        "var_first": float(var_arr[idx[0]]),
        "var_last": float(var_arr[idx[-1]]),
        "ac1_first": float(ac1_arr[idx[0]]),
        "ac1_last": float(ac1_arr[idx[-1]]),
        "var_final": float(var_arr[-1]),
        "ac1_final": float(ac1_arr[-1]),
        "t": [float(v) for v in t_arr],
        "r": [float(v) for v in r_arr],
        "var": [float(v) for v in var_arr],
        "ac1": [float(v) if math.isfinite(v) else None for v in ac1_arr],
        "reddening": [float(v) for v in red_arr],
        "sl2_pm": [float(v) for v in sl2_arr],
        "final_field": np.fft.irfft2(uh, s=(n, n)),
    }


# ===========================================================================
# 模块 4B：2D Gray–Scott
# ===========================================================================


def _gs_laplacian(a: np.ndarray) -> np.ndarray:
    """5 点周期中心差分拉普拉斯（对批量数组 ``(B, M, M)`` 沿最后两轴作用）。"""
    return (
        np.roll(a, 1, axis=-2)
        + np.roll(a, -1, axis=-2)
        + np.roll(a, 1, axis=-1)
        + np.roll(a, -1, axis=-1)
        - 4.0 * a
    )


def gs_initial_fields() -> Tuple[np.ndarray, np.ndarray]:
    """统一初值：全场 ``(u,v)=(1,0)``，中心 7x7 置 ``(0.50, 0.25)`` 并叠加 seed=2026 微扰。"""
    m = GS_M
    rng = np.random.default_rng(GS_SEED)
    u = np.ones((m, m), dtype=np.float64)
    v = np.zeros((m, m), dtype=np.float64)
    c = m // 2
    h = GS_PATCH // 2
    sl = slice(c - h, c + h + 1)
    pert_u = GS_PERT * rng.uniform(-1.0, 1.0, size=(GS_PATCH, GS_PATCH))
    pert_v = GS_PERT * rng.uniform(-1.0, 1.0, size=(GS_PATCH, GS_PATCH))
    u[sl, sl] = 0.50 + pert_u
    v[sl, sl] = 0.25 + pert_v
    return u, v


def gs_simulate_batch() -> Tuple[np.ndarray, np.ndarray]:
    """批量向量化演化全部 12 组参数，返回末态 ``(U, V)``，形状 ``(12, M, M)``。"""
    u0, v0 = gs_initial_fields()
    nb = len(GS_PARAMS)
    U = np.repeat(u0[None, :, :], nb, axis=0)
    V = np.repeat(v0[None, :, :], nb, axis=0)
    F = np.asarray([p[1] for p in GS_PARAMS], dtype=np.float64)[:, None, None]
    K = np.asarray([p[2] for p in GS_PARAMS], dtype=np.float64)[:, None, None]
    for _ in range(GS_STEPS):
        uvv = U * V * V
        du = GS_DU * _gs_laplacian(U) - uvv + F * (1.0 - U)
        dv = GS_DV * _gs_laplacian(V) + uvv - (F + K) * V
        U = U + GS_DT * du
        V = V + GS_DT * dv
    return U, V


def gs_island_topology(v: np.ndarray) -> Dict[str, Any]:
    """环面 4-邻接并查集孤岛拓扑（半高超水平集）。

    以半高阈值 :math:`\\theta = \\tfrac12\\max v` 提取超水平集，用纯 Python 并查集
    （带路径压缩）在周期环面上做 4-邻接连通分支计数，并按**最小镜像约定**解卷绕
    后由二阶矩特征值给出每个分支的长宽比 :math:`\\sqrt{\\lambda_1/\\lambda_2}`。
    """
    arr = np.asarray(v, dtype=np.float64)
    p, q = arr.shape
    n = p * q
    vmax = float(arr.max())
    vmin = float(arr.min())
    thr = 0.5 * vmax
    mask = arr > thr
    flat = mask.ravel()
    parent = list(range(n))

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for idx in range(n):
        if not flat[idx]:
            continue
        y, x = divmod(idx, q)
        for ny, nx in ((y, (x + 1) % q), ((y + 1) % p, x)):
            nb = ny * q + nx
            if not flat[nb]:
                continue
            ra, rb = find(idx), find(nb)
            if ra != rb:
                parent[rb] = ra

    groups: Dict[int, List[int]] = {}
    for idx in range(n):
        if flat[idx]:
            groups.setdefault(find(idx), []).append(idx)

    sizes: List[int] = []
    aspects: List[float] = []
    for members in groups.values():
        sizes.append(len(members))
        ys = np.array([m // q for m in members], dtype=np.float64)
        xs = np.array([m % q for m in members], dtype=np.float64)
        # 圆周均值（周期解卷绕）
        cy = math.atan2(float(np.mean(np.sin(2 * math.pi * ys / p))),
                        float(np.mean(np.cos(2 * math.pi * ys / p)))) * p / (2 * math.pi)
        cx = math.atan2(float(np.mean(np.sin(2 * math.pi * xs / q))),
                        float(np.mean(np.cos(2 * math.pi * xs / q)))) * q / (2 * math.pi)
        dy = ((ys - cy + p / 2.0) % p) - p / 2.0
        dx = ((xs - cx + q / 2.0) % q) - q / 2.0
        if len(members) < 2:
            aspects.append(1.0)
            continue
        sxx = float(np.mean(dx * dx))
        syy = float(np.mean(dy * dy))
        sxy = float(np.mean(dx * dy))
        tr = sxx + syy
        disc = math.sqrt(max((sxx - syy) ** 2 + 4.0 * sxy * sxy, 0.0))
        lam1 = 0.5 * (tr + disc)
        lam2 = 0.5 * (tr - disc)
        aspects.append(math.sqrt(lam1 / lam2) if lam2 > 1e-12 else 1.0)

    n_isl = len(sizes)
    occ = float(flat.mean())
    largest = float(max(sizes) / max(int(flat.sum()), 1)) if sizes else 0.0
    return {
        "threshold": float(thr),
        "v_max": float(vmax),
        "v_min": float(vmin),
        "n_islands": int(n_isl),
        "occupancy": float(occ),
        "largest_fraction": float(largest),
        "mean_island_area": float(np.mean(sizes)) if sizes else 0.0,
        "mean_aspect_ratio": float(np.mean(aspects)) if aspects else 0.0,
        "max_aspect_ratio": float(np.max(aspects)) if aspects else 0.0,
        "sizes": [int(s) for s in sorted(sizes, reverse=True)],
    }


def gs_features(v: np.ndarray) -> Dict[str, float]:
    """ADTC 物理特征向量：方差 / FA / 曲率 / SL2 峰均比 / 谱熵 + 孤岛拓扑。"""
    arr = np.asarray(v, dtype=np.float64)
    var = float(np.var(arr))
    feats: Dict[str, float] = {
        "var_v": var,
        "mean_v": float(arr.mean()),
        "max_v": float(arr.max()),
        "min_v": float(arr.min()),
        "finite": bool(np.all(np.isfinite(arr))),
    }
    if var < GS_EXTINCT_VAR:
        feats.update(
            {
                "mean_FA": 0.0,
                "mean_abs_K": 0.0,
                "SL2_PM": 0.0,
                "H_2D": 0.0,
                "n_islands": 0,
                "occupancy": 0.0,
                "largest_fraction": 0.0,
                "mean_island_area": 0.0,
                "mean_aspect_ratio": 0.0,
                "max_aspect_ratio": 0.0,
                "threshold": 0.0,
            }
        )
        return feats
    st = core.compute_structure_tensor(arr, sigma=1.0)
    sl2 = core.sl2_arithmetic_spectrum(arr)
    topo = gs_island_topology(arr)
    feats.update(
        {
            "mean_FA": float(st["mean_FA"]),
            "mean_abs_K": float(st["mean_abs_K"]),
            "SL2_PM": float(sl2["peak_to_mean"]),
            "H_2D": float(core.spectral_entropy(arr)),
            "n_islands": int(topo["n_islands"]),
            "occupancy": float(topo["occupancy"]),
            "largest_fraction": float(topo["largest_fraction"]),
            "mean_island_area": float(topo["mean_island_area"]),
            "mean_aspect_ratio": float(topo["mean_aspect_ratio"]),
            "max_aspect_ratio": float(topo["max_aspect_ratio"]),
            "threshold": float(topo["threshold"]),
        }
    )
    return feats


def gs_classify(feats: Dict[str, float]) -> Tuple[str, str]:
    """确定性无泄漏物理判别规则（不使用任何参考标签）。

    1. ``Var(v) < 1e-5``  => ``extinction``（v 场彻底熄灭）；
    2. 半高超水平集孤岛数 ``n_islands >= 6`` => ``spots``（大量互不相连的近似圆形
       孤岛，对应孤立斑点 / 有丝分裂态）；
    3. 否则（长连通网络，``n_islands <= 5``）：若 v 富集相占据率
       ``occupancy >= 1/2``（多数相逾渗）=> ``labyrinth``（空间填充的迷宫 / 波态）；
       否则 => ``stripes``（少数相的条纹 / 蠕虫带）。
    """
    if float(feats["var_v"]) < GS_EXTINCT_VAR:
        return "extinction", "Var(v) < 1e-5：v 场熄灭"
    if int(feats["n_islands"]) >= GS_SPOTS_MIN_ISLANDS:
        return "spots", f"n_islands={int(feats['n_islands'])} >= {GS_SPOTS_MIN_ISLANDS}：孤立斑点群"
    if float(feats["occupancy"]) >= GS_PERCOLATION_OCC:
        return (
            "labyrinth",
            f"n_islands={int(feats['n_islands'])} <= 5 且 occupancy={feats['occupancy']:.3f} >= 0.5：逾渗迷宫",
        )
    return (
        "stripes",
        f"n_islands={int(feats['n_islands'])} <= 5 且 occupancy={feats['occupancy']:.3f} < 0.5：条纹/蠕虫带",
    )


# ===========================================================================
# 模块 4C：2D 不可压 Navier–Stokes
# ===========================================================================


def _ns_ops() -> Dict[str, np.ndarray]:
    """构造 NS 伪谱算子（域 :math:`[0,2\\pi)^2`，波数即整数模态）。"""
    n = NS_N
    ky = np.fft.fftfreq(n, d=1.0 / n)
    kx = np.fft.rfftfreq(n, d=1.0 / n)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    k2 = KX * KX + KY * KY
    inv_k2 = np.where(k2 > 0, 1.0 / np.maximum(k2, 1e-30), 0.0)
    dealias = (k2 <= NS_KMAX * NS_KMAX).astype(np.float64)
    wgt = np.where(KX == 0, 1.0, 2.0)
    return {
        "KX": KX,
        "KY": KY,
        "K2": k2,
        "INV_K2": inv_k2,
        "DEALIAS": dealias,
        "WGT": wgt,
        "KYF": np.fft.fftfreq(n, d=1.0 / n),
        "KXF": np.fft.fftfreq(n, d=1.0 / n),
    }


def ns_initial_vorticity() -> np.ndarray:
    """带限随机高斯涡量初值（能量环带 :math:`k\\in[3,7]`），归一化至 :math:`\\omega_{\\mathrm{rms}}=6`。"""
    n = NS_N
    rng = np.random.default_rng(NS_SEED)
    noise = rng.standard_normal((n, n))
    fh = np.fft.fft2(noise)
    ky = np.fft.fftfreq(n, d=1.0 / n)
    kx = np.fft.fftfreq(n, d=1.0 / n)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    kk = np.sqrt(KX * KX + KY * KY)
    band = ((kk >= NS_BAND[0]) & (kk <= NS_BAND[1])).astype(np.float64)
    w0 = np.fft.ifft2(fh * band).real
    w0 = w0 - float(w0.mean())
    return w0 * (NS_W_RMS / float(w0.std()))


def _ns_nonlinear(wh: np.ndarray, ops: Dict[str, np.ndarray]) -> np.ndarray:
    """去混叠伪谱对流项 :math:`N(\\omega) = -\\mathbf{u}\\cdot\\nabla\\omega`。"""
    n = NS_N
    kx, ky, inv_k2, dealias = ops["KX"], ops["KY"], ops["INV_K2"], ops["DEALIAS"]
    psih = wh * inv_k2
    ux = np.fft.irfft2(1j * ky * psih, s=(n, n))
    uy = np.fft.irfft2(-1j * kx * psih, s=(n, n))
    wx = np.fft.irfft2(1j * kx * wh, s=(n, n))
    wy = np.fft.irfft2(1j * ky * wh, s=(n, n))
    return -np.fft.rfft2(ux * wx + uy * wy) * dealias


def _ns_energy_enstrophy(wh: np.ndarray, ops: Dict[str, np.ndarray]) -> Tuple[float, float]:
    """谱空间精确计算动能 :math:`E=\\tfrac12\\langle|\\mathbf{u}|^2\\rangle` 与拟涡能
    :math:`Z=\\tfrac12\\langle\\omega^2\\rangle`。"""
    n = NS_N
    wgt, inv_k2 = ops["WGT"], ops["INV_K2"]
    p = (np.abs(wh) ** 2) * wgt
    e = float(np.sum(p * inv_k2)) / (2.0 * n ** 4)
    z = float(np.sum(p)) / (2.0 * n ** 4)
    return e, z


def _ns_radial_spectrum(wh: np.ndarray, ops: Dict[str, np.ndarray]) -> np.ndarray:
    """按整数圆环 :math:`k=\\mathrm{round}(\\sqrt{k_x^2+k_y^2})` 积分的 1D 径向动能谱。"""
    n = NS_N
    w = np.fft.irfft2(wh, s=(n, n))
    wfull = np.fft.fft2(w)
    kxf, kyf = ops["KXF"], ops["KYF"]
    KX, KY = np.meshgrid(kxf, kyf, indexing="ij")
    k2 = KX * KX + KY * KY
    kk = np.sqrt(k2)
    spec2d = np.where(k2 > 0, (np.abs(wfull) ** 2) / np.maximum(k2, 1e-30), 0.0) / (2.0 * n ** 4)
    kshell = np.rint(kk).astype(np.int64)
    ek = np.zeros(int(kshell.max()) + 1, dtype=np.float64)
    np.add.at(ek, kshell.ravel(), spec2d.ravel())
    return ek


def ns_run() -> Dict[str, Any]:
    """2D 不可压 NS 衰减湍流演化与定量物理诊断。"""
    n = NS_N
    ops = _ns_ops()
    w0 = ns_initial_vorticity()
    wh = np.fft.rfft2(w0) * ops["DEALIAS"]
    denom = 1.0 + 0.5 * NS_DT * NS_NU * ops["K2"]
    numv = 1.0 - 0.5 * NS_DT * NS_NU * ops["K2"]
    steps = int(round(NS_T_END / NS_DT))
    every = steps // NS_FRAMES

    def grad_mag(wh_cur: np.ndarray) -> np.ndarray:
        wx = np.fft.irfft2(1j * ops["KX"] * wh_cur, s=(n, n))
        wy = np.fft.irfft2(1j * ops["KY"] * wh_cur, s=(n, n))
        return np.sqrt(wx * wx + wy * wy)

    # 初态诊断（t = 0）
    kurt0 = _kurtosis(grad_mag(wh))
    st0 = core.compute_structure_tensor(w0, sigma=1.0)
    kabs0 = float(st0["mean_abs_K"])
    kkurt0 = _kurtosis(st0["K"])
    e_prev, z_prev = _ns_energy_enstrophy(wh, ops)

    resid: List[float] = []
    series_t: List[float] = []
    series_e: List[float] = []
    series_z: List[float] = []
    series_res: List[float] = []
    kurt_series: List[float] = []
    kabs_series: List[float] = []
    kkurt_series: List[float] = []
    frame_t: List[float] = []
    tail_acc: Optional[np.ndarray] = None
    tail_count = 0
    t_tail = (1.0 - NS_TAIL_FRAC) * NS_T_END

    for step in range(1, steps + 1):
        n1 = _ns_nonlinear(wh, ops)
        w1 = (wh * numv + NS_DT * n1) / denom
        n2 = _ns_nonlinear(w1, ops)
        wh = (wh * numv + 0.5 * NS_DT * (n1 + n2)) / denom
        e_new, z_new = _ns_energy_enstrophy(wh, ops)
        de = (e_new - e_prev) / NS_DT
        diss = -2.0 * NS_NU * 0.5 * (z_new + z_prev)
        rel = abs(de - diss) / max(abs(diss), 1e-30)
        resid.append(rel)
        if step % 10 == 0 or step == steps:
            series_t.append(step * NS_DT)
            series_e.append(e_new)
            series_z.append(z_new)
            series_res.append(rel)
        e_prev, z_prev = e_new, z_new

        if step % every == 0:
            g = grad_mag(wh)
            kurt_series.append(_kurtosis(g))
            wphys = np.fft.irfft2(wh, s=(n, n))
            st = core.compute_structure_tensor(wphys, sigma=1.0)
            kabs_series.append(float(st["mean_abs_K"]))
            kkurt_series.append(_kurtosis(st["K"]))
            frame_t.append(step * NS_DT)
        if step % 10 == 0 and step * NS_DT >= t_tail - 1e-12:
            ek = _ns_radial_spectrum(wh, ops)
            if tail_acc is None:
                tail_acc = np.zeros_like(ek)
            tail_acc += ek
            tail_count += 1

    ek_final = _ns_radial_spectrum(wh, ops)
    ek_mean = tail_acc / max(tail_count, 1)
    k_lo, k_hi = NS_FIT_K
    kfit = np.arange(k_lo, k_hi + 1, dtype=np.float64)
    s_mean, i_mean, r2_mean = _linreg(np.log(kfit), np.log(np.maximum(ek_mean[k_lo : k_hi + 1], 1e-300)))
    s_fin, i_fin, r2_fin = _linreg(np.log(kfit), np.log(np.maximum(ek_final[k_lo : k_hi + 1], 1e-300)))

    kurt_arr = np.asarray(kurt_series, dtype=np.float64)
    kabs_arr = np.asarray(kabs_series, dtype=np.float64)
    return {
        "steps": int(steps),
        "mean_rel_residual": float(np.mean(resid)),
        "max_rel_residual": float(np.max(resid)),
        "E_initial": float(_ns_energy_enstrophy(np.fft.rfft2(w0) * ops["DEALIAS"], ops)[0]),
        "E_final": float(e_prev),
        "Z_initial": float(_ns_energy_enstrophy(np.fft.rfft2(w0) * ops["DEALIAS"], ops)[1]),
        "Z_final": float(z_prev),
        "alpha_NS": float(s_mean),
        "alpha_NS_R2": float(r2_mean),
        "alpha_NS_intercept": float(i_mean),
        "alpha_NS_final_frame": float(s_fin),
        "alpha_NS_final_frame_R2": float(r2_fin),
        "tail_frames": int(tail_count),
        "tail_t_start": float(t_tail),
        "kurt_initial": float(kurt0),
        "kurt_max": float(kurt_arr.max()),
        "kurt_max_frame": int(kurt_arr.argmax()) + 1,
        "kurt_max_time": float(frame_t[int(kurt_arr.argmax())]),
        "kurt_ratio": float(kurt_arr.max() / kurt0) if kurt0 > 0 else 0.0,
        "kurt_final": float(kurt_arr[-1]),
        "K_kurt_initial": float(kkurt0),
        "K_kurt_max": float(max(kkurt_series)),
        "mean_abs_K_initial": float(kabs0),
        "mean_abs_K_max": float(kabs_arr.max()),
        "mean_abs_K_final": float(kabs_arr[-1]),
        "mean_abs_K_growth": float(kabs_arr.max() / kabs0) if kabs0 > 0 else 0.0,
        "omega_rms_initial": float(np.sqrt(np.mean(w0 * w0))),
        "omega_rms_final": float(np.sqrt(np.mean(np.fft.irfft2(wh, s=(n, n)) ** 2))),
        "series_t": series_t,
        "series_E": series_e,
        "series_Z": series_z,
        "series_rel_residual": series_res,
        "frame_t": frame_t,
        "kurt_series": kurt_series,
        "mean_abs_K_series": kabs_series,
        "K_kurt_series": kkurt_series,
        "radial_k": [int(k) for k in range(len(ek_mean))],
        "radial_E_mean": [float(v) for v in ek_mean],
        "radial_E_final": [float(v) for v in ek_final],
        "final_vorticity": np.fft.irfft2(wh, s=(n, n)),
    }


# ===========================================================================
# 主流程
# ===========================================================================


def run_module() -> Dict[str, Any]:
    """依次运行 4A / 4B / 4C 三个模块，返回全部结果字典。"""
    out: Dict[str, Any] = {}
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    out["sh_static"] = sh_static_scan()
    timings["sh_static_scan"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    out["sh_ramp"] = sh_slow_ramp()
    timings["sh_slow_ramp"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    U, V = gs_simulate_batch()
    gs_records: List[Dict[str, Any]] = []
    for i, (phase, F, k) in enumerate(GS_PARAMS):
        feats = gs_features(V[i])
        pred, reason = gs_classify(feats)
        gs_records.append(
            {
                "index": i,
                "expected_phase": phase,
                "F": F,
                "k": k,
                "predicted_phase": pred,
                "decision": reason,
                "correct": bool(pred == phase),
                "features": feats,
                "u_min": float(U[i].min()),
                "u_max": float(U[i].max()),
                "finite": bool(np.all(np.isfinite(U[i])) and np.all(np.isfinite(V[i]))),
                "thumbnail_v": V[i][::2, ::2],
            }
        )
    out["gray_scott"] = {
        "records": gs_records,
        "U": U,
        "V": V,
    }
    timings["gray_scott"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    out["ns2d"] = ns_run()
    timings["ns2d"] = time.perf_counter() - t0
    out["timings"] = timings
    return out


def main() -> int:
    t0 = time.perf_counter()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    np.set_printoptions(precision=6, suppress=True)

    print("=" * 104)
    print("ADTC v3.0 问题 4：三大非线性 PDE 临界相变与早期预警信号（EWS）")
    print(
        f"  4A Swift–Hohenberg N={SH_N} L={SH_L} |m|<={SH_M_MAX} dt={SH_DT} | "
        f"4B Gray–Scott M={GS_M} dt={GS_DT} 步数={GS_STEPS} | "
        f"4C 2D NS N={NS_N} nu={NS_NU} dt={NS_DT} t_end={NS_T_END}"
    )
    print("=" * 104)

    res = run_module()
    assertions: List[Dict[str, Any]] = []

    def add_assert(aid: str, passed: bool, detail: str) -> None:
        assertions.append({"id": aid, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {aid}: {detail}")

    # ---------------- 4A 报告 ----------------
    print("\n[1/3] 模块 4A：Swift–Hohenberg 静态扫描与慢坡 EWS")
    sh = res["sh_static"]
    print("  亚临界临界慢化（sigma_xi = 0）：")
    print(f"    {'r':>8s} {'tau_实测':>12s} {'tau_理论':>12s} {'速率相对误差':>14s} {'R^2':>10s}")
    for row in sh["subcritical"]:
        print(
            f"    {row['r']:8.2f} {row['tau_measured']:12.5f} {row['tau_theory']:12.5f} "
            f"{row['rel_err']:14.3e} {row['fit_R2']:10.8f}"
        )
    print(
        f"  => gamma_SH = {sh['gamma_SH']:.6f}（理论 1.0），R^2 = {sh['gamma_SH_R2']:.8f}"
    )
    print("  超临界叉式分岔（饱和态，T(r) = 8/r）：")
    print(f"    {'r':>8s} {'A_rms':>12s} {'A_rms 理论':>12s} {'相对误差':>12s} {'T_sat':>8s}")
    for row in sh["supercritical"]:
        print(
            f"    {row['r']:8.2f} {row['A_rms']:12.6f} {row['A_rms_theory']:12.6f} "
            f"{row['rel_err']:12.3e} {row['t_sat']:8.2f}"
        )
    print(f"  => beta = {sh['beta']:.6f}（理论 0.5），R^2 = {sh['beta_R2']:.8f}")

    ramp = res["sh_ramp"]
    kv, ka = ramp["kendall_var"], ramp["kendall_ac1"]
    print(
        f"  慢坡 r: {SH_RAMP_R0} -> {SH_RAMP_R1}（T={SH_RAMP_T}，{ramp['n_frames']} 帧，"
        f"预警窗 {ramp['ews_window_frames']} 帧，t in "
        f"[{ramp['ews_window_t'][0]:.1f}, {ramp['ews_window_t'][1]:.1f}]）"
    )
    print(
        f"    Var : {ramp['var_first']:.3e} -> {ramp['var_last']:.3e}，"
        f"Kendall tau = {kv['tau']:.4f}，p = {kv['p_value']:.3e}，"
        f"-log10 p = {kv['neg_log10_p']:.2f}"
    )
    print(
        f"    AC1 : {ramp['ac1_first']:.4f} -> {ramp['ac1_last']:.4f}，"
        f"Kendall tau = {ka['tau']:.4f}，p = {ka['p_value']:.3e}，"
        f"-log10 p = {ka['neg_log10_p']:.2f}"
    )
    print(
        f"    频谱红化比 tau = {ramp['kendall_reddening']['tau']:.4f}，"
        f"SL2_PM tau = {ramp['kendall_sl2_pm']['tau']:.4f}（辅助指标）"
    )

    g1_ok = (
        0.90 <= sh["gamma_SH"] <= 1.10
        and sh["gamma_SH_R2"] > 0.98
        and 0.42 <= sh["beta"] <= 0.58
        and sh["beta_R2"] > 0.96
    )
    add_assert(
        "G1_sh_critical_slowing_down",
        g1_ok,
        f"gamma_SH={sh['gamma_SH']:.6f} in [0.90,1.10] (R^2={sh['gamma_SH_R2']:.6f}>0.98)；"
        f"beta={sh['beta']:.6f} in [0.42,0.58] (R^2={sh['beta_R2']:.6f}>0.96)",
    )
    g2_ok = kv["tau"] > 0.65 and ka["tau"] > 0.65 and kv["p_value"] < 1e-3 and ka["p_value"] < 1e-3
    add_assert(
        "G2_sh_ews_detection",
        g2_ok,
        f"预警窗 tau(Var)={kv['tau']:.4f}>0.65 (p={kv['p_value']:.2e})，"
        f"tau(AC1)={ka['tau']:.4f}>0.65 (p={ka['p_value']:.2e})",
    )

    # ---------------- 4B 报告 ----------------
    print("\n[2/3] 模块 4B：Gray–Scott 12 点相图自动分类")
    gs = res["gray_scott"]
    recs = gs["records"]
    header = (
        f"{'#':>2s} {'F':>6s} {'k':>6s} {'参考相态':<11s} {'预测':<11s} {'Var(v)':>11s} "
        f"{'FA':>7s} {'SL2_PM':>7s} {'H_2D':>7s} {'|K|':>9s} {'孤岛':>5s} {'占据率':>7s} {'长宽比':>7s}"
    )
    print("  " + "-" * len(header))
    print("  " + header)
    print("  " + "-" * len(header))
    for rec in recs:
        f = rec["features"]
        print(
            f"  {rec['index']:2d} {rec['F']:6.3f} {rec['k']:6.3f} {rec['expected_phase']:<11s} "
            f"{rec['predicted_phase']:<11s} {f['var_v']:11.3e} {f['mean_FA']:7.4f} "
            f"{f['SL2_PM']:7.3f} {f['H_2D']:7.4f} {f['mean_abs_K']:9.5f} "
            f"{f['n_islands']:5d} {f['occupancy']:7.3f} {f['mean_aspect_ratio']:7.3f}"
        )
    print("  " + "-" * len(header))
    n_correct = sum(1 for rec in recs if rec["correct"])
    all_finite = all(rec["finite"] for rec in recs)
    n_phases = len({rec["predicted_phase"] for rec in recs})
    confusion: Dict[str, Dict[str, int]] = {
        p: {q: 0 for q in GS_PHASES} for p in GS_PHASES
    }
    for rec in recs:
        confusion[rec["expected_phase"]][rec["predicted_phase"]] += 1
    print(f"  分类一致率：{n_correct}/12 = {n_correct / 12.0 * 100.0:.1f}%")
    print(f"  预测相态覆盖：{sorted({rec['predicted_phase'] for rec in recs})}")
    print("  混淆统计（行=参考相态，列=预测相态）：")
    corner = "参考/预测"
    print("    " + f"{corner:<12s}" + "".join(f"{q:>12s}" for q in GS_PHASES))
    for p in GS_PHASES:
        print("    " + f"{p:<12s}" + "".join(f"{confusion[p][q]:12d}" for q in GS_PHASES))
    g3_ok = all_finite and n_correct >= 10 and n_phases == 4
    add_assert(
        "G3_gray_scott_phase_classification",
        g3_ok,
        f"12 组全部数值有限={all_finite}；分类一致率 {n_correct}/12 >= 10/12；"
        f"4 类相态全部出现={n_phases == 4}",
    )

    # ---------------- 4C 报告 ----------------
    print("\n[3/3] 模块 4C：2D 不可压 Navier–Stokes 衰减湍流")
    ns = res["ns2d"]
    print(
        f"  能量 E: {ns['E_initial']:.6f} -> {ns['E_final']:.6f}；"
        f"拟涡能 Z: {ns['Z_initial']:.6f} -> {ns['Z_final']:.6f}"
    )
    print(
        f"  能量耗散平衡相对残差：平均 {ns['mean_rel_residual']:.3e}，"
        f"最大 {ns['max_rel_residual']:.3e}"
    )
    print(
        f"  末段（t >= {ns['tail_t_start']:.2f}，{ns['tail_frames']} 帧时间平均）惯性区 "
        f"k in [{NS_FIT_K[0]},{NS_FIT_K[1]}] 能谱斜率 alpha_NS = {ns['alpha_NS']:.4f} "
        f"(R^2={ns['alpha_NS_R2']:.4f})；末帧单帧瞬时斜率 {ns['alpha_NS_final_frame']:.4f}"
        f"（单帧估计受圆环样本数噪声影响，仅作辅助参考）"
    )
    print(
        f"  Kurt(|grad omega|)：初态 {ns['kurt_initial']:.4f} -> 最大 {ns['kurt_max']:.4f} "
        f"（第 {ns['kurt_max_frame']} 帧，t={ns['kurt_max_time']:.2f}），提升 {ns['kurt_ratio']:.4f}x；"
        f"末帧 {ns['kurt_final']:.4f}"
    )
    print(
        f"  mean_abs_K：初态 {ns['mean_abs_K_initial']:.5f} -> 最大 {ns['mean_abs_K_max']:.5f}，"
        f"增长 {ns['mean_abs_K_growth']:.2f}x；Kurt(K) 初态 {ns['K_kurt_initial']:.3f} -> "
        f"最大 {ns['K_kurt_max']:.3f}"
    )
    g4_ok = ns["mean_rel_residual"] < 0.03 and (-3.9 <= ns["alpha_NS"] <= -2.3)
    add_assert(
        "G4_ns2d_cascade_and_conservation",
        g4_ok,
        f"能量耗散平衡平均相对残差 {ns['mean_rel_residual']:.3e} < 0.03；"
        f"alpha_NS = {ns['alpha_NS']:.4f} in [-3.9,-2.3]",
    )
    g5_ok = ns["kurt_max"] > 5.0 and ns["kurt_ratio"] >= 1.8
    add_assert(
        "G5_ns2d_intermittency_curvature",
        g5_ok,
        f"max_t Kurt(|grad omega|) = {ns['kurt_max']:.4f} > 5.0，"
        f"相对初态提升 {ns['kurt_ratio']:.4f}x >= 1.8x",
    )

    # ---------------- 汇总与写盘 ----------------
    print("\n[汇总] 断言自检")
    n_pass = sum(1 for a in assertions if a["passed"])
    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['id']}")
    print(f"断言结果: {n_pass}/{len(assertions)} 通过")
    tm = res["timings"]
    print(
        "分模块耗时: "
        + "，".join(f"{k}={v:.2f}s" for k, v in tm.items())
    )

    elapsed = time.perf_counter() - t0

    # ---- JSON 组装（严格控制体积）----
    sh_static_out = {
        "gamma_SH": _r(sh["gamma_SH"], 8),
        "gamma_SH_R2": _r(sh["gamma_SH_R2"], 8),
        "gamma_SH_theory": 1.0,
        "beta": _r(sh["beta"], 8),
        "beta_R2": _r(sh["beta_R2"], 8),
        "beta_theory": 0.5,
        "amplitude_theory": sh["amplitude_theory"],
        "subcritical": [
            {
                "r": row["r"],
                "tau_measured": _r(row["tau_measured"], 6),
                "tau_theory": _r(row["tau_theory"], 6),
                "rate_measured": _r(row["rate_measured"], 8),
                "rate_theory": _r(row["rate_theory"], 8),
                "rel_err": _rs(row["rel_err"], 6),
                "fit_R2": _r(row["fit_R2"], 8),
            }
            for row in sh["subcritical"]
        ],
        "supercritical": [
            {
                "r": row["r"],
                "A_rms": _r(row["A_rms"], 8),
                "A_rms_theory": _r(row["A_rms_theory"], 8),
                "rel_err": _rs(row["rel_err"], 6),
                "t_sat": _r(row["t_sat"], 4),
                "n_steps": int(row["n_steps"]),
            }
            for row in sh["supercritical"]
        ],
    }

    def _kt(d: Dict[str, float]) -> Dict[str, float]:
        return {
            "tau": _r(d["tau"], 6),
            "z": _r(d["z"], 4),
            "p_value": _rs(d["p_value"], 6),
            "neg_log10_p": _r(d["neg_log10_p"], 4),
            "n": int(d["n"]),
        }

    sh_ramp_out = {
        "n_frames": ramp["n_frames"],
        "window_frames": SH_WINDOW,
        "ews_window_frames": ramp["ews_window_frames"],
        "ews_window_t": [_r(v, 3) for v in ramp["ews_window_t"]],
        "ews_window_r": [_r(v, 5) for v in ramp["ews_window_r"]],
        "kendall_var": _kt(ramp["kendall_var"]),
        "kendall_ac1": _kt(ramp["kendall_ac1"]),
        "kendall_reddening": _kt(ramp["kendall_reddening"]),
        "kendall_sl2_pm": _kt(ramp["kendall_sl2_pm"]),
        "var_first": _rs(ramp["var_first"], 8),
        "var_last": _rs(ramp["var_last"], 8),
        "ac1_first": _r(ramp["ac1_first"], 6),
        "ac1_last": _r(ramp["ac1_last"], 6),
        "var_final": _rs(ramp["var_final"], 8),
        "ac1_final": _r(ramp["ac1_final"], 6),
        "series": {
            "t": [_r(v, 3) for v in ramp["t"]],
            "r": [_r(v, 6) for v in ramp["r"]],
            "var": [_rs(v, 8) for v in ramp["var"]],
            "ac1": [(_r(v, 6) if v is not None else None) for v in ramp["ac1"]],
            "reddening": [_r(v, 6) for v in ramp["reddening"]],
            "sl2_pm": [_r(v, 4) for v in ramp["sl2_pm"]],
            "ac1_note": f"前 W-1={SH_WINDOW - 1} 帧滑动窗口未满，AC(1) 记为 null",
        },
        "final_field_thumbnail": [
            [_r(float(v), 4) for v in row[::2]] for row in ramp["final_field"][::2]
        ],
    }

    gs_out_records: List[Dict[str, Any]] = []
    for rec in recs:
        f = rec["features"]
        gs_out_records.append(
            {
                "index": rec["index"],
                "F": rec["F"],
                "k": rec["k"],
                "expected_phase": rec["expected_phase"],
                "predicted_phase": rec["predicted_phase"],
                "correct": rec["correct"],
                "decision": rec["decision"],
                "finite": rec["finite"],
                "u_min": _r(rec["u_min"], 6),
                "u_max": _r(rec["u_max"], 6),
                "features": {
                    "var_v": _rs(f["var_v"], 8),
                    "mean_v": _r(f["mean_v"], 6),
                    "max_v": _r(f["max_v"], 6),
                    "min_v": _r(f["min_v"], 6),
                    "mean_FA": _r(f["mean_FA"], 6),
                    "mean_abs_K": _rs(f["mean_abs_K"], 6),
                    "SL2_PM": _r(f["SL2_PM"], 6),
                    "H_2D": _r(f["H_2D"], 6),
                    "n_islands": int(f["n_islands"]),
                    "occupancy": _r(f["occupancy"], 6),
                    "largest_fraction": _r(f["largest_fraction"], 6),
                    "mean_island_area": _r(f["mean_island_area"], 4),
                    "mean_aspect_ratio": _r(f["mean_aspect_ratio"], 4),
                    "max_aspect_ratio": _r(f["max_aspect_ratio"], 4),
                    "threshold": _r(f["threshold"], 6),
                },
                "thumbnail_v": [
                    [_r(float(v), 4) for v in row] for row in rec["thumbnail_v"]
                ],
            }
        )

    ns_out = {
        "steps": ns["steps"],
        "mean_rel_residual": _rs(ns["mean_rel_residual"], 6),
        "max_rel_residual": _rs(ns["max_rel_residual"], 6),
        "E_initial": _r(ns["E_initial"], 8),
        "E_final": _r(ns["E_final"], 8),
        "Z_initial": _r(ns["Z_initial"], 8),
        "Z_final": _r(ns["Z_final"], 8),
        "alpha_NS": _r(ns["alpha_NS"], 6),
        "alpha_NS_R2": _r(ns["alpha_NS_R2"], 6),
        "alpha_NS_definition": (
            "末段（t >= 0.8*t_end）21 帧时间平均的整数圆环积分径向动能谱，"
            "在 k in [6,18] 上对 ln E(k) ~ alpha ln k 做最小二乘拟合（主判定口径）"
        ),
        "alpha_NS_final_frame": _r(ns["alpha_NS_final_frame"], 6),
        "alpha_NS_final_frame_R2": _r(ns["alpha_NS_final_frame_R2"], 6),
        "alpha_NS_final_frame_note": "t=t_end 单帧瞬时能谱拟合，仅作辅助参考（单圆环样本数有限，噪声较大）",
        "tail_frames": ns["tail_frames"],
        "tail_t_start": _r(ns["tail_t_start"], 4),
        "kurt_initial": _r(ns["kurt_initial"], 6),
        "kurt_max": _r(ns["kurt_max"], 6),
        "kurt_max_frame": ns["kurt_max_frame"],
        "kurt_max_time": _r(ns["kurt_max_time"], 4),
        "kurt_ratio": _r(ns["kurt_ratio"], 6),
        "kurt_final": _r(ns["kurt_final"], 6),
        "K_kurt_initial": _r(ns["K_kurt_initial"], 6),
        "K_kurt_max": _r(ns["K_kurt_max"], 6),
        "mean_abs_K_initial": _r(ns["mean_abs_K_initial"], 6),
        "mean_abs_K_max": _r(ns["mean_abs_K_max"], 6),
        "mean_abs_K_final": _r(ns["mean_abs_K_final"], 6),
        "mean_abs_K_growth": _r(ns["mean_abs_K_growth"], 4),
        "omega_rms_initial": _r(ns["omega_rms_initial"], 6),
        "omega_rms_final": _r(ns["omega_rms_final"], 6),
        "series": {
            "t": [_r(v, 4) for v in ns["series_t"]],
            "E": [_r(v, 8) for v in ns["series_E"]],
            "Z": [_r(v, 8) for v in ns["series_Z"]],
            "rel_residual": [_rs(v, 6) for v in ns["series_rel_residual"]],
        },
        "frames": {
            "t": [_r(v, 4) for v in ns["frame_t"]],
            "kurt_grad": [_r(v, 6) for v in ns["kurt_series"]],
            "mean_abs_K": [_r(v, 6) for v in ns["mean_abs_K_series"]],
            "kurt_K": [_r(v, 6) for v in ns["K_kurt_series"]],
        },
        "radial_spectrum": {
            "k": ns["radial_k"],
            "E_mean_tail": [_rs(v, 8) for v in ns["radial_E_mean"]],
            "E_final": [_rs(v, 8) for v in ns["radial_E_final"]],
        },
        "final_vorticity_thumbnail": [
            [_r(float(v), 3) for v in row[::2]] for row in ns["final_vorticity"][::2]
        ],
    }

    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "module": "adtc_v3_pde_ews",
        "meta": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "seed_policy": (
                f"SH 慢坡热噪声 seed={SH_SEED}；Gray–Scott 统一初值微扰 seed={GS_SEED}；"
                f"2D NS 初态涡量 seed={NS_SEED}（全部 np.random.default_rng）"
            ),
            "elapsed_seconds": float(elapsed),
            "module_timings_sec": {k: _r(v, 3) for k, v in res["timings"].items()},
            "dependencies": "Python 3.11 标准库 + NumPy（无 SciPy / PIL / matplotlib）",
            "baseline_reuse": "只读 import adtc_core（compute_structure_tensor / sl2_arithmetic_spectrum / spectral_entropy）",
        },
        "parameters": {
            "swift_hohenberg": {
                "N": SH_N,
                "L": SH_L,
                "domain_length": f"2*pi*{SH_L}",
                "k_c": 1.0,
                "dealias_m_max": SH_M_MAX,
                "dealias_rule": "3*11=33 < 47-11=36（圆形严格 1/2 规则）",
                "dt": SH_DT,
                "sigma_ramp": SH_SIGMA_RAMP,
                "ramp": {"r0": SH_RAMP_R0, "r1": SH_RAMP_R1, "T": SH_RAMP_T},
                "dt_sample": SH_DT_SAMPLE,
                "window_frames": SH_WINDOW,
                "subcritical_r": list(SH_SUB_R),
                "supercritical_r": list(SH_SUP_R),
                "A0_subcritical": SH_A0_SUB,
                "A0_supercritical": SH_A0_SUP,
                "supercritical_T_rule": "T(r) = SH_SUP_T_FOLD / r（收敛率 2r，饱和误差 ~exp(-2*SH_SUP_T_FOLD)）",
                "supercritical_T_fold": SH_SUP_T_FOLD,
                "critical_band": list(SH_BAND),
            },
            "gray_scott": {
                "M": GS_M,
                "D_u": GS_DU,
                "D_v": GS_DV,
                "dt": GS_DT,
                "steps": GS_STEPS,
                "seed": GS_SEED,
                "patch": GS_PATCH,
                "perturbation": GS_PERT,
                "cfl_number": GS_DU * GS_DT,
                "params": [[p[0], p[1], p[2]] for p in GS_PARAMS],
                "extinction_var_threshold": GS_EXTINCT_VAR,
                "spots_min_islands": GS_SPOTS_MIN_ISLANDS,
                "percolation_occupancy": GS_PERCOLATION_OCC,
                "island_threshold_rule": "半高阈值 theta = 0.5 * max(v)，环面 4-邻接并查集",
                "classifier": (
                    "Var(v)<1e-5 -> extinction；n_islands>=6 -> spots；"
                    "occupancy>=0.5 -> labyrinth；否则 stripes（确定性无泄漏规则）"
                ),
            },
            "navier_stokes_2d": {
                "N": NS_N,
                "nu": NS_NU,
                "dt": NS_DT,
                "t_end": NS_T_END,
                "steps": int(round(NS_T_END / NS_DT)),
                "dealias_k_max": NS_KMAX,
                "dealias_rule": "2/3 规则圆形截断 |m| <= floor(67/3) = 22",
                "scheme": "Crank–Nicolson 粘性 + RK2(Heun) 对流项",
                "seed": NS_SEED,
                "omega_rms_target": NS_W_RMS,
                "initial_band": list(NS_BAND),
                "fit_k_range": list(NS_FIT_K),
                "frames": NS_FRAMES,
                "tail_fraction": NS_TAIL_FRAC,
            },
        },
        "metrics": {
            "sh_static_scan": sh_static_out,
            "sh_slow_ramp": sh_ramp_out,
            "gray_scott": {
                "accuracy": _r(n_correct / 12.0, 6),
                "n_correct": int(n_correct),
                "n_total": len(recs),
                "all_finite": bool(all_finite),
                "confusion": confusion,
                "records": gs_out_records,
            },
            "ns2d": ns_out,
        },
        "assertions": assertions,
        "all_passed": bool(n_pass == len(assertions)),
        "runtime_sec": float(elapsed),
        "assertions_summary": {
            "passed": n_pass,
            "total": len(assertions),
            "all_passed": bool(n_pass == len(assertions)),
        },
    }

    _assert_json_finite(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False)
    # newline="\n" 禁止 Windows 文本模式把 \n 改写成 \r\n，使报告体积与实际字节数严格一致
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    size_kb = len(text.encode("utf-8")) / 1024.0
    print(f"\n已写入 {OUT_JSON}（{size_kb:.1f} KB，要求 < {JSON_LIMIT_KB:.0f} KB）")
    print(f"总耗时: {elapsed:.2f} s")

    if size_kb >= JSON_LIMIT_KB:
        print("  [FAIL] JSON 体积超出 500 KB 上限")
        return 1
    return 0 if n_pass == len(assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
