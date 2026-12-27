# -*- coding: utf-8 -*-
"""ADTC v2 复杂度与多素数塔实验（纯 Python 3.11 标准库 + NumPy）。

本模块在 v1.0 基础算子（``adtc_core`` / ``run_benchmarks``）之上新增两项内容：

1. **核心新算子**
   * :func:`spectral_entropy_2d` —— 去直流、剔除 ``(0,0)`` 模态后的归一化二维功率谱
     香农熵 :math:`\\mathcal{H}_{\\text{2D}}\\in[0,1]`；
   * :func:`run_adpc_v2` —— 复刻 ``adtc_core.run_tensor_diffusion`` 的各向异性扩散步，
     额外逐步记录 :math:`\\mathcal{H}_{\\text{2D}}(t)` 与 **LMC 门控**
     :math:`g(t)=4\\mathcal{H}_{\\text{2D}}(1-\\mathcal{H}_{\\text{2D}})`，
     用 ``np.trapezoid`` 同时给出 ``ADPC_v1`` 与
     ``ADPC_v2 = mean_integral(mean_FA * energy_surv * K_norm * g)``；
   * :func:`exact_B_D4` / :func:`exact_B_mirror_x` —— 白噪声对称性破缺度的精确
     Burnside 闭式。

2. **两大实测实验**
   * 实验 1：ADPC-v2 反例消除基准（``p=23``，11 类对象，含新增的
     ``single_sine_wave`` / ``dual_sine_grid`` 两个周期正弦反例）；
   * 实验 2：多素数塔 :math:`p\\in\\{11,23,37,53,71\\}` 的跨尺度数论与混沌标度扫描
     （7 类对象 + 每个尺度 15 次独立白噪声标定）。

运行方式::

    python adtc_v2_complexity.py

产出 ``prime_tower_results.json``（零 NaN/Inf）与 7 条自动断言 B1..B7；
全部通过时退出码为 0，否则为 1。

依赖：仅 Python 3.11 标准库 + NumPy（不引入 SciPy / PIL 等未安装库）。
"""

from __future__ import annotations

import json
import math
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# 5041 位 π（p=71 时 p^2=5041 位十进制数字）会触发 Python 3.11 默认的
# int_max_str_digits=4300 限制，必须在任何大整数字符串转换之前放宽。
sys.set_int_max_str_digits(10000)

import adtc_core as core  # noqa: E402
import run_benchmarks as rb  # noqa: E402
from adtc_core import sl2_arithmetic_spectrum, symmetry_breaking_d4  # noqa: E402

__all__ = [
    "spectral_entropy_2d",
    "lmc_gate",
    "run_adpc_v2",
    "exact_B_D4",
    "exact_B_mirror_x",
]

# ---------------------------------------------------------------------------
# 全局口径（与 v1.0 run_benchmarks 保持一致）
# ---------------------------------------------------------------------------

P: int = 23                       # 实验 1 的素数网格尺寸
VMAX: float = 76.5                # 统一值域上界
STEPS: int = 35                   # 扩散步数
DT: float = 0.12                  # 时间步长
K_HALF: float = 1.0               # 曲率归一化半饱和常数
N_WHITE_RUNS: int = 15            # 多素数塔每个尺度的白噪声重复次数
TOWER_PRIMES: Tuple[int, ...] = (11, 23, 37, 53, 71)
OUT_JSON = "prime_tower_results.json"


# ---------------------------------------------------------------------------
# 核心新算子
# ---------------------------------------------------------------------------


def spectral_entropy_2d(H: np.ndarray, eps: float = 1e-12) -> float:
    """去直流并剔除 ``(0,0)`` 模态后的归一化二维功率谱香农熵。

    计算流程

    .. math::
        u = H - \\overline{H},\\quad F = \\operatorname{fft2}(u),\\quad
        P = |F|^2,\\quad P_{0,0} \\leftarrow 0,

    再对剩余的 :math:`M = N-1` 个非直流模态做归一化 :math:`p_k = P_k/\\sum_j P_j`，
    香农熵按 :math:`\\log M` 归一：

    .. math::
        \\mathcal{H}_{\\text{2D}} = \\frac{-\\sum_k p_k \\log p_k}{\\log(N-1)}
        \\in [0, 1].

    * 纯常值场（去直流后全零）返回 ``0.0``；
    * 单一正弦（能量集中在 2 个共轭模态）时 :math:`\\mathcal{H}_{\\text{2D}}=\\log 2/\\log(N-1)`，
      显著低于 1；
    * i.i.d. 白噪声的能量均匀铺满全部模态，经验熵略高于 :math:`\\log(N-1)`（Dirichlet(1) 的
      有限样本涨落），此时截断到上界 ``1.0``。

    该量与 :func:`adtc_core.spectral_entropy` 的差别在于显式剔除直流分量并以非直流模态数
    归一，因此对"叠加在常数背景上的周期条纹"这类反例具有更强的分辨力。
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"spectral_entropy_2d 仅支持二维场，收到形状 {H.shape}")
    u = H - float(H.mean())
    F = np.fft.fft2(u)
    Pw = np.abs(F) ** 2
    Pw[0, 0] = 0.0
    total = float(Pw.sum())
    if not math.isfinite(total) or total < eps:
        return 0.0
    p = Pw.ravel() / total
    mask = p > 0.0
    ent = -float(np.sum(p[mask] * np.log(p[mask])))
    n_modes = int(H.size) - 1
    if n_modes <= 1:
        return 0.0
    val = ent / math.log(float(n_modes))
    if not math.isfinite(val):
        return 0.0
    return float(min(1.0, max(0.0, val)))


def lmc_gate(h2d: float) -> float:
    """LMC 门控 :math:`g = 4h(1-h)`，:math:`h=\\mathcal{H}_{\\text{2D}}\\in[0,1]`。

    该门控在 :math:`h=1/2` 处取最大值 1，在两端（纯条纹 / 纯噪声）趋于 0，
    因此同时抑制"过度规则"与"过度随机"两类伪结构。
    """
    h = float(h2d)
    return float(4.0 * h * (1.0 - h))


def run_adpc_v2(
    H: np.ndarray,
    steps: int = STEPS,
    dt: float = DT,
    alpha: float = 0.04,
    kappa: float | None = None,
    gamma: float | None = None,
    sigma: float = 1.0,
    k_half: float = K_HALF,
    eps: float = 1e-9,
) -> Dict[str, Any]:
    """复刻 ``adtc_core.run_tensor_diffusion`` 的扩散步，并输出 ADPC_v1 / ADPC_v2。

    扩散格式、自适应 ``kappa/gamma``、每步记录口径与 v1.0 完全一致（同一套
    ``_structure_tensor_parts`` / ``_coherence_weights`` 私有算子），唯一新增的是逐步
    计算 :math:`\\mathcal{H}_{\\text{2D}}(t)` 与 LMC 门控 :math:`g(t)`，并给出

    .. math::
        \\mathrm{ADPC}_{v1} = \\overline{\\mathrm{mean\\_FA}\\cdot E(t)\\cdot K_{\\text{norm}}},

    .. math::
        \\mathrm{ADPC}_{v2} = \\overline{\\mathrm{mean\\_FA}\\cdot E(t)\\cdot K_{\\text{norm}}
        \\cdot 4\\mathcal{H}_{\\text{2D}}(1-\\mathcal{H}_{\\text{2D}})},

    其中上划线表示对时间做 ``np.trapezoid`` 梯形积分后再除以时间跨度（即时间平均）。

    返回
    ----
    dict
        含 ``ADPC_v1``、``ADPC_v2``、``H_2D_0``、``lmc_gate_0``、``mean_H_2D``、
        ``mean_lmc_gate``、``mean_FA0``、``E_fin`` 以及逐步 ``trajectory`` 等。
    """
    H0 = np.asarray(H, dtype=np.float64)
    if H0.ndim != 2:
        raise ValueError(f"run_adpc_v2 仅支持二维标量场，收到形状 {H0.shape}")
    if dt <= 0.0 or steps < 0:
        raise ValueError("dt 必须为正、steps 必须非负")

    Hc = H0.copy()
    var0 = float(np.var(H0))

    # --- 初始结构张量与自适应尺度（与 v1.0 相同口径） ---
    st0, _, _, _ = core._structure_tensor_parts(H0, sigma=sigma, eps=eps)
    lambda1_0 = st0["lambda1"]
    if kappa is None:
        kappa_val = float(max(1.0, float(np.percentile(lambda1_0, 75.0))))
    else:
        kappa_val = float(kappa)
    kappa_val = max(kappa_val, 1e-9)
    if gamma is None:
        gamma_val = float(max(0.5, 0.5 * kappa_val))
    else:
        gamma_val = float(gamma)
    gamma_val = max(gamma_val, 1e-9)

    trajectory: List[Dict[str, float]] = []
    series_v1: List[float] = []
    series_v2: List[float] = []
    all_finite = True

    def _record(t: float, state: np.ndarray, st: Dict[str, Any]) -> None:
        nonlocal all_finite
        energy = float(np.var(state) / var0) if var0 > 1e-12 else 1.0
        mk = float(st["mean_abs_K"])
        k_norm = float(mk / (mk + k_half)) if mk > 0.0 else 0.0
        k_norm = float(min(1.0, max(0.0, k_norm)))
        mfa = float(st["mean_FA"])
        h2d = spectral_entropy_2d(state)
        gate = lmc_gate(h2d)
        point = {
            "t": float(t),
            "energy_surv": energy,
            "mean_FA": mfa,
            "mean_abs_K": mk,
            "K_norm": k_norm,
            "spec_entropy": float(core.spectral_entropy(state)),
            "H_2D": h2d,
            "lmc_gate": gate,
        }
        if not all(math.isfinite(v) for v in point.values()):
            all_finite = False
        trajectory.append(point)
        base = mfa * energy * k_norm
        series_v1.append(float(base))
        series_v2.append(float(base * gate))

    def _step_flux(
        state: np.ndarray, st: Dict[str, Any], Hx: np.ndarray, Hy: np.ndarray
    ) -> np.ndarray:
        """周期中心差分下的 ``div(D grad H)``（与 v1.0 完全一致）。"""
        c1, c2 = core._coherence_weights(
            st["lambda1"], st["lambda2"], alpha=alpha, kappa=kappa_val, gamma=gamma_val
        )
        vx = st["v1x"]
        vy = st["v1y"]
        Dxx = c1 * vx * vx + c2 * vy * vy
        Dxy = c1 * vx * vy - c2 * vy * vx
        Dyy = c1 * vy * vy + c2 * vx * vx
        fx = Dxx * Hx + Dxy * Hy
        fy = Dxy * Hx + Dyy * Hy
        div = (np.roll(fx, -1, axis=1) - np.roll(fx, 1, axis=1)) * 0.5 + (
            np.roll(fy, -1, axis=0) - np.roll(fy, 1, axis=0)
        ) * 0.5
        return div

    # --- 时间推进 ---
    st_cur = st0
    for i in range(int(steps)):
        _record(i * dt, Hc, st_cur)
        st_op, _, Hx, Hy = core._structure_tensor_parts(Hc, sigma=sigma, eps=eps)
        div = _step_flux(Hc, st_op, Hx, Hy)
        Hc = Hc + dt * div
        if not np.all(np.isfinite(Hc)):
            all_finite = False
            raise FloatingPointError(f"扩散在第 {i} 步出现 NaN/Inf")
        st_cur, _, _, _ = core._structure_tensor_parts(Hc, sigma=sigma, eps=eps)

    _record(float(steps) * dt, Hc, st_cur)

    # --- ADPC：梯形积分的时间平均 ---
    t_arr = np.asarray([pt["t"] for pt in trajectory], dtype=np.float64)
    s1 = np.asarray(series_v1, dtype=np.float64)
    s2 = np.asarray(series_v2, dtype=np.float64)
    h2d_arr = np.asarray([pt["H_2D"] for pt in trajectory], dtype=np.float64)
    gate_arr = np.asarray([pt["lmc_gate"] for pt in trajectory], dtype=np.float64)

    if t_arr.size >= 2 and float(t_arr[-1] - t_arr[0]) > 0.0:
        span = float(t_arr[-1] - t_arr[0])
        adpc_v1 = float(np.trapezoid(s1, t_arr) / span)
        adpc_v2 = float(np.trapezoid(s2, t_arr) / span)
        mean_h2d = float(np.trapezoid(h2d_arr, t_arr) / span)
        mean_gate = float(np.trapezoid(gate_arr, t_arr) / span)
    else:
        adpc_v1 = float(np.mean(s1))
        adpc_v2 = float(np.mean(s2))
        mean_h2d = float(np.mean(h2d_arr))
        mean_gate = float(np.mean(gate_arr))

    energies = [pt["energy_surv"] for pt in trajectory]
    monotone = all(
        energies[i + 1] <= energies[i] * (1.0 + 1e-9) + 1e-12
        for i in range(len(energies) - 1)
    )

    return {
        "trajectory": trajectory,
        "adpc_v1_series": [float(v) for v in series_v1],
        "adpc_v2_series": [float(v) for v in series_v2],
        "ADPC_v1": adpc_v1,
        "ADPC_v2": adpc_v2,
        "H_2D_0": float(trajectory[0]["H_2D"]),
        "lmc_gate_0": float(trajectory[0]["lmc_gate"]),
        "mean_H_2D": mean_h2d,
        "mean_lmc_gate": mean_gate,
        "mean_FA0": float(trajectory[0]["mean_FA"]),
        "E_fin": float(energies[-1]),
        "K_norm_0": float(trajectory[0]["K_norm"]),
        "H_2D_fin": float(trajectory[-1]["H_2D"]),
        "lmc_gate_fin": float(trajectory[-1]["lmc_gate"]),
        "steps": int(steps),
        "dt": float(dt),
        "alpha": float(alpha),
        "sigma": float(sigma),
        "k_half": float(k_half),
        "kappa": kappa_val,
        "gamma": gamma_val,
        "initial_var": var0,
        "max_energy_surv": float(max(energies)),
        "energy_monotone": bool(monotone),
        "all_finite": bool(all_finite),
    }


def exact_B_D4(p: int) -> float:
    """白噪声 :math:`D_4` 对称性破缺度的精确 Burnside 闭式。

    对奇素数 :math:`p` 的 :math:`p\\times p` 环面，:math:`D_4`（8 元）的轨道数为
    :math:`r=(p^2+4p+3)/8`（恒等 :math:`p^2`、三个旋转各固定 1 点、四条反射各固定
    :math:`p` 点）。去直流后自由度为 :math:`p^2-1`、不变子空间维数为 :math:`r-1`，故

    .. math:: \\mathbb{E}[\\mathcal{B}_{D_4}] = 1 - \\frac{r-1}{p^2-1} = \\frac{7p+3}{8(p+1)}.
    """
    p = int(p)
    return float((7.0 * p + 3.0) / (8.0 * (p + 1.0)))


def exact_B_mirror_x(p: int) -> float:
    """白噪声左右镜像群 :math:`\\{e,\\sigma_x\\}` 破缺度的精确 Burnside 闭式。

    :math:`\\sigma_x` 固定中心列 :math:`p` 个格点，轨道数 :math:`r=(p^2+p)/2`，
    故 :math:`\\mathbb{E}[\\mathcal{B}_{\\text{mirror}}] = 1-(r-1)/(p^2-1) = p/(2(p+1))`。
    """
    p = int(p)
    return float(p / (2.0 * (p + 1.0)))


# ---------------------------------------------------------------------------
# 场生成器（实验 1 复用 v1.0 的 9 类；实验 2 按尺度 p 参数化）
# ---------------------------------------------------------------------------


def gen_single_sine_wave(p: int = P) -> np.ndarray:
    """新增反例 1：单一对角正弦 ``38.25 + 38*sin(2*pi*(r+c)/p)``（严格环面周期）。"""
    rr, cc = np.mgrid[0:p, 0:p].astype(np.float64)
    return 38.25 + 38.0 * np.sin(2.0 * math.pi * (rr + cc) / p)


def gen_dual_sine_grid(p: int = P) -> np.ndarray:
    """新增反例 2：双向正弦网格 ``38.25 + 19*sin(4*pi*r/p) + 19*sin(4*pi*c/p)``。"""
    rr, cc = np.mgrid[0:p, 0:p].astype(np.float64)
    return (
        38.25
        + 19.0 * np.sin(2.0 * math.pi * 2.0 * rr / p)
        + 19.0 * np.sin(2.0 * math.pi * 2.0 * cc / p)
    )


def gen_white_noise_p(p: int, seed: int) -> np.ndarray:
    """尺度 ``p`` 的独立均匀白噪声（值域 ``[0, VMAX]``）。"""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, VMAX, size=(p, p))


def gen_pi_digits_p(p: int) -> np.ndarray:
    """尺度 ``p`` 的圆周率前 ``p*p`` 位十进制数字，映射 ``d -> d*VMAX/9``。"""
    digits = rb.pi_digits(p * p)
    if len(digits) != p * p:
        raise RuntimeError(f"π 数字位数异常：{len(digits)} != {p * p}")
    vals = np.array([int(ch) for ch in digits], dtype=np.float64)
    return vals.reshape(p, p) * (VMAX / 9.0)


def gen_ulam_prime_spiral_p(p: int) -> np.ndarray:
    """尺度 ``p`` 的质数乌拉姆螺旋：质数取 ``VMAX``，合数取 ``0``。"""
    idx = rb.spiral_indices(p)
    flags = rb.prime_flags(p * p)
    return np.where(flags[idx], VMAX, 0.0).astype(np.float64)


def gen_mobius_mu_p(p: int) -> np.ndarray:
    """尺度 ``p`` 的莫比乌斯函数螺旋排布：``-1,0,1 -> 0, 38.25, VMAX``。"""
    idx = rb.spiral_indices(p)
    mu = rb.mobius_sieve(p * p)
    lut = np.array([0.0, 38.25, VMAX], dtype=np.float64)
    return lut[np.asarray(mu[idx], dtype=np.int64) + 1]


def gen_rule_ca_p(rule: int, p: int) -> np.ndarray:
    """尺度 ``p`` 的 Wolfram 元胞自动机时空矩阵（``p`` 行 × ``p`` 列）。"""
    seed = np.zeros(p, dtype=np.uint8)
    if rule == 110:
        seed[p - 1] = 1          # Rule 110：最右端单点种子（经典右锚定背景）
    else:
        seed[p // 2] = 1         # Rule 30：中心单点种子
    rows = rb.rule_ca(rule, p, p, seed)
    return rows.astype(np.float64) * VMAX


def gen_sha256_prng_p(p: int) -> np.ndarray:
    """尺度 ``p`` 的 SHA-256 链式伪随机字节流，映射 ``b -> b*VMAX/255``。"""
    data = np.frombuffer(rb.sha256_stream(p * p), dtype=np.uint8).astype(np.float64)
    return data.reshape(p, p) * (VMAX / 255.0)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _round6(x: float) -> float:
    """四舍五入到 6 位小数（仅用于 JSON 体积控制）。"""
    return float(round(float(x), 6))


def _mean(seq: Sequence[float]) -> float:
    return float(np.mean(np.asarray(seq, dtype=np.float64)))


def _std(seq: Sequence[float]) -> float:
    return float(np.std(np.asarray(seq, dtype=np.float64)))


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    """递归检查对象内部是否含有 NaN / Inf（防止写出非法 JSON）。"""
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


def _compact_trajectory(traj: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """把逐步轨迹压缩为可 JSON 序列化的精简形式（保留 v2 新增的两个量）。"""
    keys = ("t", "energy_surv", "mean_FA", "K_norm", "H_2D", "lmc_gate")
    return [{k: _round6(pt[k]) for k in keys} for pt in traj]


# ---------------------------------------------------------------------------
# 实验 1：ADPC-v2 反例消除基准（p = 23，11 类对象）
# ---------------------------------------------------------------------------


def experiment_1() -> Dict[str, Any]:
    """对 11 类 23x23 对象计算 v1/v2 指标并返回结果字典。"""
    fields: Dict[str, np.ndarray] = {
        "random_white_noise": rb.gen_random_white_noise(seed=0),
        "pi_digits": rb.gen_pi_digits(),
        "ulam_prime_spiral": rb.gen_ulam_prime_spiral(),
        "mobius_mu": rb.gen_mobius_mu(),
        "rule30_ca": rb.gen_rule30_ca(),
        "rule110_ca": rb.gen_rule110_ca(),
        "sha256_prng": rb.gen_sha256_prng(),
        "structured_scene": rb.gen_structured_scene(),
        "shock_vortex_field": rb.gen_shock_vortex_field(),
        "single_sine_wave": gen_single_sine_wave(P),
        "dual_sine_grid": gen_dual_sine_grid(P),
    }

    objects: Dict[str, Any] = {}
    replication_dev: List[float] = []
    for name, H in fields.items():
        if H.shape != (P, P):
            raise RuntimeError(f"{name} 形状异常: {H.shape}")
        if not np.all(np.isfinite(H)):
            raise RuntimeError(f"{name} 含非有限值")

        diff = run_adpc_v2(H, steps=STEPS, dt=DT, sigma=1.0, k_half=K_HALF)
        sl2 = sl2_arithmetic_spectrum(H)
        sym = symmetry_breaking_d4(H)

        # 复刻保真度自检：与 v1.0 原生 run_tensor_diffusion 的 ADPC 对比
        ref = core.run_tensor_diffusion(H, steps=STEPS, dt=DT, sigma=1.0, k_half=K_HALF)
        replication_dev.append(abs(float(ref["ADPC"]) - float(diff["ADPC_v1"])))

        metrics = {
            "ADPC_v1": float(diff["ADPC_v1"]),
            "ADPC_v2": float(diff["ADPC_v2"]),
            "H_2D_0": float(diff["H_2D_0"]),
            "lmc_gate_0": float(diff["lmc_gate_0"]),
            "mean_H_2D": float(diff["mean_H_2D"]),
            "mean_lmc_gate": float(diff["mean_lmc_gate"]),
            "mean_FA0": float(diff["mean_FA0"]),
            "E_fin": float(diff["E_fin"]),
            "SL2_PM": float(sl2["peak_to_mean"]),
            "B_D4": float(sym["B_D4"]),
        }
        objects[name] = {
            "name": name,
            "shape": [int(H.shape[0]), int(H.shape[1])],
            "value_range": [float(H.min()), float(H.max())],
            "variance": float(np.var(H)),
            "metrics": metrics,
            "v2_over_v1": float(
                metrics["ADPC_v2"] / metrics["ADPC_v1"]
                if abs(metrics["ADPC_v1"]) > 1e-30
                else 0.0
            ),
            "dominant_direction": str(sl2["dominant_direction"]),
            "B_mirror_x": float(sym["B_mirror_x"]),
            "anisotropy_lr": float(sym["anisotropy_lr"]),
            "energy_monotone": bool(diff["energy_monotone"]),
            "all_finite": bool(diff["all_finite"]),
            "trajectory": _compact_trajectory(diff["trajectory"]),
        }
        print(
            f"  [exp1] {name:<20s} v1={metrics['ADPC_v1']:.5f} v2={metrics['ADPC_v2']:.5f} "
            f"H2D0={metrics['H_2D_0']:.3f} gate0={metrics['lmc_gate_0']:.3f} "
            f"<gate>={metrics['mean_lmc_gate']:.3f} mFA0={metrics['mean_FA0']:.3f} "
            f"E_fin={metrics['E_fin']:.4f} SL2_PM={metrics['SL2_PM']:.3f} "
            f"B_D4={metrics['B_D4']:.4f}",
            flush=True,
        )

    return {
        "p": P,
        "steps": STEPS,
        "dt": DT,
        "k_half": K_HALF,
        "vmax": VMAX,
        "objects": objects,
        "replication_max_abs_dev_vs_v1": float(max(replication_dev)),
    }


# ---------------------------------------------------------------------------
# 实验 2：多素数塔跨尺度扫描
# ---------------------------------------------------------------------------

TOWER_OBJECTS: Tuple[str, ...] = (
    "white_noise_mean",
    "pi_digits",
    "ulam_prime_spiral",
    "mobius_mu",
    "rule30_ca",
    "rule110_ca",
    "sha256_prng",
)


def _tower_field(name: str, p: int) -> np.ndarray:
    """按对象名与尺度返回对应场。"""
    if name == "pi_digits":
        return gen_pi_digits_p(p)
    if name == "ulam_prime_spiral":
        return gen_ulam_prime_spiral_p(p)
    if name == "mobius_mu":
        return gen_mobius_mu_p(p)
    if name == "rule30_ca":
        return gen_rule_ca_p(30, p)
    if name == "rule110_ca":
        return gen_rule_ca_p(110, p)
    if name == "sha256_prng":
        return gen_sha256_prng_p(p)
    raise KeyError(f"未知塔对象: {name}")


def experiment_2() -> Dict[str, Any]:
    """对 5 个素数尺度跑白噪声标定 + 6 类确定性对象的跨尺度扫描。"""
    white_cal: Dict[str, Any] = {}
    per_scale: Dict[str, Any] = {}
    burnside: Dict[str, Any] = {}

    for p in TOWER_PRIMES:
        print(f"\n  [exp2] 尺度 p={p}：白噪声标定 {N_WHITE_RUNS} 次 ...", flush=True)
        raw: Dict[str, List[float]] = {
            "SL2_PM": [],
            "B_D4": [],
            "B_mirror_x": [],
            "anisotropy_lr": [],
            "ADPC_v2": [],
            "ADPC_v1": [],
            "H_2D_0": [],
            "mean_lmc_gate": [],
        }
        dom_labels: List[str] = []
        for s in range(N_WHITE_RUNS):
            H = gen_white_noise_p(p, seed=s)
            sl2 = sl2_arithmetic_spectrum(H)
            sym = symmetry_breaking_d4(H)
            diff = run_adpc_v2(H, steps=STEPS, dt=DT, sigma=1.0, k_half=K_HALF)
            raw["SL2_PM"].append(float(sl2["peak_to_mean"]))
            raw["B_D4"].append(float(sym["B_D4"]))
            raw["B_mirror_x"].append(float(sym["B_mirror_x"]))
            raw["anisotropy_lr"].append(float(sym["anisotropy_lr"]))
            raw["ADPC_v2"].append(float(diff["ADPC_v2"]))
            raw["ADPC_v1"].append(float(diff["ADPC_v1"]))
            raw["H_2D_0"].append(float(diff["H_2D_0"]))
            raw["mean_lmc_gate"].append(float(diff["mean_lmc_gate"]))
            dom_labels.append(str(sl2["dominant_direction"]))

        stats = {
            k: {
                "mean": _mean(v),
                "std": _std(v),
                "min": float(min(v)),
                "max": float(max(v)),
            }
            for k, v in raw.items()
        }
        # 主导方向的众数（15 次中出现最多的标签）
        counts: Dict[str, int] = {}
        for lab in dom_labels:
            counts[lab] = counts.get(lab, 0) + 1
        dom_mode = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

        white_cal[str(p)] = {
            "p": p,
            "runs": N_WHITE_RUNS,
            "seeds": list(range(N_WHITE_RUNS)),
            "stats": stats,
            "raw": {k: [float(x) for x in v] for k, v in raw.items()},
            "dominant_direction_mode": dom_mode,
            "dominant_direction_counts": counts,
        }
        burnside[str(p)] = {
            "p": p,
            "B_D4_exact": exact_B_D4(p),
            "B_mirror_x_exact": exact_B_mirror_x(p),
            "B_D4_measured": stats["B_D4"]["mean"],
            "B_mirror_x_measured": stats["B_mirror_x"]["mean"],
            "B_D4_abs_err": abs(stats["B_D4"]["mean"] - exact_B_D4(p)),
            "B_mirror_x_abs_err": abs(stats["B_mirror_x"]["mean"] - exact_B_mirror_x(p)),
        }
        print(
            f"    白噪声均值: SL2_PM={stats['SL2_PM']['mean']:.3f}±{stats['SL2_PM']['std']:.3f} "
            f"B_D4={stats['B_D4']['mean']:.4f}(精确 {exact_B_D4(p):.4f}) "
            f"B_mx={stats['B_mirror_x']['mean']:.4f}(精确 {exact_B_mirror_x(p):.4f}) "
            f"A_LR={stats['anisotropy_lr']['mean']:.4f} ADPC_v2={stats['ADPC_v2']['mean']:.5f}",
            flush=True,
        )

        scale_objs: Dict[str, Any] = {}
        pm_mean = stats["SL2_PM"]["mean"]
        pm_std = stats["SL2_PM"]["std"]

        # (1) 白噪声均值对象
        scale_objs["white_noise_mean"] = {
            "name": "white_noise_mean",
            "p": p,
            "SL2_PM": pm_mean,
            "SL2_Z": 0.0,
            "B_D4": stats["B_D4"]["mean"],
            "B_mirror_x": stats["B_mirror_x"]["mean"],
            "anisotropy_lr": stats["anisotropy_lr"]["mean"],
            "ADPC_v2": stats["ADPC_v2"]["mean"],
            "ADPC_v1": stats["ADPC_v1"]["mean"],
            "H_2D_0": stats["H_2D_0"]["mean"],
            "mean_lmc_gate": stats["mean_lmc_gate"]["mean"],
            "dominant_direction": dom_mode,
        }

        # (2) 6 类确定性对象
        for name in TOWER_OBJECTS[1:]:
            H = _tower_field(name, p)
            sl2 = sl2_arithmetic_spectrum(H)
            sym = symmetry_breaking_d4(H)
            diff = run_adpc_v2(H, steps=STEPS, dt=DT, sigma=1.0, k_half=K_HALF)
            pm = float(sl2["peak_to_mean"])
            z = float((pm - pm_mean) / pm_std) if pm_std > 1e-30 else 0.0
            scale_objs[name] = {
                "name": name,
                "p": p,
                "SL2_PM": pm,
                "SL2_Z": z,
                "B_D4": float(sym["B_D4"]),
                "B_mirror_x": float(sym["B_mirror_x"]),
                "anisotropy_lr": float(sym["anisotropy_lr"]),
                "ADPC_v2": float(diff["ADPC_v2"]),
                "ADPC_v1": float(diff["ADPC_v1"]),
                "H_2D_0": float(diff["H_2D_0"]),
                "mean_lmc_gate": float(diff["mean_lmc_gate"]),
                "dominant_direction": str(sl2["dominant_direction"]),
            }
            print(
                f"    {name:<20s} SL2_PM={pm:7.3f} Z={z:+7.2f} B_D4={sym['B_D4']:.4f} "
                f"B_mx={sym['B_mirror_x']:.4f} A_LR={sym['anisotropy_lr']:.4f} "
                f"ADPC_v2={diff['ADPC_v2']:.5f}  {sl2['dominant_direction']}",
                flush=True,
            )

        per_scale[str(p)] = {"p": p, "objects": scale_objs}

    return {
        "primes": list(TOWER_PRIMES),
        "white_noise_runs": N_WHITE_RUNS,
        "object_names": list(TOWER_OBJECTS),
        "white_noise_calibration": white_cal,
        "burnside": burnside,
        "scales": per_scale,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> int:
    t0 = time.perf_counter()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    np.set_printoptions(precision=6, suppress=True)

    print("=" * 112)
    print("ADTC v2 复杂度与多素数塔实验")
    print(
        f"  实验1: p={P}, 11 类对象, steps={STEPS}, dt={DT}, k_half={K_HALF} | "
        f"实验2: 素数塔 p={list(TOWER_PRIMES)}, 白噪声 {N_WHITE_RUNS} 次/尺度"
    )
    print("=" * 112)

    assertions: List[Dict[str, Any]] = []

    def add_assert(name: str, passed: bool, detail: str) -> None:
        assertions.append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)

    # ---------------- 实验 1 ----------------
    print("\n[1/4] 实验 1：ADPC-v2 反例消除基准（p=23，11 类对象）...")
    exp1 = experiment_1()
    objs1 = exp1["objects"]
    m = {k: v["metrics"] for k, v in objs1.items()}

    # ---------------- 实验 2 ----------------
    print("\n[2/4] 实验 2：多素数塔跨尺度扫描 ...")
    exp2 = experiment_2()

    # ---------------- 断言 ----------------
    print("\n[3/4] 自动断言验证 ...")

    # B1: 正弦反例被消除
    sine = m["single_sine_wave"]
    sv = m["shock_vortex_field"]
    r110 = m["rule110_ca"]
    c1 = sine["ADPC_v2"] < 0.35 * sv["ADPC_v2"]
    c2 = sine["ADPC_v2"] < 0.50 * r110["ADPC_v2"]
    drop = 1.0 - sine["ADPC_v2"] / sine["ADPC_v1"] if abs(sine["ADPC_v1"]) > 1e-30 else 0.0
    c3 = drop > 0.55
    add_assert(
        "B1_sine_counterexample_eliminated",
        bool(c1 and c2 and c3),
        f"single_sine_wave ADPC_v2={sine['ADPC_v2']:.6f}；"
        f"vs shock_vortex_field {sv['ADPC_v2']:.6f}（比值 {sine['ADPC_v2']/sv['ADPC_v2']:.4f} < 0.35 -> {'OK' if c1 else 'NG'}）；"
        f"vs rule110_ca {r110['ADPC_v2']:.6f}（比值 {sine['ADPC_v2']/r110['ADPC_v2']:.4f} < 0.50 -> {'OK' if c2 else 'NG'}）；"
        f"较自身 ADPC_v1={sine['ADPC_v1']:.6f} 降幅 {drop*100:.2f}% > 55% -> {'OK' if c3 else 'NG'}；"
        f"H_2D_0={sine['H_2D_0']:.4f}, 门控均值={sine['mean_lmc_gate']:.4f}",
    )

    # B2: 噪声被抑制
    wn = m["random_white_noise"]
    sha = m["sha256_prng"]
    c_wn_r = wn["ADPC_v2"] < 0.35 * r110["ADPC_v2"]
    c_wn_s = wn["ADPC_v2"] < 0.30 * sv["ADPC_v2"]
    c_sh_r = sha["ADPC_v2"] < 0.35 * r110["ADPC_v2"]
    c_sh_s = sha["ADPC_v2"] < 0.30 * sv["ADPC_v2"]
    add_assert(
        "B2_noise_suppressed",
        bool(c_wn_r and c_wn_s and c_sh_r and c_sh_s),
        f"random_white_noise ADPC_v2={wn['ADPC_v2']:.6f}（/rule110={wn['ADPC_v2']/r110['ADPC_v2']:.4f} < 0.35 -> {'OK' if c_wn_r else 'NG'}；"
        f"/shock={wn['ADPC_v2']/sv['ADPC_v2']:.4f} < 0.30 -> {'OK' if c_wn_s else 'NG'}）；"
        f"sha256_prng ADPC_v2={sha['ADPC_v2']:.6f}（/rule110={sha['ADPC_v2']/r110['ADPC_v2']:.4f} < 0.35 -> {'OK' if c_sh_r else 'NG'}；"
        f"/shock={sha['ADPC_v2']/sv['ADPC_v2']:.4f} < 0.30 -> {'OK' if c_sh_s else 'NG'}）",
    )

    # B3: 全部有限
    bad: List[str] = []
    for name, rec in objs1.items():
        vals = list(rec["metrics"].values())
        for pt in rec["trajectory"]:
            vals.extend(pt.values())
        if not all(math.isfinite(float(v)) for v in vals):
            bad.append(name)
    if not all(objs1[k]["all_finite"] for k in objs1):
        bad.extend([k for k in objs1 if not objs1[k]["all_finite"]])
    n_checked = sum(len(list(r["metrics"].values())) for r in objs1.values())
    add_assert(
        "B3_v2_all_finite",
        len(bad) == 0,
        f"11 类对象的 {n_checked} 项指标与逐步轨迹全部有限（无 NaN/Inf）；异常对象={bad if bad else '无'}",
    )

    # B4: Burnside 精确闭式
    err_d4 = max(v["B_D4_abs_err"] for v in exp2["burnside"].values())
    err_mx = max(v["B_mirror_x_abs_err"] for v in exp2["burnside"].values())
    add_assert(
        "B4_burnside_exact_formula",
        bool(err_d4 < 0.03 and err_mx < 0.04),
        f"5 尺度白噪声均值 vs 精确闭式：B_D4 最大绝对误差={err_d4:.5f}（要求 < 0.03）；"
        f"B_mirror_x 最大绝对误差={err_mx:.5f}（要求 < 0.04）",
    )

    # B5: 乌拉姆螺旋标度
    ul11 = exp2["scales"]["11"]["objects"]["ulam_prime_spiral"]
    ul71 = exp2["scales"]["71"]["objects"]["ulam_prime_spiral"]
    c_scale = ul71["SL2_PM"] > 1.5 * ul11["SL2_PM"]
    c_z = ul71["SL2_Z"] > 5.0
    add_assert(
        "B5_ulam_scaling",
        bool(c_scale and c_z),
        f"ulam_prime_spiral: SL2_PM(p=71)={ul71['SL2_PM']:.3f} > 1.5×SL2_PM(p=11)={ul11['SL2_PM']:.3f}"
        f"（阈值 {1.5*ul11['SL2_PM']:.3f} -> {'OK' if c_scale else 'NG'}）；"
        f"SL2_Z(p=71)={ul71['SL2_Z']:.2f} > 5.0 -> {'OK' if c_z else 'NG'}",
    )

    # B6: Rule 30 大尺度手性
    r30_parts: List[str] = []
    b6_pass = False
    for p_large in (53, 71):
        r30 = exp2["scales"][str(p_large)]["objects"]["rule30_ca"]
        wn_lr = exp2["white_noise_calibration"][str(p_large)]["stats"]["anisotropy_lr"]["mean"]
        ratio = r30["anisotropy_lr"] / wn_lr if wn_lr > 1e-30 else float("inf")
        ok = r30["anisotropy_lr"] >= 2.8 * wn_lr
        b6_pass = b6_pass or bool(ok)
        r30_parts.append(
            f"p={p_large}: A_LR={r30['anisotropy_lr']:.4f} / 白噪声均值 {wn_lr:.4f} = {ratio:.2f}x "
            f"(>= 2.8x -> {'OK' if ok else 'NG'})"
        )
    add_assert(
        "B6_rule30_large_scale_chirality",
        b6_pass,
        "rule30_ca 大尺度左右手性（任一大尺度满足即可）：" + "；".join(r30_parts),
    )

    # B7: 伪随机零带
    max_abs_z = 0.0
    worst = ""
    b7_pass = True
    for p in TOWER_PRIMES:
        for nm in ("pi_digits", "sha256_prng"):
            z = exp2["scales"][str(p)]["objects"][nm]["SL2_Z"]
            if abs(z) > max_abs_z:
                max_abs_z = abs(z)
                worst = f"{nm}@p={p}"
            if not abs(z) < 4.0:
                b7_pass = False
    add_assert(
        "B7_pseudorandom_null_band",
        b7_pass,
        f"5 尺度上 pi_digits / sha256_prng 的 |SL2_Z| 最大值={max_abs_z:.3f}（{worst}），要求 < 4.0",
    )

    # ---------------- 汇总与写盘 ----------------
    print("\n[4/4] 汇总与写盘 ...")
    n_pass = sum(1 for a in assertions if a["passed"])
    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['name']}")
    print(f"断言结果: {n_pass}/{len(assertions)} 通过")

    # 实验 1 对比表
    header = (
        f"{'object':<20s} {'ADPC_v1':>10s} {'ADPC_v2':>10s} {'v2/v1':>7s} {'H2D_0':>7s} "
        f"{'gate_0':>7s} {'<H2D>':>7s} {'<gate>':>7s} {'mFA0':>6s} {'E_fin':>7s} "
        f"{'SL2_PM':>7s} {'B_D4':>7s}"
    )
    table_rows: List[str] = []
    for name, rec in objs1.items():
        mm = rec["metrics"]
        row = (
            f"{name:<20s} {mm['ADPC_v1']:10.6f} {mm['ADPC_v2']:10.6f} "
            f"{rec['v2_over_v1']:7.3f} {mm['H_2D_0']:7.4f} {mm['lmc_gate_0']:7.4f} "
            f"{mm['mean_H_2D']:7.4f} {mm['mean_lmc_gate']:7.4f} {mm['mean_FA0']:6.3f} "
            f"{mm['E_fin']:7.4f} {mm['SL2_PM']:7.3f} {mm['B_D4']:7.4f}"
        )
        table_rows.append(row)
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for row in table_rows:
        print(row)
    print("-" * len(header))

    # 实验 2 跨尺度表
    tower_rows: List[str] = []
    tower_header = (
        f"{'p':>4s} {'object':<20s} {'SL2_PM':>8s} {'SL2_Z':>8s} {'B_D4':>7s} "
        f"{'B_mx':>7s} {'A_LR':>7s} {'ADPC_v2':>10s}  dominant_direction"
    )
    for p in TOWER_PRIMES:
        for nm in TOWER_OBJECTS:
            o = exp2["scales"][str(p)]["objects"][nm]
            tower_rows.append(
                f"{p:>4d} {nm:<20s} {o['SL2_PM']:8.3f} {o['SL2_Z']:+8.2f} {o['B_D4']:7.4f} "
                f"{o['B_mirror_x']:7.4f} {o['anisotropy_lr']:7.4f} {o['ADPC_v2']:10.6f}  "
                f"{o['dominant_direction']}"
            )

    elapsed = time.perf_counter() - t0
    payload: Dict[str, Any] = {
        "meta": {
            "module": "adtc_v2_complexity",
            "numpy_version": np.__version__,
            "python_version": sys.version.split()[0],
            "vmax": VMAX,
            "steps": STEPS,
            "dt": DT,
            "k_half": K_HALF,
            "elapsed_seconds": float(elapsed),
            "int_max_str_digits": int(sys.get_int_max_str_digits()),
        },
        "experiment1_adpc_v2": exp1,
        "experiment2_prime_tower": exp2,
        "assertions": assertions,
        "assertions_summary": {
            "passed": n_pass,
            "total": len(assertions),
            "all_passed": n_pass == len(assertions),
        },
        "tables": {
            "experiment1_header": header,
            "experiment1_rows": table_rows,
            "experiment2_header": tower_header,
            "experiment2_rows": tower_rows,
        },
    }

    _assert_json_finite(payload)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)
    size_kb = math.ceil(len(json.dumps(payload, ensure_ascii=False)) / 1024.0)
    print(f"已写入 {OUT_JSON}（约 {size_kb} KB）")
    print(f"总耗时: {elapsed:.2f} s")

    return 0 if n_pass == len(assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
