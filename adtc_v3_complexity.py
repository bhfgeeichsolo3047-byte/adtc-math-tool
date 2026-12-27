# -*- coding: utf-8 -*-
"""ADTC v3.0 问题 2：相位随机化代理对抗反例与 ADPC-v3 复杂性公理化。

本模块（里程碑 **M2**）在只读复用 v1.0（``adtc_core`` / ``run_benchmarks``）与
v2.0（``adtc_v2_complexity``）稳定基线的前提下，完成两项核心内容：

1. **相位随机化代理对抗反例**（:func:`phase_randomized_surrogate`）
   利用奇素数环面 :math:`\\mathbb{T}_p=\\mathbb{F}_p^2` 上除 :math:`(0,0)` 外
   **不存在非零自共轭频点**、全部 :math:`p^2-1` 个非零频点严格成对共轭的结构特性，
   以独立高斯随机场的 2D DFT 归一化结果作为**单位共轭对称随机相位**
   :math:`U(\\mathbf{k})`，构造

   .. math::
       F_{\\mathrm{surr}}(\\mathbf{k}) = |F(\\mathbf{k})|\\,U(\\mathbf{k}),\\quad
       F_{\\mathrm{surr}}(0,0)=0,\\quad
       H_{\\mathrm{surr}} = \\bar{H} + \\mathrm{Re}\\big(\\mathrm{ifft2}(F_{\\mathrm{surr}})\\big).

   由此得到的代理场与原场**严格等 2D 功率谱**（相对 L2 误差 :math:`<10^{-12}`），
   因而 v2.0 依赖的 :math:`\\mathcal{H}_{\\text{2D}}` 与 LMC 门控
   :math:`g(\\mathcal{H}_{\\text{2D}})=4\\mathcal{H}_{\\text{2D}}(1-\\mathcal{H}_{\\text{2D}})`
   对二者**完全不可区分**——这正是击破 ``ADPC_v2`` 的对抗反例。

2. **ADPC-v3 公理化升级泛函**（:func:`adpc_v3`）

   .. math::
       \\mathcal{C}_{\\mathrm{AD}}^{(3)}(H_0) := \\mathcal{C}_{\\mathrm{AD}}^{(2)}(H_0)
       \\cdot \\Phi_{\\mathrm{phase}}(H_0) \\cdot \\Theta_{\\mathrm{topo}}(H_0) \\in [0,1),

   其中 :math:`\\Phi_{\\mathrm{phase}}` 由**三等分互斥径向带梯度包络互相关**与
   **Rayleigh 梯度四阶矩非高斯超额集中度**耦合而成；:math:`\\Theta_{\\mathrm{topo}}`
   由 :math:`\\sigma_0=0.6` 正则化环面 4-邻接并查集（Union-Find）提取的
   **二次加权有效持久寿命**与**反碎裂惩罚**构成。

运行方式::

    python adtc_v3_complexity.py

产出 ``complexity_v3_results.json``（``allow_nan=False``，零 NaN/Inf，体积 < 400 KB）
与 5 条自动断言 ``E1..E5``；全部通过时退出码为 0，否则为 1。

依赖：仅 Python 3.11 标准库 + NumPy（严禁引入 SciPy / PIL / matplotlib）。
"""

from __future__ import annotations

import json
import math
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import adtc_core as core  # noqa: E402
import run_benchmarks as rb  # noqa: E402
import adtc_v2_complexity as v2  # noqa: E402

# ``adtc_v2_complexity`` 在模块顶层把 int_max_str_digits 设为 10000；v3.0 统一放宽到
# 50000，避免任何大整数十进制串转换触发 ValueError（必须在全部 import 之后调用）。
sys.set_int_max_str_digits(50000)

__all__ = [
    "phase_randomized_surrogate",
    "power_spectrum_2d",
    "radial_band_masks",
    "phi_phase",
    "union_find_lifetimes",
    "theta_topo",
    "adpc_v3",
    "gen_constant_field",
    "build_object_matrix",
]

# ---------------------------------------------------------------------------
# 全局口径（与 v1.0 / v2.0 保持一致）
# ---------------------------------------------------------------------------

P: int = 23                        # 评估尺度（奇素数，23x23 = 529 像素）
VMAX: float = 76.5                 # 统一值域上界
STEPS: int = 35                    # 各向异性扩散步数（v2.0 口径）
DT: float = 0.12                   # 扩散时间步长
SIGMA: float = 1.0                 # 结构张量平滑尺度
K_HALF: float = 1.0                # 曲率归一化半饱和常数

N_SURR: int = 10                   # 每类非平凡对象的独立代理场个数
SURR_SEEDS: Tuple[int, ...] = tuple(range(100, 100 + N_SURR))  # seed = 100..109

BAND_EDGES: Tuple[float, float] = (0.30, 0.60)  # 三等分互斥径向带边界（相对 k_max）
PHASE_W_CORR: float = 1.8          # 带间包络相关耦合权重
PHASE_W_NGRAD: float = 0.35        # 梯度非高斯超额集中度耦合权重

SIGMA0: float = 0.6                # 拓扑正则化微尺度高斯标准差
LIFETIME_MIN: float = 1e-9         # 非平凡合并寿命下限
TOPO_FRAG_W: float = 18.0          # 反碎裂惩罚权重
EPS: float = 1e-12                 # 通用数值保护常数

OUT_JSON: str = "complexity_v3_results.json"

# 12 类评估对象（顺序即规范 2.2.3 顺序）
OBJECT_NAMES: Tuple[str, ...] = (
    "constant_field",
    "single_sine_wave",
    "dual_sine_grid",
    "random_white_noise",
    "pi_digits",
    "sha256_prng",
    "mobius_mu",
    "rule30_ca",
    "rule110_ca",
    "ulam_prime_spiral",
    "structured_scene",
    "shock_vortex_field",
)

# E4 要求必须被显著分离的 4 类结构场
STRUCTURAL_NAMES: Tuple[str, ...] = (
    "structured_scene",
    "shock_vortex_field",
    "rule110_ca",
    "ulam_prime_spiral",
)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _r(x: float, nd: int = 10) -> float:
    """四舍五入到 ``nd`` 位小数（仅用于 JSON 体积控制，不改变判定口径）。"""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"检测到非有限浮点数：{x}")
    return float(round(v, nd))


# 这些字段的量级在 1e-16 附近，按小数位取整会全部塌成 0，必须保留有效数字
_KEEP_SIGNIFICANT: Tuple[str, ...] = (
    "power_spectrum_rel_l2",
    "H_2D_abs_diff",
    "mean_rel_err",
    "var_rel_err",
    "max_power_spectrum_rel_l2",
    "max_H_2D_abs_diff",
    "max_mean_rel_err",
    "max_var_rel_err",
)


def _rs(x: float, sig: int = 12) -> float:
    """保留 ``sig`` 位有效数字（用于极小量级字段，避免被小数位取整抹零）。"""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"检测到非有限浮点数：{x}")
    if v == 0.0:
        return 0.0
    return float(f"{v:.{sig}g}")


def _mean(seq: Sequence[float]) -> float:
    return float(np.mean(np.asarray(seq, dtype=np.float64)))


def _std(seq: Sequence[float]) -> float:
    return float(np.std(np.asarray(seq, dtype=np.float64)))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """非负皮尔逊相关；任一输入标准差 ``< 1e-12`` 时强制返回 ``0.0``（绝不产生 NaN）。"""
    sa = float(a.std())
    sb = float(b.std())
    if min(sa, sb) < 1e-12:
        return 0.0
    a0 = a.ravel() - float(a.mean())
    b0 = b.ravel() - float(b.mean())
    den = math.sqrt(float(np.sum(a0 * a0)) * float(np.sum(b0 * b0)))
    if den < 1e-300:
        return 0.0
    val = float(np.sum(a0 * b0) / den)
    if not math.isfinite(val):
        return 0.0
    return float(max(-1.0, min(1.0, val)))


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


def _gradient_magnitude(u: np.ndarray) -> np.ndarray:
    """周期中心差分梯度幅值 :math:`|\\nabla_h u|`（复用 ``adtc_core._torus_gradient``）。"""
    gx, gy = core._torus_gradient(u)
    return np.sqrt(gx * gx + gy * gy)


# ---------------------------------------------------------------------------
# 1. 相位随机化代理对抗反例
# ---------------------------------------------------------------------------


def power_spectrum_2d(H: np.ndarray) -> np.ndarray:
    """去直流后的 2D 功率谱 :math:`|\\mathrm{fft2}(H-\\bar{H})|^2`。"""
    arr = np.asarray(H, dtype=np.float64)
    F = np.fft.fft2(arr - float(arr.mean()))
    return np.abs(F) ** 2


def phase_randomized_surrogate(H: np.ndarray, seed: int) -> np.ndarray:
    """构造与 ``H`` **严格等 2D 功率谱**的相位随机化代理场。

    实现严格遵循规范 2.2.1：

    1. :math:`H_c = H - \\bar{H}`，:math:`F = \\mathrm{fft2}(H_c)`；
    2. 由随机种子 ``seed`` 独立生成标准正态矩阵 :math:`W\\sim\\mathcal{N}(0,1)^{p\\times p}`，
       求 :math:`F_W = \\mathrm{fft2}(W-\\bar{W})`；
    3. 构造单位共轭对称随机相位
       :math:`U(\\mathbf{k}) = F_W(\\mathbf{k})/\\max(|F_W(\\mathbf{k})|,10^{-15})`
       （当 :math:`|F_W|\\le 10^{-15}` 时取 :math:`1+0i`），
       置 :math:`F_{\\mathrm{surr}} = |F|\\,U` 且 :math:`F_{\\mathrm{surr}}(0,0)=0`；
    4. :math:`H_{\\mathrm{surr}} = \\bar{H} + \\mathrm{Re}(\\mathrm{ifft2}(F_{\\mathrm{surr}}))`。

    *严格等谱性*：由于 :math:`W` 是实值场，:math:`F_W` 天然满足共轭对称
    :math:`F_W(-\\mathbf{k})=\\overline{F_W(\\mathbf{k})}`，故归一化后的 :math:`U` 亦
    共轭对称（:math:`U(-\\mathbf{k})=\\overline{U(\\mathbf{k})}`，:math:`|U|\\equiv 1`）。
    奇素数环面上除 :math:`(0,0)` 外不存在自共轭频点，因此全部 :math:`p^2-1` 个非零
    频点严格成对共轭，:math:`F_{\\mathrm{surr}}` 是某个实值场的精确谱，
    从而 :math:`|F_{\\mathrm{surr}}|\\equiv|F|` 在双精度容限内成立。

    参数
    ----
    H : np.ndarray
        形状 ``(p, p)`` 的实值场，``p`` 为奇素数。
    seed : int
        独立随机种子。

    返回
    ----
    np.ndarray
        与 ``H`` 同形状、同均值、同 2D 功率谱的代理场。
    """
    arr = np.asarray(H, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"phase_randomized_surrogate 仅支持方形二维场，收到 {arr.shape}")
    p = int(arr.shape[0])
    if p % 2 == 0:
        raise ValueError(f"相位随机化代理要求奇素数环面尺寸，收到 p={p}")

    mean = float(arr.mean())
    F = np.fft.fft2(arr - mean)

    rng = np.random.default_rng(int(seed))
    W = rng.standard_normal((p, p))
    FW = np.fft.fft2(W - float(W.mean()))

    mag = np.abs(FW)
    denom = np.maximum(mag, 1e-15)
    U = np.where(mag > 1e-15, FW / denom, 1.0 + 0.0j)

    F_surr = np.abs(F) * U
    F_surr[0, 0] = 0.0

    return mean + np.real(np.fft.ifft2(F_surr))


# ---------------------------------------------------------------------------
# 2. 相位耦合因子 Phi_phase
# ---------------------------------------------------------------------------


def radial_band_masks(p: int) -> Tuple[List[np.ndarray], float]:
    """构造三等分互斥径向频带掩码。

    频域半径 :math:`k_r=\\sqrt{k_x^2+k_y^2}`（整数波数），:math:`k_{\\max}=\\max k_r`，
    三个互斥频带为

    .. math::
        B_1=(0,0.30k_{\\max}],\\quad
        B_2=(0.30k_{\\max},0.60k_{\\max}],\\quad
        B_3=(0.60k_{\\max},k_{\\max}].

    返回 ``([mask_B1, mask_B2, mask_B3], k_max)``。
    """
    ky = np.fft.fftfreq(p) * p
    kx = np.fft.fftfreq(p) * p
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    kr = np.sqrt(KX * KX + KY * KY)
    k_max = float(kr.max())
    e1, e2 = BAND_EDGES
    b1 = (kr > 0.0) & (kr <= e1 * k_max)
    b2 = (kr > e1 * k_max) & (kr <= e2 * k_max)
    b3 = (kr > e2 * k_max) & (kr <= k_max)
    return [b1, b2, b3], k_max


def phi_phase(H: np.ndarray, masks: Optional[List[np.ndarray]] = None) -> Dict[str, float]:
    """高阶相位相干因子 :math:`\\Phi_{\\mathrm{phase}}(H_0)\\in[0,1)`。

    设 :math:`u_n=(H-\\bar{H})/\\mathrm{std}(H)`（若 :math:`\\mathrm{std}(H)<10^{-12}`
    直接返回 ``0``）：

    * **三等分互斥径向带梯度包络互相关**
      :math:`\\overline{\\mathrm{corr}}_{\\mathrm{band}}=\\frac{1}{3}\\sum_{i<j}\\max(0,\\mathrm{corr}(e_i,e_j))`，
      其中 :math:`b_i=\\mathrm{Re}(\\mathrm{ifft2}(\\widehat{u_n}\\cdot\\mathbf{1}_{B_i}))`，
      :math:`e_i=|\\nabla_h b_i|`；任一标准差 :math:`<10^{-12}` 时相关强制取 ``0.0``。
      单频 / 双频正弦波最多激发 1-2 个孤立离散频点，至少两个频带恒为零，
      故 :math:`\\overline{\\mathrm{corr}}_{\\mathrm{band}}\\equiv 0`（绝不产生 NaN）。
    * **Rayleigh 梯度非高斯超额集中度**
      :math:`\\mathcal{N}_{\\mathrm{grad}}=\\max\\!\\big(0,\\ \\mathbb{E}[|\\nabla_h u_n|^4]/(\\mathbb{E}[|\\nabla_h u_n|^2])^2+10^{-12})-2.0\\big)`。
      对任何零均值平稳二维高斯随机场（含随机傅里叶相位代理场），
      :math:`\\nabla u_n` 各向同性联合正态，:math:`|\\nabla u_n|^2` 服从指数分布，
      该比值恒等于 ``2``，故 :math:`\\mathcal{N}_{\\mathrm{grad}}` 理论期望严格为 ``0``。
    * **非饱和耦合门控**
      :math:`\\Phi_{\\mathrm{phase}}=\\tanh(1.8\\,\\overline{\\mathrm{corr}}_{\\mathrm{band}}+0.35\\,\\mathcal{N}_{\\mathrm{grad}})`。
    """
    arr = np.asarray(H, dtype=np.float64)
    if masks is None:
        masks, _ = radial_band_masks(int(arr.shape[0]))

    std = float(arr.std())
    if not math.isfinite(std) or std < 1e-12:
        return {"Phi_phase": 0.0, "corr_band": 0.0, "N_grad": 0.0, "grad_kurt_ratio": 0.0}

    u_n = (arr - float(arr.mean())) / std
    F = np.fft.fft2(u_n)

    envelopes: List[np.ndarray] = []
    for m in masks:
        b_i = np.real(np.fft.ifft2(F * m))
        envelopes.append(_gradient_magnitude(b_i))

    pair_corrs: List[float] = []
    for i in range(len(envelopes)):
        for j in range(i + 1, len(envelopes)):
            pair_corrs.append(max(0.0, _safe_corr(envelopes[i], envelopes[j])))
    corr_band = float(np.mean(pair_corrs)) if pair_corrs else 0.0

    g = _gradient_magnitude(u_n)
    g2 = g * g
    m2 = float(np.mean(g2))
    m4 = float(np.mean(g2 * g2))
    ratio = m4 / (m2 * m2 + EPS)
    n_grad = max(0.0, ratio - 2.0)

    val = math.tanh(PHASE_W_CORR * corr_band + PHASE_W_NGRAD * n_grad)
    return {
        "Phi_phase": float(val),
        "corr_band": float(corr_band),
        "N_grad": float(n_grad),
        "grad_kurt_ratio": float(ratio),
    }


# ---------------------------------------------------------------------------
# 3. 持久同调拓扑因子 Theta_topo
# ---------------------------------------------------------------------------


def union_find_lifetimes(f: np.ndarray) -> List[float]:
    """环面 :math:`\\mathbb{T}_p^2` 4-邻接上的 0 维持久同调（并查集 + 长老规则）。

    对场 ``f`` 做**超水平集**扫描：按 ``f`` 值降序逐像素插入，每插入一个像素即以其
    值作为新连通分支的 ``birth``；随后与已插入的 4-邻接邻居做并查集合并，
    合并时**出生值较大（更早出生）的分支存活**，另一分支死亡并记录寿命
    :math:`\\ell=\\mathrm{birth}-v`（``v`` 为当前插入像素值）。

    仅保留 :math:`\\ell>10^{-9}` 的**非平凡合并**，构成拓扑寿命谱。

    纯 NumPy / 纯 Python 实现，不依赖 SciPy。
    """
    arr = np.asarray(f, dtype=np.float64)
    p, q = arr.shape
    n = p * q
    flat = arr.ravel()
    order = np.argsort(-flat, kind="stable")

    parent = -np.ones(n, dtype=np.int64)
    birth = np.zeros(n, dtype=np.float64)

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    lifetimes: List[float] = []
    for idx_np in order:
        idx = int(idx_np)
        parent[idx] = idx
        birth[idx] = flat[idx]
        y, x = divmod(idx, q)
        for ny, nx in (
            (y, (x + 1) % q),
            (y, (x - 1) % q),
            ((y + 1) % p, x),
            ((y - 1) % p, x),
        ):
            nb = ny * q + nx
            if parent[nb] == -1:
                continue
            ra = find(idx)
            rb = find(nb)
            if ra == rb:
                continue
            if birth[ra] >= birth[rb]:
                surv, dead = ra, rb
            else:
                surv, dead = rb, ra
            ell = float(birth[dead] - flat[idx])
            if ell > LIFETIME_MIN:
                lifetimes.append(ell)
            parent[dead] = surv
    return lifetimes


def _effective_lifetime(lifetimes: Sequence[float]) -> float:
    """二次加权有效持久寿命（Simpson/Hill 有效寿命）。

    .. math::
        \\ell_{\\mathrm{eff}}(L)=\\frac{\\sum_{\\ell\\in L}\\ell^2}{\\sum_{\\ell\\in L}\\ell+10^{-12}},
        \\qquad L=\\varnothing\\Rightarrow 0.0

    该量对微小锯齿合并噪声不敏感（不会被大量极短寿命拉低均值）。
    """
    if not lifetimes:
        return 0.0
    a = np.asarray(lifetimes, dtype=np.float64)
    return float(np.sum(a * a) / (float(np.sum(a)) + EPS))


def theta_topo(H: np.ndarray) -> Dict[str, float]:
    """二次加权持久同调反碎裂拓扑因子 :math:`\\Theta_{\\mathrm{topo}}(H_0)\\in[0,1)`。

    1. 对归一化场 :math:`u_n` 施以微尺度周期高斯正则化
       :math:`H_s=G_{\\sigma_0}*u_n`（:math:`\\sigma_0=0.6`，复用
       ``adtc_core._periodic_gaussian_smooth``），再线性归一化至 :math:`[0,1]` 得
       :math:`h_n`（极差 :math:`<10^{-12}` 时直接返回 ``0.0``）；
       该正则化避免 ``rule110_ca`` / ``ulam_prime_spiral`` 等离散二值场在 :math:`t=0`
       处水平集全部重合退化。
    2. 用纯 NumPy 并查集在环面 4-邻接上分别扫描超水平集 :math:`h_n` 与亚水平集
       :math:`1-h_n`，提取全部非平凡合并寿命谱。
    3. 取二次加权有效寿命均值
       :math:`\\bar{\\ell}_{\\mathrm{eff}}=\\frac{1}{2}(\\ell_{\\mathrm{eff}}^{\\mathrm{sup}}+\\ell_{\\mathrm{eff}}^{\\mathrm{sub}})`，
       极值碎裂密度 :math:`\\rho_{\\mathrm{frag}}=(N_{\\mathrm{sup}}+N_{\\mathrm{sub}})/(2p^2)`，
       输出 :math:`\\Theta_{\\mathrm{topo}}=\\bar{\\ell}_{\\mathrm{eff}}/(1+18\\,\\rho_{\\mathrm{frag}})`。
    """
    arr = np.asarray(H, dtype=np.float64)
    std = float(arr.std())
    if not math.isfinite(std) or std < 1e-12:
        return {
            "Theta_topo": 0.0,
            "l_eff_sup": 0.0,
            "l_eff_sub": 0.0,
            "l_eff_bar": 0.0,
            "N_sup": 0.0,
            "N_sub": 0.0,
            "rho_frag": 0.0,
        }

    u_n = (arr - float(arr.mean())) / std
    h_s = core._periodic_gaussian_smooth(u_n, SIGMA0)
    lo = float(h_s.min())
    hi = float(h_s.max())
    if hi - lo < 1e-12:
        return {
            "Theta_topo": 0.0,
            "l_eff_sup": 0.0,
            "l_eff_sub": 0.0,
            "l_eff_bar": 0.0,
            "N_sup": 0.0,
            "N_sub": 0.0,
            "rho_frag": 0.0,
        }
    h_n = (h_s - lo) / (hi - lo)

    l_sup = union_find_lifetimes(h_n)
    l_sub = union_find_lifetimes(1.0 - h_n)
    eff_sup = _effective_lifetime(l_sup)
    eff_sub = _effective_lifetime(l_sub)
    bar = 0.5 * (eff_sup + eff_sub)
    rho = (len(l_sup) + len(l_sub)) / (2.0 * float(arr.size))

    return {
        "Theta_topo": float(bar / (1.0 + TOPO_FRAG_W * rho)),
        "l_eff_sup": float(eff_sup),
        "l_eff_sub": float(eff_sub),
        "l_eff_bar": float(bar),
        "N_sup": float(len(l_sup)),
        "N_sub": float(len(l_sub)),
        "rho_frag": float(rho),
    }


# ---------------------------------------------------------------------------
# 4. ADPC-v3 复合泛函
# ---------------------------------------------------------------------------


def adpc_v3(
    H: np.ndarray,
    masks: Optional[List[np.ndarray]] = None,
    keep_trajectory: bool = True,
) -> Dict[str, Any]:
    """计算 :math:`\\mathcal{C}_{\\mathrm{AD}}^{(3)} = \\mathcal{C}_{\\mathrm{AD}}^{(2)}\\cdot\\Phi_{\\mathrm{phase}}\\cdot\\Theta_{\\mathrm{topo}}`。

    其中 :math:`\\mathcal{C}_{\\mathrm{AD}}^{(2)}` 由只读复用的
    ``adtc_v2_complexity.run_adpc_v2`` 给出（扩散口径与 v1.0/v2.0 完全一致）。
    """
    arr = np.asarray(H, dtype=np.float64)
    if masks is None:
        masks, _ = radial_band_masks(int(arr.shape[0]))

    diff = v2.run_adpc_v2(arr, steps=STEPS, dt=DT, sigma=SIGMA, k_half=K_HALF)
    ph = phi_phase(arr, masks)
    th = theta_topo(arr)

    c2 = float(diff["ADPC_v2"])
    phi = float(ph["Phi_phase"])
    theta = float(th["Theta_topo"])
    c3 = float(min(max(c2 * phi * theta, 0.0), 1.0))

    out: Dict[str, Any] = {
        "C_AD_3": c3,
        "C_AD_2": c2,
        "ADPC_v1": float(diff["ADPC_v1"]),
        "Phi_phase": phi,
        "Theta_topo": theta,
        "corr_band": float(ph["corr_band"]),
        "N_grad": float(ph["N_grad"]),
        "grad_kurt_ratio": float(ph["grad_kurt_ratio"]),
        "l_eff_sup": float(th["l_eff_sup"]),
        "l_eff_sub": float(th["l_eff_sub"]),
        "l_eff_bar": float(th["l_eff_bar"]),
        "N_sup": float(th["N_sup"]),
        "N_sub": float(th["N_sub"]),
        "rho_frag": float(th["rho_frag"]),
        "H_2D_0": float(diff["H_2D_0"]),
        "lmc_gate_0": float(diff["lmc_gate_0"]),
        "mean_H_2D": float(diff["mean_H_2D"]),
        "mean_lmc_gate": float(diff["mean_lmc_gate"]),
        "mean_FA0": float(diff["mean_FA0"]),
        "E_fin": float(diff["E_fin"]),
        "K_norm_0": float(diff["K_norm_0"]),
        "energy_monotone": bool(diff["energy_monotone"]),
        "all_finite": bool(diff["all_finite"]),
    }
    if keep_trajectory:
        keys = ("t", "energy_surv", "mean_FA", "K_norm", "H_2D", "lmc_gate")
        out["trajectory"] = [
            {k: _r(pt[k], 6) for k in keys} for pt in diff["trajectory"]
        ]
    return out


# ---------------------------------------------------------------------------
# 5. 12 类评估对象矩阵
# ---------------------------------------------------------------------------


def gen_constant_field(p: int = P, value: float = 0.5 * VMAX) -> np.ndarray:
    """平凡对象：常值场（零方差，v3.0 新增）。"""
    return np.full((int(p), int(p)), float(value), dtype=np.float64)


def build_object_matrix(p: int = P) -> Dict[str, np.ndarray]:
    """按规范 2.2.3 构造 12 类评估对象（p = 23）。"""
    fields: Dict[str, np.ndarray] = {
        "constant_field": gen_constant_field(p),
        "single_sine_wave": v2.gen_single_sine_wave(p),
        "dual_sine_grid": v2.gen_dual_sine_grid(p),
        "random_white_noise": rb.gen_random_white_noise(seed=0),
        "pi_digits": rb.gen_pi_digits(),
        "sha256_prng": rb.gen_sha256_prng(),
        "mobius_mu": rb.gen_mobius_mu(),
        "rule30_ca": rb.gen_rule30_ca(),
        "rule110_ca": rb.gen_rule110_ca(),
        "ulam_prime_spiral": rb.gen_ulam_prime_spiral(),
        "structured_scene": rb.gen_structured_scene(),
        "shock_vortex_field": rb.gen_shock_vortex_field(),
    }
    for name, H in fields.items():
        if H.shape != (p, p):
            raise RuntimeError(f"{name} 形状异常：{H.shape}，期望 {(p, p)}")
        if not np.all(np.isfinite(H)):
            raise RuntimeError(f"{name} 含非有限值")
    return fields


def _stats(seq: Sequence[float]) -> Dict[str, float]:
    """返回均值 / 标准差 / 最小值 / 最大值。"""
    a = np.asarray(seq, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _finite_ratio(num: float, den: float, floor: float = 1e-30) -> Optional[float]:
    """分离比 ``num/den``；分母退化（代理均值为 0）时返回 ``None``（JSON 写 null）。

    严格禁止把 ``inf`` 写入 JSON（``allow_nan=False``），未定义的比值一律以 ``null``
    表达并由 ``*_defined`` 布尔字段标注。
    """
    if not math.isfinite(den) or den <= floor:
        return None
    val = float(num) / float(den)
    return val if math.isfinite(val) else None


def _fmt_ratio(v: Optional[float]) -> str:
    """把可能为 ``None`` 的分离比格式化为定宽字符串（``n/a`` 表示未定义）。"""
    return "     n/a" if v is None else f"{v:8.2f}"


# ---------------------------------------------------------------------------
# 6. 对抗分离实测主流程
# ---------------------------------------------------------------------------


def run_experiment() -> Dict[str, Any]:
    """在 p=23 上对 12 类对象 × 10 个独立代理场开展对抗分离实测。"""
    masks, k_max = radial_band_masks(P)
    fields = build_object_matrix(P)

    objects: Dict[str, Any] = {}
    blind_spot: Dict[str, Any] = {}
    spectrum_invariance: Dict[str, Any] = {}

    for name in OBJECT_NAMES:
        H = fields[name]
        var = float(np.var(H))
        base = adpc_v3(H, masks, keep_trajectory=True)

        rec: Dict[str, Any] = {
            "name": name,
            "shape": [int(H.shape[0]), int(H.shape[1])],
            "value_range": [float(H.min()), float(H.max())],
            "variance": var,
            "is_trivial": bool(var < 1e-12),
            "metrics": base,
        }

        # --- 平凡（零方差）对象不生成代理场，显式排除 ---
        if var < 1e-12:
            rec["surrogates"] = None
            rec["separation"] = None
            objects[name] = rec
            print(
                f"  [M2] {name:<20s} C_AD^(3)={base['C_AD_3']:.6f}  "
                f"C_AD^(2)={base['C_AD_2']:.6f}  Phi={base['Phi_phase']:.4f}  "
                f"Theta={base['Theta_topo']:.6f}  （零方差平凡对象，不生成代理场）",
                flush=True,
            )
            continue

        p0 = power_spectrum_2d(H)
        n0 = float(np.linalg.norm(p0))
        h2d_0 = v2.spectral_entropy_2d(H)

        surr_rows: List[Dict[str, Any]] = []
        max_spec_err = 0.0
        max_h2d_diff = 0.0
        max_mean_err = 0.0
        max_var_err = 0.0
        for seed in SURR_SEEDS:
            Hs = phase_randomized_surrogate(H, seed)
            m = adpc_v3(Hs, masks, keep_trajectory=False)
            ps = power_spectrum_2d(Hs)
            spec_err = float(np.linalg.norm(ps - p0) / max(n0, 1e-300))
            h2d_diff = abs(v2.spectral_entropy_2d(Hs) - h2d_0)
            mean_err = abs(float(Hs.mean()) - float(H.mean())) / max(abs(float(H.mean())), 1e-300)
            var_err = abs(float(np.var(Hs)) - var) / max(var, 1e-300)
            max_spec_err = max(max_spec_err, spec_err)
            max_h2d_diff = max(max_h2d_diff, h2d_diff)
            max_mean_err = max(max_mean_err, mean_err)
            max_var_err = max(max_var_err, var_err)
            surr_rows.append(
                {
                    "seed": int(seed),
                    "C_AD_3": float(m["C_AD_3"]),
                    "C_AD_2": float(m["C_AD_2"]),
                    "Phi_phase": float(m["Phi_phase"]),
                    "Theta_topo": float(m["Theta_topo"]),
                    "corr_band": float(m["corr_band"]),
                    "N_grad": float(m["N_grad"]),
                    "rho_frag": float(m["rho_frag"]),
                    "H_2D_0": float(m["H_2D_0"]),
                    "lmc_gate_0": float(m["lmc_gate_0"]),
                    "power_spectrum_rel_l2": spec_err,
                    "H_2D_abs_diff": h2d_diff,
                    "mean_rel_err": mean_err,
                    "var_rel_err": var_err,
                }
            )

        c3_s = [r["C_AD_3"] for r in surr_rows]
        c2_s = [r["C_AD_2"] for r in surr_rows]
        phi_s = [r["Phi_phase"] for r in surr_rows]
        th_s = [r["Theta_topo"] for r in surr_rows]

        st3 = _stats(c3_s)
        st2 = _stats(c2_s)
        mu3, sd3 = st3["mean"], st3["std"]
        mu2, sd2 = st2["mean"], st2["std"]

        r3 = _finite_ratio(base["C_AD_3"], mu3)
        z3 = float((base["C_AD_3"] - mu3) / sd3) if sd3 > 1e-30 else 0.0
        r2 = _finite_ratio(base["C_AD_2"], mu2)
        z2 = float((base["C_AD_2"] - mu2) / sd2) if sd2 > 1e-30 else 0.0

        rec["surrogates"] = {
            "n": N_SURR,
            "seeds": list(SURR_SEEDS),
            "C_AD_3": st3,
            "C_AD_2": st2,
            "Phi_phase": _stats(phi_s),
            "Theta_topo": _stats(th_s),
            "per_seed": surr_rows,
        }
        rec["separation"] = {
            "R_surr": r3,
            "R_surr_defined": bool(r3 is not None),
            "Z_surr": z3,
            "abs_diff": float(abs(base["C_AD_3"] - mu3)),
            "mu_surr": mu3,
            "sigma_surr": sd3,
        }
        # 复现 ADPC_v2 盲区：v2 指标在原场与代理场之间无法分离（甚至代理更高）
        blind_spot[name] = {
            "C_AD_2_original": float(base["C_AD_2"]),
            "C_AD_2_surrogate_mean": mu2,
            "C_AD_2_surrogate_std": sd2,
            "R_v2": r2,
            "R_v2_defined": bool(r2 is not None),
            "Z_v2": z2,
            "v2_blind": bool(r2 is None or r2 < 2.0),
        }
        spectrum_invariance[name] = {
            "max_power_spectrum_rel_l2": max_spec_err,
            "max_H_2D_abs_diff": max_h2d_diff,
            "max_mean_rel_err": max_mean_err,
            "max_var_rel_err": max_var_err,
            "n_surrogates": N_SURR,
        }

        objects[name] = rec
        print(
            f"  [M2] {name:<20s} C_AD^(3)={base['C_AD_3']:.6f}  "
            f"C_AD^(2)={base['C_AD_2']:.6f}  Phi={base['Phi_phase']:.4f}  "
            f"Theta={base['Theta_topo']:.6f} | 代理 {mu3:.6f}±{sd3:.6f}  "
            f"R={_fmt_ratio(r3)}  Z={z3:+7.2f} | 谱误差={max_spec_err:.2e}",
            flush=True,
        )

    return {
        "p": P,
        "k_max": k_max,
        "objects": objects,
        "adpc_v2_blind_spot": blind_spot,
        "surrogate_spectrum_invariance": spectrum_invariance,
    }


# ---------------------------------------------------------------------------
# 7. 主流程与断言 E1..E5
# ---------------------------------------------------------------------------


def main() -> int:
    t0 = time.perf_counter()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    np.set_printoptions(precision=6, suppress=True)

    print("=" * 118)
    print("ADTC v3.0 问题 2：相位随机化代理对抗反例与 ADPC-v3 复杂性公理化")
    print(
        f"  尺度 p={P}（{P}x{P}={P * P} 像素）| 对象 {len(OBJECT_NAMES)} 类 | "
        f"代理 {N_SURR} 个/类（seed={SURR_SEEDS[0]}..{SURR_SEEDS[-1]}）| "
        f"扩散 steps={STEPS}, dt={DT}, sigma={SIGMA}, k_half={K_HALF}"
    )
    print(
        f"  Phi_phase = tanh({PHASE_W_CORR}*corr_band + {PHASE_W_NGRAD}*N_grad)；"
        f"Theta_topo = l_eff_bar / (1 + {TOPO_FRAG_W}*rho_frag)，sigma_0={SIGMA0}"
    )
    print("=" * 118)

    print("\n[1/3] 对抗分离实测（12 类对象 × 10 独立相位代理场）...")
    exp = run_experiment()
    objs = exp["objects"]

    c3 = {k: float(v["metrics"]["C_AD_3"]) for k, v in objs.items()}

    print("\n[2/3] 自动断言验证 E1..E5 ...")
    assertions: List[Dict[str, Any]] = []

    def add_assert(aid: str, passed: bool, detail: str) -> None:
        assertions.append(
            {"id": aid, "name": aid, "passed": bool(passed), "detail": detail}
        )
        print(f"  [{'PASS' if passed else 'FAIL'}] {aid}: {detail}", flush=True)

    # ---- E1：代理场严格等功率谱 ----
    spec_inv = exp["surrogate_spectrum_invariance"]
    worst_spec = max(v["max_power_spectrum_rel_l2"] for v in spec_inv.values())
    worst_h2d = max(v["max_H_2D_abs_diff"] for v in spec_inv.values())
    e1_ok = bool(worst_spec < 1e-12 and worst_h2d < 1e-12 and "constant_field" not in spec_inv)
    add_assert(
        "E1_surrogate_spectrum_invariance",
        e1_ok,
        f"显式排除零方差 constant_field 后，对 {len(spec_inv)} 类非平凡对象的 "
        f"{len(spec_inv) * N_SURR} 个代理场：2D 功率谱相对 L2 误差最大值={worst_spec:.3e}（要求 < 1e-12）；"
        f"|H_2D(H) - H_2D(H_surr)| 最大值={worst_h2d:.3e}（要求 < 1e-12）",
    )

    # ---- E2：平凡场与正弦反例被消除 ----
    e2_names = ("constant_field", "single_sine_wave", "dual_sine_grid")
    e2_ok = all(c3[n] < 1e-5 for n in e2_names)
    add_assert(
        "E2_trivial_and_sine_eliminated",
        bool(e2_ok),
        "；".join(
            f"{n} C_AD^(3)={c3[n]:.3e}（要求 < 1e-5）" for n in e2_names
        ),
    )

    # ---- E3：噪声与伪随机被三重压制 ----
    ref = min(c3["structured_scene"], c3["rule110_ca"])
    thr = 0.25 * ref
    e3_ok = bool(c3["random_white_noise"] < thr and c3["sha256_prng"] < thr)
    add_assert(
        "E3_noise_and_prng_suppressed",
        e3_ok,
        f"min{{structured_scene={c3['structured_scene']:.6f}, rule110_ca={c3['rule110_ca']:.6f}}}"
        f"={ref:.6f}，阈值 0.25*min={thr:.6f}；"
        f"random_white_noise={c3['random_white_noise']:.6f}"
        f"（{'OK' if c3['random_white_noise'] < thr else 'NG'}）；"
        f"sha256_prng={c3['sha256_prng']:.6f}（{'OK' if c3['sha256_prng'] < thr else 'NG'}）",
    )

    # ---- E4：代理对抗分离 ----
    parts: List[str] = []
    e4_ok = True
    for n in STRUCTURAL_NAMES:
        sep = objs[n]["separation"]
        r_val = sep["R_surr"]
        r_ok = bool(r_val is not None and r_val >= 2.0)
        z_ok = bool(sep["Z_surr"] > 3.0)
        ok = bool(r_ok and z_ok)
        e4_ok = e4_ok and ok
        parts.append(
            f"{n}: C_AD^(3)={c3[n]:.6f} vs 代理 {sep['mu_surr']:.6f}±{sep['sigma_surr']:.6f}，"
            f"R={_fmt_ratio(r_val).strip()}x（>=2.0 -> {'OK' if r_ok else 'NG'}），"
            f"Z={sep['Z_surr']:+.2f}（>3.0 -> {'OK' if z_ok else 'NG'}）"
        )
    wn_sep = objs["random_white_noise"]["separation"]
    wn_ok = bool(abs(wn_sep["Z_surr"]) < 3.0 or wn_sep["abs_diff"] < 1e-3)
    e4_ok = e4_ok and wn_ok
    parts.append(
        f"random_white_noise 与其代理场同量级：Z={wn_sep['Z_surr']:+.2f}"
        f"（|Z|<3.0 -> {'OK' if abs(wn_sep['Z_surr']) < 3.0 else 'NG'}），"
        f"绝对差={wn_sep['abs_diff']:.3e}（<1e-3 -> {'OK' if wn_sep['abs_diff'] < 1e-3 else 'NG'}）"
    )
    add_assert("E4_surrogate_adversarial_separation", e4_ok, "；".join(parts))

    # ---- E5：黄金序保持 ----
    e5_ok = bool(
        c3["rule110_ca"] > c3["rule30_ca"] > c3["random_white_noise"] > c3["single_sine_wave"]
    )
    add_assert(
        "E5_complexity_ordering_preserved",
        e5_ok,
        f"rule110_ca={c3['rule110_ca']:.6f} > rule30_ca={c3['rule30_ca']:.6f} > "
        f"random_white_noise={c3['random_white_noise']:.6f} > "
        f"single_sine_wave={c3['single_sine_wave']:.6f} -> {'OK' if e5_ok else 'NG'}",
    )

    # ---------------- 汇总与写盘 ----------------
    print("\n[3/3] 汇总与写盘 ...")
    n_pass = sum(1 for a in assertions if a["passed"])
    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['id']}")
    print(f"断言结果: {n_pass}/{len(assertions)} 通过")

    header = (
        f"{'object':<20s} {'C_AD3':>10s} {'surr_mu':>10s} {'surr_sd':>10s} "
        f"{'R_surr':>8s} {'Z_surr':>8s} {'C_AD2':>9s} {'C_AD2_s':>9s} "
        f"{'Phi':>7s} {'Theta':>8s} {'H2D_0':>7s} {'gate_0':>7s}"
    )
    rows: List[str] = []
    for name in OBJECT_NAMES:
        rec = objs[name]
        m = rec["metrics"]
        if rec["separation"] is None:
            rows.append(
                f"{name:<20s} {m['C_AD_3']:10.6f} {'-':>10s} {'-':>10s} "
                f"{'-':>8s} {'-':>8s} {m['C_AD_2']:9.6f} {'-':>9s} "
                f"{m['Phi_phase']:7.4f} {m['Theta_topo']:8.6f} "
                f"{m['H_2D_0']:7.4f} {m['lmc_gate_0']:7.4f}"
            )
        else:
            sep = rec["separation"]
            mu2 = rec["surrogates"]["C_AD_2"]["mean"]
            rows.append(
                f"{name:<20s} {m['C_AD_3']:10.6f} {sep['mu_surr']:10.6f} "
                f"{sep['sigma_surr']:10.6f} {_fmt_ratio(sep['R_surr'])} {sep['Z_surr']:+8.2f} "
                f"{m['C_AD_2']:9.6f} {mu2:9.6f} {m['Phi_phase']:7.4f} "
                f"{m['Theta_topo']:8.6f} {m['H_2D_0']:7.4f} {m['lmc_gate_0']:7.4f}"
            )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        print(r)
    print("-" * len(header))

    elapsed = time.perf_counter() - t0

    # 压缩为可 JSON 序列化的精简形式
    objects_out: Dict[str, Any] = {}
    for name in OBJECT_NAMES:
        rec = dict(objs[name])
        metrics = dict(rec["metrics"])
        if "trajectory" in metrics:
            metrics["trajectory"] = [
                {k: _r(v, 6) for k, v in pt.items()} for pt in metrics["trajectory"]
            ]
        rec["metrics"] = {k: (_r(v) if isinstance(v, float) else v) for k, v in metrics.items()}
        rec["value_range"] = [_r(v) for v in rec["value_range"]]
        rec["variance"] = _r(rec["variance"])
        if rec["surrogates"] is not None:
            s = dict(rec["surrogates"])
            for key in ("C_AD_3", "C_AD_2", "Phi_phase", "Theta_topo"):
                s[key] = {kk: _r(vv) for kk, vv in s[key].items()}
            s["per_seed"] = [
                {
                    kk: (
                        _rs(vv)
                        if (isinstance(vv, float) and kk in _KEEP_SIGNIFICANT)
                        else (_r(vv) if isinstance(vv, float) else vv)
                    )
                    for kk, vv in row.items()
                }
                for row in s["per_seed"]
            ]
            rec["surrogates"] = s
        if rec["separation"] is not None:
            rec["separation"] = {
                k: (_r(v) if isinstance(v, float) else v)
                for k, v in rec["separation"].items()
            }
        objects_out[name] = rec

    blind_out = {
        k: {kk: (_r(vv) if isinstance(vv, float) else vv) for kk, vv in v.items()}
        for k, v in exp["adpc_v2_blind_spot"].items()
    }
    spec_out = {
        k: {
            kk: (
                _rs(vv)
                if (isinstance(vv, float) and kk in _KEEP_SIGNIFICANT)
                else (_r(vv) if isinstance(vv, float) else vv)
            )
            for kk, vv in v.items()
        }
        for k, v in exp["surrogate_spectrum_invariance"].items()
    }

    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "module": "adtc_v3_complexity",
        "meta": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "seed_policy": f"相位代理独立种子 seed={SURR_SEEDS[0]}..{SURR_SEEDS[-1]}（np.random.default_rng）",
            "elapsed_seconds": float(elapsed),
            "int_max_str_digits": int(sys.get_int_max_str_digits()),
            "dependencies": "Python 3.11 标准库 + NumPy（无 SciPy / PIL / matplotlib）",
        },
        "parameters": {
            "p": P,
            "vmax": VMAX,
            "steps": STEPS,
            "dt": DT,
            "sigma": SIGMA,
            "k_half": K_HALF,
            "n_surrogates": N_SURR,
            "surrogate_seeds": list(SURR_SEEDS),
            "band_edges_rel_kmax": list(BAND_EDGES),
            "k_max": _r(exp["k_max"]),
            "phi_w_corr": PHASE_W_CORR,
            "phi_w_ngrad": PHASE_W_NGRAD,
            "sigma0_topo": SIGMA0,
            "lifetime_min": LIFETIME_MIN,
            "topo_frag_weight": TOPO_FRAG_W,
            "object_names": list(OBJECT_NAMES),
            "structural_names": list(STRUCTURAL_NAMES),
            "formula": "C_AD^(3) = C_AD^(2) * Phi_phase * Theta_topo",
        },
        "metrics": {
            "C_AD_3": {n: _r(c3[n]) for n in OBJECT_NAMES},
            "C_AD_2": {n: _r(float(objs[n]["metrics"]["C_AD_2"])) for n in OBJECT_NAMES},
            "Phi_phase": {n: _r(float(objs[n]["metrics"]["Phi_phase"])) for n in OBJECT_NAMES},
            "Theta_topo": {n: _r(float(objs[n]["metrics"]["Theta_topo"])) for n in OBJECT_NAMES},
            "separation": {
                n: (
                    {
                        k: (_r(v) if isinstance(v, float) else v)
                        for k, v in objs[n]["separation"].items()
                    }
                    if objs[n]["separation"] is not None
                    else None
                )
                for n in OBJECT_NAMES
            },
            "adpc_v2_blind_spot": blind_out,
            "surrogate_spectrum_invariance": spec_out,
            "objects": objects_out,
        },
        "assertions": assertions,
        "all_passed": bool(n_pass == len(assertions)),
        "runtime_sec": float(elapsed),
        "assertions_summary": {
            "passed": n_pass,
            "total": len(assertions),
            "all_passed": bool(n_pass == len(assertions)),
        },
        "tables": {"header": header, "rows": rows},
    }

    _assert_json_finite(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False)
    # newline="\n" 禁止 Windows 文本模式把 \n 改写成 \r\n，使报告体积与实际字节数严格一致
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    size_kb = len(text.encode("utf-8")) / 1024.0
    print(f"已写入 {OUT_JSON}（{size_kb:.1f} KB，要求 < 400 KB）")
    print(f"总耗时: {elapsed:.2f} s")

    if size_kb >= 400.0:
        print("  [FAIL] JSON 体积超出 400 KB 上限")
        return 1
    return 0 if n_pass == len(assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
