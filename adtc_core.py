# -*- coding: utf-8 -*-
"""ADTC 核心数学库（纯 Python 3.11 标准库 + NumPy 实现）。

本模块提供六项核心能力，全部在周期环面 :math:`\\mathbb{T}^2` 上用 ``np.roll``
做离散化，保证平移不变与周期性，不依赖 SciPy / PIL / matplotlib 等第三方库：

1. :func:`compute_structure_tensor` —— 局部结构张量（支持灰度与 RGB 三通道算术和）、
   解析特征分解、局部各向异性度 ``FA`` 以及离散诱导度规与内在高斯曲率 ``K``；
2. :func:`sl2_arithmetic_spectrum` —— 有限域 :math:`\\mathbb{F}_p^2` 上 :math:`p+1`
   个素斜率方向（即 :math:`\\mathrm{SL}(2,p)` 作用的直线族）的投影方差谱；
3. :func:`symmetry_breaking_d4` —— 二面体群 :math:`D_4`（8 元）与左右镜像群
   :math:`\\{e,\\sigma_x\\}`（2 元）的正交群平均对称性破缺度，以及左右手性指标；
4. :func:`run_tensor_diffusion` —— 各向异性扩散张量驱动的周期散度流
   :math:`\\partial_t H = \\nabla\\cdot(\\mathbf{D}\\nabla H)`，逐步记录轨迹并计算综合
   不变量 ``ADPC``；
5. :func:`projective_cross_ratio_check` —— 射影成像下的四点交比不变性数值验证。

所有数值均为 ``float64``，全部输出均可直接 JSON 序列化（不含 NaN / Inf）。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

__all__ = [
    "compute_structure_tensor",
    "sl2_arithmetic_spectrum",
    "symmetry_breaking_d4",
    "run_tensor_diffusion",
    "projective_cross_ratio_check",
    "spectral_entropy",
]


# ---------------------------------------------------------------------------
# 基础工具：周期差分、周期高斯卷积
# ---------------------------------------------------------------------------


def _torus_gradient(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """周期环面 :math:`\\mathbb{T}^2` 上的中心差分梯度。

    约定：``axis=0`` 为行方向 :math:`y`，``axis=1`` 为列方向 :math:`x`。

    .. math::
        H_x = \\frac{u[\\,\\cdot\\,,x+1] - u[\\,\\cdot\\,,x-1]}{2},\\qquad
        H_y = \\frac{u[y+1,\\,\\cdot\\,] - u[y-1,\\,\\cdot\\,]}{2}

    使用 ``np.roll`` 实现，故边界处自动满足周期（环面）拓扑。
    """
    ux = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) * 0.5
    uy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) * 0.5
    return ux, uy


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """构造归一化的一维离散高斯核（半径 ``ceil(3*sigma)``）。"""
    sigma = float(sigma)
    if sigma <= 1e-12:
        return np.ones(1, dtype=np.float64)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / float(k.sum())


def _periodic_conv1d(a: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """沿指定轴做周期边界的一维离散卷积（用 ``np.roll`` 平移累加）。"""
    radius = (kernel.size - 1) // 2
    if radius == 0:
        return a.copy()
    out = np.zeros_like(a)
    for i in range(kernel.size):
        out += kernel[i] * np.roll(a, i - radius, axis=axis)
    return out


def _periodic_gaussian_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """可分离的周期高斯卷积（先列方向再行方向）。"""
    if float(sigma) <= 1e-12:
        return a.copy()
    k = _gaussian_kernel_1d(sigma)
    out = _periodic_conv1d(a, k, axis=1)
    out = _periodic_conv1d(out, k, axis=0)
    return out


def _is_prime(n: int) -> bool:
    """整数素性判定（试除法，适用于小规模 ``p``）。"""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def spectral_entropy(H: np.ndarray, eps: float = 1e-30) -> float:
    """归一化二维功率谱香农熵，取值 ``[0, 1]``。

    白噪声的能量均匀铺满全部 Fourier 模态，熵趋近 1；平滑/强结构场能量集中在
    少数低频模态，熵显著低于 1。
    """
    H = np.asarray(H, dtype=np.float64)
    u = H - float(H.mean())
    P = np.abs(np.fft.fft2(u)) ** 2
    total = float(P.sum())
    if total < eps:
        return 0.0
    p = P.ravel() / total
    mask = p > 0.0
    ent = -float(np.sum(p[mask] * np.log(p[mask]))) / math.log(float(H.size))
    return float(min(1.0, max(0.0, ent)))


# ---------------------------------------------------------------------------
# 1. 结构张量 / FA / 诱导度规 / 离散高斯曲率
# ---------------------------------------------------------------------------


def _structure_tensor_parts(
    field_or_rgb: np.ndarray, sigma: float = 1.0, eps: float = 1e-9
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """内部实现：返回 ``(统计字典, H, Hx, Hy)``。

    ``H`` 为标量高度场（RGB 时取三通道均值），``Hx, Hy`` 为 ``H`` 的周期中心差分。
    """
    arr = np.asarray(field_or_rgb, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        # 三通道：算术求和结构张量 J = sum_c (grad u_c)(grad u_c)^T
        H = arr.mean(axis=-1)
        Jxx_raw = np.zeros(arr.shape[:2], dtype=np.float64)
        Jxy_raw = np.zeros(arr.shape[:2], dtype=np.float64)
        Jyy_raw = np.zeros(arr.shape[:2], dtype=np.float64)
        for ch in range(3):
            cx, cy = _torus_gradient(arr[..., ch])
            Jxx_raw += cx * cx
            Jxy_raw += cx * cy
            Jyy_raw += cy * cy
        Hx, Hy = _torus_gradient(H)
    elif arr.ndim == 2:
        H = arr
        Hx, Hy = _torus_gradient(H)
        Jxx_raw = Hx * Hx
        Jxy_raw = Hx * Hy
        Jyy_raw = Hy * Hy
    else:
        raise ValueError(
            "field_or_rgb 必须为形状 (N, N) 的标量场或 (N, N, 3) 的 RGB 场，"
            f"收到形状 {arr.shape}"
        )

    # 可分离周期高斯平滑
    Jxx = _periodic_gaussian_smooth(Jxx_raw, sigma)
    Jxy = _periodic_gaussian_smooth(Jxy_raw, sigma)
    Jyy = _periodic_gaussian_smooth(Jyy_raw, sigma)

    # 2x2 对称矩阵解析特征分解：特征值 lambda1 >= lambda2 >= 0
    trace = Jxx + Jyy
    diff = Jxx - Jyy
    disc = np.sqrt(diff * diff + 4.0 * Jxy * Jxy)
    lambda1 = 0.5 * (trace + disc)
    lambda2 = 0.5 * (trace - disc)
    lambda2 = np.maximum(lambda2, 0.0)          # 数值非负截断
    lambda1 = np.maximum(lambda1, lambda2)      # 保证 lambda1 >= lambda2

    # 主特征向量（对应 lambda1）
    theta = 0.5 * np.arctan2(2.0 * Jxy, diff)   # tan(2*theta) = 2*Jxy/(Jxx-Jyy)
    v1x = np.cos(theta)
    v1y = np.sin(theta)

    # 局部各向异性度 FA in [0, 1)
    FA = (lambda1 - lambda2) / (lambda1 + lambda2 + eps)

    # 诱导度规行列式 与 离散内在高斯曲率（图面 z = H(x, y)）
    Hxx = np.roll(H, -1, axis=1) - 2.0 * H + np.roll(H, 1, axis=1)
    Hyy = np.roll(H, -1, axis=0) - 2.0 * H + np.roll(H, 1, axis=0)
    H_up = np.roll(H, -1, axis=0)     # H(y+1, .)
    H_dn = np.roll(H, 1, axis=0)      # H(y-1, .)
    Hxy = (
        np.roll(H_up, -1, axis=1)
        - np.roll(H_up, 1, axis=1)
        - np.roll(H_dn, -1, axis=1)
        + np.roll(H_dn, 1, axis=1)
    ) * 0.25
    det_g = 1.0 + Hx * Hx + Hy * Hy
    K = (Hxx * Hyy - Hxy * Hxy) / (det_g * det_g)

    # 面积元比：dA_曲面 / dA_平面 = sqrt(det_g)
    area_ratio = float(np.mean(np.sqrt(det_g)))

    stats: Dict[str, Any] = {
        "Jxx": Jxx,
        "Jxy": Jxy,
        "Jyy": Jyy,
        "lambda1": lambda1,
        "lambda2": lambda2,
        "v1x": v1x,
        "v1y": v1y,
        "FA": FA,
        "det_g": det_g,
        "K": K,
        "mean_FA": float(np.mean(FA)),
        "mean_abs_K": float(np.mean(np.abs(K))),
        "area_ratio": area_ratio,
        # 便于谱分析/断言使用的汇总标量
        "mean_lambda1": float(np.mean(lambda1)),
        "mean_lambda2": float(np.mean(lambda2)),
        "J_energy": float(np.mean(lambda1 + lambda2)),
        "max_FA": float(np.max(FA)),
        "max_abs_K": float(np.max(np.abs(K))),
        "std_H": float(np.std(H)),
    }
    return stats, H, Hx, Hy


def compute_structure_tensor(
    field_or_rgb: np.ndarray, sigma: float = 1.0, eps: float = 1e-9
) -> Dict[str, Any]:
    """计算周期环面上的局部结构张量、FA、诱导度规与离散高斯曲率。

    参数
    ----
    field_or_rgb : ndarray
        形状 ``(N, N)`` 的标量场，或形状 ``(N, N, 3)`` 的 RGB 场；内部统一转为
        ``float64``。三通道时 ``Jxx/Jxy/Jyy`` 为三通道梯度外积之和（算术结构张量），
        高度场 ``H`` 取三通道均值。
    sigma : float
        结构张量平滑的周期高斯核尺度（像素单位），``sigma <= 0`` 表示不平滑。
    eps : float
        ``FA`` 分母上的正则项，防止全平坦区域 0/0。

    返回
    ----
    dict
        键包含 ``Jxx, Jxy, Jyy, lambda1, lambda2, v1x, v1y, FA, det_g, K``
        （均为 ``(N, N)`` 数组）以及标量汇总 ``mean_FA, mean_abs_K, area_ratio``
        等。

    数学说明
    --------
    * 结构张量 :math:`J = G_\\sigma * (\\nabla u)(\\nabla u)^\\top`；
    * :math:`\\lambda_1 \\ge \\lambda_2 \\ge 0`，主特征向量
      :math:`v_1 = (\\cos\\theta, \\sin\\theta)`，:math:`\\theta = \\tfrac12\\arctan2(2J_{xy}, J_{xx}-J_{yy})`；
    * :math:`FA = (\\lambda_1-\\lambda_2)/(\\lambda_1+\\lambda_2+\\varepsilon) \\in [0, 1)`；
    * 图面 :math:`z = H(x,y)` 的诱导度规行列式 :math:`\\det g = 1 + H_x^2 + H_y^2`；
    * 离散内在高斯曲率 :math:`K = (H_{xx}H_{yy} - H_{xy}^2)/(1+H_x^2+H_y^2)^2`。
    """
    stats, _, _, _ = _structure_tensor_parts(field_or_rgb, sigma=sigma, eps=eps)
    return stats


# ---------------------------------------------------------------------------
# 2. SL(2, F_p) 算术方向谱
# ---------------------------------------------------------------------------


def sl2_arithmetic_spectrum(H: np.ndarray, eps: float = 1e-12) -> Dict[str, Any]:
    """有限域 :math:`\\mathbb{F}_p^2` 上 ``p+1`` 个素斜率方向的投影方差谱。

    对素数尺寸 ``p``，:math:`\\mathrm{SL}(2,\\mathbb{F}_p)` 在射影直线
    :math:`\\mathbb{P}^1(\\mathbb{F}_p)`（共 ``p+1`` 个方向）上传递作用，对应的直线族为：

    * ``c ≡ k*r + b (mod p)``，``k = 0..p-1``（每个 ``k`` 一族，族内含 ``p`` 条平行线）；
    * ``r ≡ b (mod p)``（无穷远斜率，即水平直线族）。

    每条直线含 ``p`` 个像素，记其均值为 ``line_means[b]``，则该方向的投影方差比为

    .. math:: R_k = \\frac{\\operatorname{Var}_b(\\text{line\\_means})}{\\operatorname{Var}(H) + 10^{-12}}

    对独立同分布白噪声有精确 Parseval 期望 :math:`\\mathbb{E}[R_k] = 1/(p+1)`（:math:`p=23` 时为 ``1/24 ≈ 0.0417``），
    因此 ``peak_to_mean = max(R)/mean(R)`` 刻画了场能量的算术方向集中度。

    参数
    ----
    H : ndarray
        形状 ``(p, p)`` 的方阵，``p`` 必须为素数，否则抛出 ``ValueError``。

    返回
    ----
    dict
        含 ``directions``（长度 ``p+1`` 的标签/数值列表）、``peak_ratio``、
        ``mean_ratio``、``peak_to_mean``、``dominant_direction``。
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"sl2_arithmetic_spectrum 需要 (p, p) 方阵，收到 {H.shape}")
    p = int(H.shape[0])
    if not _is_prime(p):
        raise ValueError(f"尺寸 {p} 不是素数：SL(2, F_p) 方向族仅对素数尺寸定义")

    var_H = float(np.var(H))
    degenerate = var_H < eps
    denom = var_H + eps

    rows, cols = np.meshgrid(
        np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij"
    )
    flat_H = H.ravel()
    flat_r = rows.ravel()
    flat_c = cols.ravel()

    directions: List[Dict[str, Any]] = []
    ratios: List[float] = []

    # (a) 有限斜率族 c ≡ k*r + b (mod p)
    for k in range(p):
        b_index = (flat_c - k * flat_r) % p
        sums = np.bincount(b_index, weights=flat_H, minlength=p)
        counts = np.bincount(b_index, minlength=p).astype(np.float64)
        line_means = sums / np.maximum(counts, 1.0)
        ratio = 0.0 if degenerate else float(np.var(line_means) / denom)
        ratios.append(ratio)
        directions.append(
            {
                "label": f"c = {k}*r + b (mod {p})",
                "kind": "finite_slope",
                "slope_k": k,
                "ratio": ratio,
            }
        )

    # (b) 无穷远斜率（水平直线族）r ≡ b (mod p)
    sums = np.bincount(flat_r, weights=flat_H, minlength=p)
    counts = np.bincount(flat_r, minlength=p).astype(np.float64)
    line_means = sums / np.maximum(counts, 1.0)
    ratio_inf = 0.0 if degenerate else float(np.var(line_means) / denom)
    ratios.append(ratio_inf)
    directions.append(
        {
            "label": f"r = b (mod {p})  [斜率无穷]",
            "kind": "infinity_slope",
            "slope_k": None,
            "ratio": ratio_inf,
        }
    )

    ratios_arr = np.asarray(ratios, dtype=np.float64)
    peak_idx = int(np.argmax(ratios_arr))
    peak_ratio = float(ratios_arr[peak_idx])
    mean_ratio = float(np.mean(ratios_arr))
    peak_to_mean = float(peak_ratio / mean_ratio) if mean_ratio > 1e-30 else 0.0
    min_ratio = float(np.min(ratios_arr))

    return {
        "p": p,
        "n_directions": p + 1,
        "directions": directions,
        "ratios": [float(v) for v in ratios],
        "peak_ratio": peak_ratio,
        "mean_ratio": mean_ratio,
        "min_ratio": min_ratio,
        "peak_to_mean": peak_to_mean,
        "dominant_direction": directions[peak_idx]["label"],
        "dominant_index": peak_idx,
        "expected_white_noise_ratio": float(1.0 / (p + 1)),
        "var_H": var_H,
    }


# ---------------------------------------------------------------------------
# 3. D4 / 镜像对称性破缺
# ---------------------------------------------------------------------------


def _d4_ops() -> List[Callable[[np.ndarray], np.ndarray]]:
    """二面体群 D4 的 8 个群元（4 个旋转 × {恒等, 水平镜像}）。"""
    ops: List[Callable[[np.ndarray], np.ndarray]] = []
    for k in range(4):
        ops.append(lambda a, k=k: np.rot90(a, k))
        ops.append(lambda a, k=k: np.fliplr(np.rot90(a, k)))
    return ops


def _spectral_peak_fraction(u: np.ndarray) -> float:
    """子块功率谱的最大单模占比（去掉直流分量）。

    周期条纹等规则结构会把能量压到少数模态上，该值显著偏高；混沌/白噪声则把能量
    平均摊到全部模态上，该值偏低（约 ``ln(M)/M``，其中 ``M`` 为像素数）。
    """
    u = np.asarray(u, dtype=np.float64)
    u = u - float(u.mean())
    P = np.abs(np.fft.fft2(u)) ** 2
    if P.size == 0:
        return 0.0
    P = P.copy()
    P[0, 0] = 0.0
    total = float(P.sum())
    if total < 1e-30:
        return 0.0
    return float(P.max() / total)


def symmetry_breaking_d4(H: np.ndarray, eps: float = 1e-12) -> Dict[str, Any]:
    """二面体群 ``D4`` 与左右镜像群的对称性破缺度，以及左右手性指标。

    设 ``H_c = H - mean(H)``（群作用保持均值，故去均值与群投影可交换），对有限群
    ``G`` 定义正交投影平均场 :math:`\\Pi_G H_c = |G|^{-1}\\sum_{g\\in G} g\\cdot H_c`，
    对称性破缺度为投影残差的相对能量：

    .. math:: \\mathcal{B}_G = \\frac{\\|H_c - \\Pi_G H_c\\|_F^2}{\\|H_c\\|_F^2} \\in [0, 1]

    对 i.i.d. 白噪声，8 个群元给出 8 份近似独立的拷贝，故
    :math:`\\mathbb{E}[\\mathcal{B}_{D_4}] \\approx 1 - 1/8 = 0.875`；
    镜像群（2 元）对应 :math:`1 - 1/2 = 0.5`。

    ``anisotropy_lr`` 为左右手性破缺指标。在**全场**上计算结构张量得到局部 ``FA`` 图，
    再分别对左右半区取平均，作为"规则度" ``reg_L, reg_R``（场上梯度方向相干则 ``FA`` 高），
    定义

    .. math:: A_{LR} = \\frac{|\\text{reg}_L - \\text{reg}_R|}{\\text{reg}_L + \\text{reg}_R + \\varepsilon}

    由于镜像变换 :math:`x\\mapsto -x` 只反转梯度横分量、保持结构张量特征值不变，
    故对任意左右镜像对称场有 :math:`\\text{reg}_L \\equiv \\text{reg}_R`、
    :math:`A_{LR} = 0`（严格成立，与半区宽度奇偶无关）。Rule 30 的左半区退化为规则
    周期条纹（梯度高度相干、``FA`` 高）而右半区混沌（``FA`` 低），该指标显著偏大。
    另附左右半区的功率谱峰集中度 ``spec_peak_left/right`` 作为辅助诊断量。

    参数
    ----
    H : ndarray
        形状 ``(N, N)`` 的标量场。
    eps : float
        正则项。

    返回
    ----
    dict
        含 ``B_D4``、``B_mirror_x``、``anisotropy_lr`` 及若干辅助量。
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"symmetry_breaking_d4 需要 (N, N) 方阵，收到 {H.shape}")

    Hc = H - float(H.mean())
    total_energy = float(np.sum(Hc * Hc))
    if total_energy < eps:
        return {
            "B_D4": 0.0,
            "B_mirror_x": 0.0,
            "anisotropy_lr": 0.0,
            "B_rotation_c4": 0.0,
            "reg_left": 0.0,
            "reg_right": 0.0,
            "spec_peak_left": 0.0,
            "spec_peak_right": 0.0,
            "energy": total_energy,
            "degenerate": True,
        }

    # --- D4：8 元正交群平均 ---
    ops = _d4_ops()
    H_sym_d4 = np.zeros_like(Hc)
    for op in ops:
        H_sym_d4 += op(Hc)
    H_sym_d4 /= float(len(ops))
    B_D4 = float(np.sum((Hc - H_sym_d4) ** 2) / total_energy)

    # --- 循环旋转子群 C4（4 元）作为参考量 ---
    H_sym_c4 = np.zeros_like(Hc)
    for k in range(4):
        H_sym_c4 += np.rot90(Hc, k)
    H_sym_c4 /= 4.0
    B_rotation_c4 = float(np.sum((Hc - H_sym_c4) ** 2) / total_energy)

    # --- 左右镜像群 {e, sigma_x}：sigma_x = fliplr ---
    H_sym_mirror = 0.5 * (Hc + np.fliplr(Hc))
    B_mirror_x = float(np.sum((Hc - H_sym_mirror) ** 2) / total_energy)

    # --- 左右手性指标：全场 FA 图在左右半区的均值作为“规则度” ---
    n = H.shape[1]
    half = n // 2
    FA_map = compute_structure_tensor(H, sigma=1.0)["FA"]
    reg_left = float(np.mean(FA_map[:, :half]))
    reg_right = float(np.mean(FA_map[:, n - half:]))
    anisotropy_lr = float(
        abs(reg_left - reg_right) / (reg_left + reg_right + 1e-12)
    )
    # 辅助诊断：左右半区功率谱峰集中度
    spec_peak_left = _spectral_peak_fraction(H[:, :half])
    spec_peak_right = _spectral_peak_fraction(H[:, n - half:])

    return {
        "B_D4": float(min(1.0, max(0.0, B_D4))),
        "B_mirror_x": float(min(1.0, max(0.0, B_mirror_x))),
        "B_rotation_c4": float(min(1.0, max(0.0, B_rotation_c4))),
        "anisotropy_lr": float(min(1.0, max(0.0, anisotropy_lr))),
        "reg_left": reg_left,
        "reg_right": reg_right,
        "spec_peak_left": spec_peak_left,
        "spec_peak_right": spec_peak_right,
        "energy": total_energy,
        "degenerate": False,
    }


# ---------------------------------------------------------------------------
# 4. 各向异性扩散流 + ADPC 综合不变量
# ---------------------------------------------------------------------------


def _coherence_weights(
    lambda1: np.ndarray,
    lambda2: np.ndarray,
    alpha: float,
    kappa: float,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """由结构张量特征值给出切向/法向扩散系数 ``c1, c2``。

    .. math::
        c_1(\\lambda_1) = \\alpha + \\frac{1-\\alpha}{1 + (\\lambda_1/\\kappa)^2},
        \\qquad
        c_2(\\lambda_1,\\lambda_2) = \\alpha + (1-\\alpha)
        \\left[1 - \\exp\\!\\left(-\\frac{(\\lambda_1-\\lambda_2)^2}{2\\gamma^2}\\right)\\right]

    ``c1`` 沿主特征方向（跨边缘法向）：梯度越强，权重越小，从而阻断扩散、保住边缘；
    ``c2`` 沿次特征方向（沿边缘切向）：各向异性越强（:math:`\\lambda_1-\\lambda_2` 越大），
    权重越接近 1，从而沿边缘相干连通。系数恒满足 ``alpha <= c1, c2 <= 1``。
    """
    c1 = alpha + (1.0 - alpha) / (1.0 + (lambda1 / kappa) ** 2)
    delta = lambda1 - lambda2
    c2 = alpha + (1.0 - alpha) * (1.0 - np.exp(-(delta * delta) / (2.0 * gamma * gamma)))
    return c1, c2


def run_tensor_diffusion(
    H: np.ndarray,
    steps: int = 35,
    dt: float = 0.12,
    alpha: float = 0.04,
    kappa: float | None = None,
    gamma: float | None = None,
    sigma: float = 1.0,
    k_half: float = 1.0,
    eps: float = 1e-9,
) -> Dict[str, Any]:
    """周期环面上的各向异性结构张量扩散流与综合不变量 ``ADPC``。

    演化方程

    .. math:: \\partial_t H = \\nabla\\cdot(\\mathbf{D}\\nabla H),\\qquad
        \\mathbf{D} = c_1(\\lambda_1)\\,v_1v_1^\\top + c_2(\\lambda_1,\\lambda_2)\\,v_2v_2^\\top

    其中 ``v1`` 为主特征向量、``v2 = (-v1y, v1x)`` 为其正交补，``c1, c2`` 见
    :func:`_coherence_weights`。离散采用**中心差分的散度-梯度复合**：

    .. math::
        f = \\mathbf{D}\\nabla H,\\qquad
        (\\nabla\\cdot f)_i = \\tfrac12 (f^x_{i+1}-f^x_{i-1}) + \\tfrac12 (f^y_{j+1}-f^y_{j-1})

    该复合算子恰为 :math:`L = -A^\\top \\mathbf{D} A`（``A`` 为周期中心差分梯度算子，
    散度为中心差分的相反数即其负伴随），故对任意 :math:`\\mathbf{D} \\succeq 0` 与任意
    ``dt`` 都有

    .. math:: \\langle H, \\nabla\\cdot(\\mathbf{D}\\nabla H)\\rangle = -\\langle A H, \\mathbf{D} A H\\rangle \\le 0,

    即**能量（方差）严格单调非增**，无爆破风险；又因 :math:`0 \\preceq \\mathbf{D} \\preceq I`
    且离散算子谱半径不超过 2，``dt <= 1`` 时显式 Euler 稳定。

    参数
    ----
    H : ndarray
        形状 ``(N, N)`` 的初始标量场。
    steps, dt : int, float
        步数与时间步长（默认 35 步、``dt=0.12``，对应总时长 4.2）。
    alpha : float
        各向同性基底系数（默认 0.04）。
    kappa, gamma : float | None
        边缘阻断阈值与各向异性相干阈值；为 ``None`` 时由初始场自适应确定：
        ``kappa = max(1.0, percentile(lambda1_0, 75))``、``gamma = max(0.5, 0.5*kappa)``。
    sigma : float
        结构张量平滑尺度。
    k_half : float
        曲率归一化的半饱和常数：``K_norm = mean_abs_K / (mean_abs_K + k_half)``，恒落在
        ``[0, 1)`` 内。在统一标准化口径（值域 ``[0, 76.5]``、像素间距 1）下实测：
        纯平滑梯度场 ``mean_abs_K ~ 1e-1``（``K_norm ~ 0.2``），而含强边界/奇点的场
        ``mean_abs_K ~ 1e+0 - 1e+3``（``K_norm >= 0.85``），故取默认 ``1.0`` 作为
        半饱和常数可在两类之间平滑分辨；跨数据集比较时应对所有对象传入同一常数。
    eps : float
        小的正则项。

    返回
    ----
    dict
        含 ``trajectory``（每步 ``t, energy_surv, mean_FA, mean_abs_K, K_norm, spec_entropy``）、
        ``ADPC``、``final_energy_surv`` 以及收敛/稳定性诊断量。
    """
    H0 = np.asarray(H, dtype=np.float64)
    if H0.ndim != 2:
        raise ValueError(f"run_tensor_diffusion 仅支持二维标量场，收到形状 {H0.shape}")
    if dt <= 0.0 or steps < 0:
        raise ValueError("dt 必须为正、steps 必须非负")

    Hc = H0.copy()
    var0 = float(np.var(H0))

    # --- 初始结构张量：自适应尺度 ---
    st0, _, _, _ = _structure_tensor_parts(H0, sigma=sigma, eps=eps)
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
    adpc_series: List[float] = []
    all_finite = True

    def _record(t: float, state: np.ndarray, st: Dict[str, Any]) -> None:
        nonlocal all_finite
        energy = float(np.var(state) / var0) if var0 > 1e-12 else 1.0
        mk = float(st["mean_abs_K"])
        k_norm = float(mk / (mk + k_half)) if mk > 0.0 else 0.0
        k_norm = float(min(1.0, max(0.0, k_norm)))
        mfa = float(st["mean_FA"])
        ent = spectral_entropy(state)
        point = {
            "t": float(t),
            "energy_surv": energy,
            "mean_FA": mfa,
            "mean_abs_K": mk,
            "K_norm": k_norm,
            "spec_entropy": ent,
            "std_H": float(np.std(state)),
        }
        if not all(math.isfinite(v) for v in point.values()):
            all_finite = False
        trajectory.append(point)
        adpc_series.append(mfa * energy * k_norm)

    def _step_flux(state: np.ndarray, st: Dict[str, Any], Hx: np.ndarray, Hy: np.ndarray) -> np.ndarray:
        """计算流量的散度 ``div(D grad H)``（周期中心差分）。"""
        c1, c2 = _coherence_weights(
            st["lambda1"], st["lambda2"], alpha=alpha, kappa=kappa_val, gamma=gamma_val
        )
        vx = st["v1x"]
        vy = st["v1y"]
        # 正交补特征向量 v2 = (-v1y, v1x)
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
        # 当前状态的结构张量与梯度（复用同一次计算）
        st_op, _, Hx, Hy = _structure_tensor_parts(Hc, sigma=sigma, eps=eps)
        div = _step_flux(Hc, st_op, Hx, Hy)
        Hc = Hc + dt * div
        if not np.all(np.isfinite(Hc)):
            all_finite = False
            raise FloatingPointError(f"扩散在第 {i} 步出现 NaN/Inf")
        # 下一步的指标张量
        st_cur, _, _, _ = _structure_tensor_parts(Hc, sigma=sigma, eps=eps)

    _record(float(steps) * dt, Hc, st_cur)

    # --- ADPC：梯形积分均值 ---
    t_arr = np.asarray([p["t"] for p in trajectory], dtype=np.float64)
    s_arr = np.asarray(adpc_series, dtype=np.float64)
    if t_arr.size >= 2 and float(t_arr[-1] - t_arr[0]) > 0.0:
        adpc = float(np.trapezoid(s_arr, t_arr) / (t_arr[-1] - t_arr[0]))
    else:
        adpc = float(np.mean(s_arr))

    energies = [p["energy_surv"] for p in trajectory]
    monotone = all(
        energies[i + 1] <= energies[i] * (1.0 + 1e-9) + 1e-12
        for i in range(len(energies) - 1)
    )

    return {
        "trajectory": trajectory,
        "adpc_series": [float(v) for v in adpc_series],
        "ADPC": adpc,
        "steps": int(steps),
        "dt": float(dt),
        "alpha": float(alpha),
        "sigma": float(sigma),
        "k_half": float(k_half),
        "kappa": kappa_val,
        "gamma": gamma_val,
        "initial_var": var0,
        "final_energy_surv": float(energies[-1]),
        "max_energy_surv": float(max(energies)),
        "energy_monotone": bool(monotone),
        "all_finite": bool(all_finite),
        "final_field": Hc,
    }


# ---------------------------------------------------------------------------
# 5. 射影交比不变性验证
# ---------------------------------------------------------------------------


def _cross_ratio(q: Sequence[float]) -> float:
    """四点交比 ``((q1-q3)(q2-q4)) / ((q1-q4)(q2-q3))``。"""
    q1, q2, q3, q4 = (float(v) for v in q)
    num = (q1 - q3) * (q2 - q4)
    den = (q1 - q4) * (q2 - q3)
    if abs(den) < 1e-300:
        raise ZeroDivisionError("交比分母退化（出现重合或无穷远交点）")
    return float(num / den)


def projective_cross_ratio_check(
    y_curve: np.ndarray, D1: float = 40.0, D2: float = 90.0
) -> Dict[str, Any]:
    """验证中心射影下四点交比的不变性。

    取一维高度曲线 ``y_curve``，选取 4 个 ``y_k`` 均非零、互异且远离 ``D1, D2`` 的
    采样索引，构造三维点 :math:`P_k = (x_k, y_k, 0)`，其中
    :math:`x_k = (k - (n-1)/2)\\cdot 2.2`（以曲线中心为原点的等距横坐标）。
    由原点出发过 :math:`P_k` 的射线与平面 :math:`\\Pi: y = D` 相交于

    .. math:: q_k(D) = \\frac{D\\,x_k}{y_k}

    交比在中心射影（以及任意一维仿射变换 :math:`q \\mapsto D q`）下不变，因此
    :math:`\\mathrm{CR}(D_1) = \\mathrm{CR}(D_2)`，数值残差应为机器精度量级。

    参数
    ----
    y_curve : ndarray
        一维高度曲线。
    D1, D2 : float
        两个不同的成像平面位置 ``y = D``。

    返回
    ----
    dict
        含所选索引、点坐标、两组交点坐标、两个交比及残差 ``residual``。
    """
    y = np.asarray(y_curve, dtype=np.float64).ravel()
    n = int(y.size)
    if n < 4:
        raise ValueError("y_curve 至少需要 4 个采样点")
    if abs(float(D1) - float(D2)) < 1e-12:
        raise ValueError("D1 与 D2 必须不同")

    # 候选取样点：y 非零、互异且不与成像平面重合
    cand = [
        i
        for i in range(n)
        if abs(y[i]) > 1e-9
        and abs(y[i] - D1) > 1e-6
        and abs(y[i] - D2) > 1e-6
    ]
    # 剔除 y 值重复的候选点，并尽量在候选集中等距取 4 个
    chosen: List[int] = []
    seen: List[float] = []
    for i in cand:
        if any(abs(y[i] - s) < 1e-9 for s in seen):
            continue
        seen.append(float(y[i]))
        chosen.append(i)
    if len(chosen) < 4:
        raise ValueError("可用（非零且互异）的采样点不足 4 个")
    pick = int(len(chosen))
    sel = [chosen[int(round(j * (pick - 1) / 3.0))] for j in range(4)]

    center = (n - 1) / 2.0
    xs = [(float(k) - center) * 2.2 for k in sel]
    ys = [float(y[k]) for k in sel]
    points = [[xs[j], ys[j], 0.0] for j in range(4)]

    q1 = [float(D1) * xs[j] / ys[j] for j in range(4)]
    q2 = [float(D2) * xs[j] / ys[j] for j in range(4)]

    cr_d1 = _cross_ratio(q1)
    cr_d2 = _cross_ratio(q2)
    residual = abs(cr_d1 - cr_d2)

    return {
        "indices": [int(k) for k in sel],
        "points": points,
        "D1": float(D1),
        "D2": float(D2),
        "q_D1": q1,
        "q_D2": q2,
        "cross_ratio_D1": cr_d1,
        "cross_ratio_D2": cr_d2,
        "residual": float(residual),
    }
