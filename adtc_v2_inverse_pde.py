# -*- coding: utf-8 -*-
"""ADTC v2 —— 有限域离散断层精确逆变换 / 欠定 POCS-ADTC 重构 / 双零点三角重构
与 2D 非线性 PDE（粘性 Burgers 激波陡化、Swift–Hohenberg Turing 斑图）实验。

运行方式::

    python adtc_v2_inverse_pde.py

产出 ``inverse_pde_results.json``（零 NaN/Inf，体积 < 400 KB）。

实验 3（问题 3）：有限域 :math:`\\mathbb{F}_{23}^2` 离散断层
  1. 算术 Radon 正变换 :func:`sl2_radon_forward` 与闭式精确逆变换
     :func:`sl2_radon_exact_inverse`；
  2. 欠定视角重构对比：最小范数反投影基线 :func:`min_norm_backproj` 与新算法
     :func:`pocs_adtc_reconstruct`（频域数据保真投影 + 各向异性扩散张量平滑交替）；
  3. 双零点对极三维三角重构 :func:`dual_zero_point_reconstruct`。

实验 4（问题 4）：2D 非线性 PDE
  1. 2D 粘性 Burgers 激波陡化（守恒型 Rusanov 通量 + 周期边界）；
  2. 2D Swift–Hohenberg Turing 斑图（半隐式伪谱步进）。

依赖：仅 Python 3.11 标准库 + NumPy；基础算子复用 ``adtc_core`` 与 ``run_benchmarks``。
所有场统一采用素数尺寸 ``p = 23`` 的周期环面（SL(2, F_p) 方向族要求 p 为素数）。
"""

from __future__ import annotations

import json
import math
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from adtc_core import (
    _coherence_weights,
    _structure_tensor_parts,
    _torus_gradient,
    compute_structure_tensor,
    sl2_arithmetic_spectrum,
    spectral_entropy,
    symmetry_breaking_d4,
)
from run_benchmarks import (
    gen_random_white_noise,
    gen_shock_vortex_field,
    gen_structured_scene,
    gen_ulam_prime_spiral,
    is_prime_int,
    normalize_field,
)

# ---------------------------------------------------------------------------
# 全局口径
# ---------------------------------------------------------------------------

P: int = 23                     # 素数网格尺寸（23x23 = 529 像素）
VMAX: float = 76.5              # 统一值域上界（与 v1.0 口径一致）
K_LIST: List[int] = [2, 4, 6, 8, 12, 16, 24]     # 欠定视角数
SNAPSHOT_KS: List[int] = [4, 8, 12, 24]          # 保存快照的视角数
SNAPSHOT_FIELDS: List[str] = ["shock_vortex_field", "structured_scene"]
POCS_STEPS: int = 45            # POCS-ADTC 迭代步数
POCS_DT: float = 0.08           # 各向异性扩散步长
POCS_ALPHA: float = 0.04        # 各向同性基底系数
POCS_SIGMA: float = 0.6         # 结构张量平滑尺度（23x23 小网格上取较小值以锐化边缘定位）
POCS_KAPPA: float = 1.0         # 跨边缘扩散阻断阈值（强边缘阻断）
POCS_GAMMA: float = 0.5         # 切向相干扩散阈值
FIELD_NAMES: List[str] = [
    "shock_vortex_field",
    "structured_scene",
    "ulam_prime_spiral",
    "random_white_noise",
]
OUT_JSON: str = "inverse_pde_results.json"
MAX_JSON_BYTES: int = 400 * 1024  # 结果文件体积上限

# 实验 4 参数
BURGERS_REF: int = 6            # 细网格加密倍数（细网格 138x138，降采样到 23x23）
BURGERS_NU: float = 0.004       # 运动粘性
BURGERS_T_END: float = 0.4      # 演化总时长（激波约在 t≈0.1 形成，之后耗散）
BURGERS_CFL: float = 0.25       # CFL 数
N_FRAMES: int = 40              # 两个 PDE 实验的均匀采样帧数
SH_L: float = 3.0               # Swift–Hohenberg 域长 ℓ = 2πL（临界波数 k_c = 1）
SH_R: float = 0.7               # 控制参数 r
SH_DT: float = 0.05             # 半隐式步长
SH_STEPS_PER_FRAME: int = 10    # 每帧子步数
SH_AMP: float = 1e-3            # 初始随机扰动幅度
SH_SEED: int = 20240611         # 初始扰动随机种子
SH_CUT: int = 5                 # 谱截断 |m| <= 5（三次非线性精确去混叠的 1/2 规则）

# 双零点三角重构参数
DZ_SCALE: float = 15.0
DZ_CENTER: Tuple[float, float, float] = (11.5, 11.5, 40.0)
DZ_O1: Tuple[float, float, float] = (0.0, 0.0, 0.0)
DZ_O2: Tuple[float, float, float] = (23.0, 0.0, 0.0)
DZ_PLANE: float = 90.0          # 成像平面 z = D


# ---------------------------------------------------------------------------
# 工具：JSON 安全化与紧凑序列化
# ---------------------------------------------------------------------------


def _py(obj: Any) -> Any:
    """递归把 numpy 标量 / 数组转换为纯 Python 对象（供 json 序列化）。"""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _py(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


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


def _numeric_depth(obj: Any) -> int:
    """若对象是"形状统一的纯数值嵌套列表"则返回其嵌套深度，否则返回 -1。"""
    if isinstance(obj, bool):
        return -1
    if isinstance(obj, (int, float)):
        return 0
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return -1
        depths = [_numeric_depth(v) for v in obj]
        if any(d < 0 for d in depths):
            return -1
        if len(set(depths)) != 1:
            return -1
        return depths[0] + 1
    return -1


def _dumps(obj: Any, level: int = 0, indent: int = 2) -> str:
    """结构化 JSON 序列化：字典/列表逐行缩进，纯数值数组单行紧凑输出。

    这样既保持可读性，又把 40 帧 x 23x23 场快照的体积压到 400 KB 以内。
    """
    pad = " " * (indent * level)
    inner_pad = " " * (indent * (level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [
            f"{inner_pad}{json.dumps(str(k), ensure_ascii=False)}: {_dumps(v, level + 1, indent)}"
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return "[]"
        if _numeric_depth(obj) >= 0:
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        items = [f"{inner_pad}{_dumps(v, level + 1, indent)}" for v in obj]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _round1(a: Any) -> List[List[float]]:
    """把二维数组四舍五入到 1 位小数并转成纯 Python 嵌套列表（消除 -0.0）。"""
    arr = np.asarray(a, dtype=np.float64)
    r = np.round(arr, 1)
    r = np.where(r == 0.0, 0.0, r)
    return [[float(v) for v in row] for row in r]


def _rel_l2(x: np.ndarray, ref: np.ndarray) -> float:
    """相对 Frobenius 误差 ``||x-ref|| / ||ref||``。"""
    num = float(np.linalg.norm(x - ref))
    den = float(np.linalg.norm(ref))
    return num / den if den > 1e-30 else num


def _psnr(x: np.ndarray, ref: np.ndarray, vmax: float = VMAX) -> float:
    """峰值信噪比（值域上界 ``vmax``）。"""
    rmse = float(np.sqrt(np.mean((x - ref) ** 2)))
    return float(20.0 * math.log10(vmax / max(rmse, 1e-12)))


# ---------------------------------------------------------------------------
# 逐帧 ADTC 指标
# ---------------------------------------------------------------------------


def frame_metrics(H: np.ndarray) -> Dict[str, float]:
    """对一帧 23x23 场计算全部 ADTC 诊断量。

    返回 ``max_grad, mean_abs_K, mean_FA, SL2_PM, B_D4, H_2D, inst_complexity``。
    其中 ``H_2D`` 为归一化二维功率谱香农熵，``inst_complexity`` 定义为

    .. math::
        \\mathcal{C} = \\overline{\\mathrm{FA}}\\,(1 - H_{2D})\\,
        \\Bigl(\\tfrac12 + \\tfrac12\\,K_{\\mathrm{norm}}\\Bigr) \\in [0, 1]

    三个因子分别刻画局部各向异性、谱集中度与离散高斯曲率强度。
    """
    H = np.asarray(H, dtype=np.float64)
    st = compute_structure_tensor(H, sigma=1.0)
    sl2 = sl2_arithmetic_spectrum(H)
    sym = symmetry_breaking_d4(H)
    Hx, Hy = _torus_gradient(H)
    max_grad = float(np.max(np.sqrt(Hx * Hx + Hy * Hy)))
    mean_FA = float(st["mean_FA"])
    mean_abs_K = float(st["mean_abs_K"])
    h2d = float(spectral_entropy(H))
    k_norm = mean_abs_K / (mean_abs_K + 1.0) if mean_abs_K > 0.0 else 0.0
    inst = float(mean_FA * (1.0 - h2d) * (0.5 + 0.5 * k_norm))
    return {
        "max_grad": max_grad,
        "mean_abs_K": mean_abs_K,
        "mean_FA": mean_FA,
        "SL2_PM": float(sl2["peak_to_mean"]),
        "B_D4": float(sym["B_D4"]),
        "H_2D": h2d,
        "inst_complexity": inst,
    }


# ---------------------------------------------------------------------------
# 实验 3-1：算术 Radon 正变换与闭式精确逆变换
# ---------------------------------------------------------------------------

_LINE_CACHE: Dict[int, np.ndarray] = {}


def _line_index(p: int) -> np.ndarray:
    """返回形状 ``(p+1, p*p)`` 的整型数组：第 ``d`` 行给出每个像素的方向线编号。

    方向编号约定与 :func:`adtc_core.sl2_arithmetic_spectrum` 完全一致：

    * ``d = 0..p-1``：有限斜率族 ``c ≡ d·r + b (mod p)``，线编号 ``b = (c - d·r) mod p``；
    * ``d = p``：无穷远斜率（水平直线族 ``r ≡ b``），线编号 ``b = r``。
    """
    if p not in _LINE_CACHE:
        rr, cc = np.meshgrid(
            np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij"
        )
        rr = rr.ravel()
        cc = cc.ravel()
        rows = [(cc - d * rr) % p for d in range(p)]
        rows.append(rr.copy())
        _LINE_CACHE[p] = np.stack(rows, axis=0)
    return _LINE_CACHE[p]


def sl2_radon_forward(H: np.ndarray, dir_indices: Sequence[int] | None = None) -> Dict[int, np.ndarray]:
    """有限域 :math:`\\mathbb{F}_p^2` 上的算术 Radon 正变换。

    对每个方向 ``d``，把 :math:`\\mathbb{F}_p^2` 划分成 ``p`` 条平行线（每条恰含 ``p`` 个
    像素），返回每条线上的**线均值**

    .. math:: R_d H(b) = \\frac{1}{p}\\sum_{c \\equiv d\\,r + b \\ (\\mathrm{mod}\\ p)} H(r, c)

    参数
    ----
    H : ndarray
        形状 ``(p, p)`` 的方阵，``p`` 必须为素数。
    dir_indices : Sequence[int] | None
        方向编号列表；``None`` 表示全部 ``p+1`` 个方向。

    返回
    ----
    dict
        ``{方向编号: 长度 p 的线均值数组}``。
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"sl2_radon_forward 需要 (p, p) 方阵，收到 {H.shape}")
    p = int(H.shape[0])
    if not is_prime_int(p):
        raise ValueError(f"尺寸 {p} 不是素数：算术 Radon 变换仅对素数尺寸定义")
    dirs = list(range(p + 1)) if dir_indices is None else [int(d) for d in dir_indices]
    idx = _line_index(p)
    flat = H.ravel()
    return {
        d: np.bincount(idx[d], weights=flat, minlength=p) / float(p)
        for d in dirs
    }


def sl2_radon_exact_inverse(all_projs: Dict[int, np.ndarray], p: int) -> np.ndarray:
    """算术 Radon 变换的闭式精确逆变换。

    射影平面 :math:`\\mathrm{PG}(2,\\mathbb{F}_p)` 中任意两个不同点恰共线于唯一一条直线，
    故对每个像素 ``x`` 有

    .. math::
        \\sum_{d=0}^{p} R_d H\\bigl(b_d(x)\\bigr)
        = H(x) + p\\,\\bar{H},

    即闭式公式

    .. math::
        H(r,c) = \\sum_{d=0}^{p} R_d H\\bigl(b_d(r,c)\\bigr) - p\\,\\bar{H}.

    其中 :math:`\\bar{H}` 为全场均值，可由任一方向的线均值平均得到。
    """
    p = int(p)
    if set(int(k) for k in all_projs.keys()) != set(range(p + 1)):
        raise ValueError("精确逆变换需要全部 p+1 个方向的投影")
    idx = _line_index(p)
    S = np.zeros((p, p), dtype=np.float64)
    for d in range(p + 1):
        S += np.asarray(all_projs[d], dtype=np.float64)[idx[d]].reshape(p, p)
    mean_H = float(np.mean(np.asarray(all_projs[0], dtype=np.float64)))
    return S - float(p) * mean_H


# ---------------------------------------------------------------------------
# 实验 3-2：欠定视角重构（最小范数基线 vs POCS-ADTC）
# ---------------------------------------------------------------------------


def _known_spectrum(
    projs: Dict[int, np.ndarray], dir_indices: Sequence[int], p: int
) -> Tuple[np.ndarray, np.ndarray]:
    """把已知方向的投影映射成频域"正交直线"上的精确 Fourier 系数。

    方向 ``d``（有限斜率 ``c ≡ d·r + b``）的投影做一维 DFT 后，第 ``m`` 个系数落在
    二维频点 ``(u, v) = (-d·m, m) (mod p)``；无穷远斜率方向落在 ``(m, 0)``。
    于是每个方向恰好给出频域中一条过原点的直线，``p+1`` 条直线把全部 ``p^2-1`` 个
    非零频点不重不漏地划分完。
    """
    p = int(p)
    S = np.zeros((p, p), dtype=np.complex128)
    mask = np.zeros((p, p), dtype=bool)
    m = np.arange(p, dtype=np.int64)
    for d in dir_indices:
        d = int(d)
        F = np.fft.fft(np.asarray(projs[d], dtype=np.float64))
        if d == p:
            u = m
            v = np.zeros(p, dtype=np.int64)
        else:
            u = (-d * m) % p
            v = m
        S[u, v] = float(p) * F
        mask[u, v] = True
    return S, mask


def min_norm_backproj(
    projs: Dict[int, np.ndarray], dir_indices: Sequence[int], p: int
) -> np.ndarray:
    """最小范数（伪逆）反投影基线。

    已知方向的频域正交直线填入**精确观测值**，其余未知非零频一律置零，再做逆 DFT。
    由于观测算子在频域是正交投影（已知频点逐一对应），该解即最小二乘最小范数解。
    """
    S, _ = _known_spectrum(projs, dir_indices, p)
    return np.fft.ifft2(S).real


def _adtc_smooth_step(
    H: np.ndarray, dt: float, alpha: float, kappa: float, gamma: float, sigma: float
) -> np.ndarray:
    """单步各向异性扩散张量平滑（与 ``adtc_core.run_tensor_diffusion`` 同一离散）。"""
    st, _, Hx, Hy = _structure_tensor_parts(H, sigma=sigma, eps=1e-9)
    c1, c2 = _coherence_weights(st["lambda1"], st["lambda2"], alpha=alpha, kappa=kappa, gamma=gamma)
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
    return H + dt * div


def pocs_adtc_reconstruct(
    projs: Dict[int, np.ndarray],
    dir_indices: Sequence[int],
    p: int,
    steps: int = POCS_STEPS,
    dt: float = POCS_DT,
    vmax: float = VMAX,
    alpha: float = POCS_ALPHA,
    sigma: float = POCS_SIGMA,
    kappa: float = POCS_KAPPA,
    gamma: float = POCS_GAMMA,
) -> np.ndarray:
    """欠定视角下的 POCS-ADTC 重构。

    以最小范数反投影为初值，交替执行

    1. **数据保真投影**：把已知方向的频域正交直线重置为精确观测值；
    2. **各向异性扩散张量平滑步**：沿边缘切向扩散、跨边缘阻断扩散，压掉欠定引入的
       鬼影（ghost）伪影；
    3. **值域裁剪**：投影到凸集 ``[0, vmax]``。

    迭代结束后再做一次数据保真投影，保证输出严格满足全部观测。

    扩散尺度取固定常数 ``kappa = 1.0``、``gamma = 0.5``：在 ``[0, 76.5]`` 值域口径下
    结构张量特征值普遍远大于 1，故跨边缘（法向）扩散系数被压到各向同性基底
    ``alpha = 0.04``，而沿边缘（切向）方向因 ``lambda1 - lambda2 >> gamma`` 保持强扩散，
    实现"只沿边缘平滑、不跨边缘抹平"，避免 v1.0 自适应大 ``kappa`` 在小网格上过度平滑。
    """
    S_obs, mask = _known_spectrum(projs, dir_indices, p)
    x = np.fft.ifft2(S_obs).real

    for _ in range(int(steps)):
        X = np.fft.fft2(x)
        X[mask] = S_obs[mask]
        x = np.fft.ifft2(X).real
        x = _adtc_smooth_step(x, dt, alpha, kappa, gamma, sigma)
        np.clip(x, 0.0, vmax, out=x)

    X = np.fft.fft2(x)
    X[mask] = S_obs[mask]
    return np.fft.ifft2(X).real


def _view_order(H: np.ndarray) -> List[int]:
    """按 ``sl2_arithmetic_spectrum`` 投影方差比从大到小排列的方向编号。"""
    ratios = sl2_arithmetic_spectrum(H)["ratios"]
    return sorted(range(len(ratios)), key=lambda d: (-ratios[d], d))


# ---------------------------------------------------------------------------
# 实验 3-3：双零点对极三维三角重构
# ---------------------------------------------------------------------------


def dual_zero_point_reconstruct(
    points_3d: np.ndarray,
    O1: Sequence[float],
    O2: Sequence[float],
    D: float,
) -> Dict[str, Any]:
    """双零点（两个投影中心）对极三维三角重构。

    正向：分别以 ``O1``、``O2`` 为投影中心把三维点中心射影到成像平面 ``z = D``，

    .. math:: q_i = O_i + \\frac{D - O_{i,z}}{P_z - O_{i,z}}\\,(P - O_i).

    反向：对每对像点 ``(q1, q2)`` 求两条射线 ``O1 + s(q1-O1)`` 与 ``O2 + t(q2-O2)``
    的最小二乘交点（法方程 2x2 解析求解），取两条射线最近点的中点作为重建点。

    返回重建点、欧氏误差与对极残差（两条射线的最近距离）。
    """
    P3 = np.asarray(points_3d, dtype=np.float64)
    O1 = np.asarray(O1, dtype=np.float64)
    O2 = np.asarray(O2, dtype=np.float64)
    D = float(D)
    if P3.ndim != 2 or P3.shape[1] != 3:
        raise ValueError(f"points_3d 需要 (n, 3) 数组，收到 {P3.shape}")
    if np.any(np.abs(P3[:, 2] - O1[2]) < 1e-12) or np.any(np.abs(P3[:, 2] - O2[2]) < 1e-12):
        raise ValueError("存在与投影中心同高的点，中心射影退化")

    def _project(Pt: np.ndarray, O: np.ndarray) -> np.ndarray:
        s = (D - O[2]) / (Pt[:, 2] - O[2])
        return O + s[:, None] * (Pt - O)

    q1 = _project(P3, O1)
    q2 = _project(P3, O2)

    d1 = q1 - O1
    d2 = q2 - O2
    rhs = O2 - O1
    a11 = np.sum(d1 * d1, axis=1)
    a12 = np.sum(d1 * d2, axis=1)
    a22 = np.sum(d2 * d2, axis=1)
    b1 = d1 @ rhs
    b2 = d2 @ rhs

    # 法方程：[[a11, -a12], [a12, -a22]] [s, t]^T = [b1, b2]^T
    M = np.empty((P3.shape[0], 2, 2), dtype=np.float64)
    M[:, 0, 0] = a11
    M[:, 0, 1] = -a12
    M[:, 1, 0] = a12
    M[:, 1, 1] = -a22
    rhs2 = np.stack([b1, b2], axis=1)[..., None]
    sol = np.linalg.solve(M, rhs2)[..., 0]
    s_par = sol[:, 0]
    t_par = sol[:, 1]

    p1 = O1 + s_par[:, None] * d1
    p2 = O2 + t_par[:, None] * d2
    rec = 0.5 * (p1 + p2)

    err = np.linalg.norm(rec - P3, axis=1)
    epipolar = np.linalg.norm(p1 - p2, axis=1)
    return {
        "reconstructed": rec,
        "q1": q1,
        "q2": q2,
        "errors": err,
        "epipolar_residuals": epipolar,
        "max_error": float(np.max(err)),
        "mean_error": float(np.mean(err)),
        "max_epipolar_residual": float(np.max(epipolar)),
    }


def _dodecahedron_vertices(scale: float, center: Sequence[float]) -> np.ndarray:
    """正十二面体的 20 个顶点（缩放并平移到成像空间内）。"""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw: List[Tuple[float, float, float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                raw.append((sx, sy, sz))
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw.append((0.0, s1 / phi, s2 * phi))
            raw.append((s1 / phi, s2 * phi, 0.0))
            raw.append((s1 * phi, 0.0, s2 / phi))
    arr = np.asarray(raw, dtype=np.float64) * float(scale)
    return arr + np.asarray(center, dtype=np.float64)[None, :]


# ---------------------------------------------------------------------------
# 实验 4-1：2D 粘性 Burgers 激波陡化
# ---------------------------------------------------------------------------


def _burgers_step(u: np.ndarray, v: np.ndarray, nu: float, dt: float, dx: float) -> Tuple[np.ndarray, np.ndarray]:
    """守恒型 2D 粘性 Burgers 方程的一步显式推进（Rusanov 通量 + 周期边界）。

    .. math::
        \\partial_t u + \\partial_x\\!\\left(\\tfrac12 u^2\\right) + \\partial_y(u v) = \\nu\\Delta u,
        \\qquad
        \\partial_t v + \\partial_x(u v) + \\partial_y\\!\\left(\\tfrac12 v^2\\right) = \\nu\\Delta v.

    界面通量取局部 Lax–Friedrichs（Rusanov）格式：``F = 0.5(F_L+F_R) - 0.5·α·(Q_R-Q_L)``，
    ``α = max(|u|+|v|)`` 为局部最大特征速度；粘性项用标准五点中心差分。
    """
    # x 方向界面（i+1/2）：左态 = 第 i 列，右态 = 第 i+1 列
    um, up = u, np.roll(u, -1, axis=1)
    vm, vp = v, np.roll(v, -1, axis=1)
    ax = np.maximum(np.abs(um) + np.abs(vm), np.abs(up) + np.abs(vp))
    Fx_u = 0.5 * (0.5 * um * um + 0.5 * up * up) - 0.5 * ax * (up - um)
    Fx_v = 0.5 * (um * vm + up * vp) - 0.5 * ax * (vp - vm)

    # y 方向界面（j+1/2）
    um, up = u, np.roll(u, -1, axis=0)
    vm, vp = v, np.roll(v, -1, axis=0)
    ay = np.maximum(np.abs(um) + np.abs(vm), np.abs(up) + np.abs(vp))
    Fy_u = 0.5 * (um * vm + up * vp) - 0.5 * ay * (up - um)
    Fy_v = 0.5 * (0.5 * vm * vm + 0.5 * vp * vp) - 0.5 * ay * (vp - vm)

    div_x_u = (Fx_u - np.roll(Fx_u, 1, axis=1)) / dx
    div_x_v = (Fx_v - np.roll(Fx_v, 1, axis=1)) / dx
    div_y_u = (Fy_u - np.roll(Fy_u, 1, axis=0)) / dx
    div_y_v = (Fy_v - np.roll(Fy_v, 1, axis=0)) / dx

    def _lap(a: np.ndarray) -> np.ndarray:
        return (
            np.roll(a, -1, axis=1) + np.roll(a, 1, axis=1)
            + np.roll(a, -1, axis=0) + np.roll(a, 1, axis=0)
            - 4.0 * a
        ) / (dx * dx)

    u_new = u - dt * (div_x_u + div_y_u) + dt * nu * _lap(u)
    v_new = v - dt * (div_x_v + div_y_v) + dt * nu * _lap(v)
    return u_new, v_new


def simulate_burgers(
    n: int = P,
    ref: int = BURGERS_REF,
    nu: float = BURGERS_NU,
    t_end: float = BURGERS_T_END,
    n_frames: int = N_FRAMES,
    cfl: float = BURGERS_CFL,
) -> Dict[str, Any]:
    """2D 粘性 Burgers 激波陡化：光滑双斜正弦初态 -> 激波陡化 -> 粘性耗散。

    在 ``ref`` 倍加密的细网格（周期环面 ``[0,1)^2``）上演化，每帧按**点采样**降采样到
    ``23x23``（点采样保留激波的间断锐度）。记录用的场为速度第一分量经固定仿射映射
    ``H = 38.25 + 38.25·u/u0_max`` 得到的 ``[0, 76.5]`` 口径场（映射不随时间变化，
    因而梯度/曲率的增长-耗散动力学被完整保留）。
    """
    nf = int(n * ref)
    dx = 1.0 / nf
    x = np.arange(nf, dtype=np.float64) * dx
    X, Y = np.meshgrid(x, x, indexing="xy")
    twopi = 2.0 * math.pi

    # 光滑双斜正弦初态（两个斜向波矢 (1,1) 与 (1,-1)）
    u = np.sin(twopi * (X + Y)) + 0.7 * np.sin(twopi * (X - Y))
    v = 0.8 * np.sin(twopi * (X + Y)) - 0.6 * np.sin(twopi * (X - Y))

    amax0 = float(np.max(np.abs(u)) + np.max(np.abs(v)))
    dt_cfl = cfl * dx / amax0
    dt_vis = 0.2 * dx * dx / nu
    dt_max = min(dt_cfl, dt_vis)

    dt_frame = float(t_end) / float(n_frames - 1)
    n_sub = max(1, int(math.ceil(dt_frame / dt_max)))
    dt = dt_frame / float(n_sub)

    u0_max = float(np.max(np.abs(u[::ref, ::ref])))

    frames: List[Dict[str, Any]] = []
    all_finite = True
    for j in range(n_frames):
        t = j * dt_frame
        u_c = u[::ref, ::ref]
        H = VMAX * 0.5 + VMAX * 0.5 * (u_c / u0_max)
        if not np.all(np.isfinite(H)):
            all_finite = False
        rec: Dict[str, Any] = {"t": float(round(t, 6))}
        rec.update(frame_metrics(H))
        rec["field"] = _round1(H)
        frames.append(rec)
        if j == n_frames - 1:
            break
        for _ in range(n_sub):
            u, v = _burgers_step(u, v, nu, dt, dx)
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            all_finite = False
            raise FloatingPointError(f"Burgers 演化在第 {j} 帧后出现 NaN/Inf")

    max_grads = [f["max_grad"] for f in frames]
    mean_ks = [f["mean_abs_K"] for f in frames]
    peak_i = int(np.argmax(max_grads))
    summary = {
        "grid_fine": [nf, nf],
        "grid_record": [n, n],
        "nu": float(nu),
        "t_end": float(t_end),
        "cfl": float(cfl),
        "dt": float(dt),
        "substeps_per_frame": int(n_sub),
        "all_finite": bool(all_finite),
        "initial_max_grad": float(max_grads[0]),
        "peak_max_grad": float(max(max_grads)),
        "max_grad_gain": float(max(max_grads) / max(max_grads[0], 1e-30)),
        "shock_time": float(frames[peak_i]["t"]),
        "initial_mean_abs_K": float(mean_ks[0]),
        "peak_mean_abs_K": float(max(mean_ks)),
        "mean_abs_K_gain": float(max(mean_ks) / max(mean_ks[0], 1e-30)),
        "final_max_grad": float(max_grads[-1]),
        "final_mean_abs_K": float(mean_ks[-1]),
    }
    return {"params": summary, "frames": frames}


# ---------------------------------------------------------------------------
# 实验 4-2：2D Swift–Hohenberg Turing 斑图
# ---------------------------------------------------------------------------


def simulate_swift_hohenberg(
    n: int = P,
    L: float = SH_L,
    r: float = SH_R,
    dt: float = SH_DT,
    n_frames: int = N_FRAMES,
    steps_per_frame: int = SH_STEPS_PER_FRAME,
    amp: float = SH_AMP,
    seed: int = SH_SEED,
    cut: int = SH_CUT,
) -> Dict[str, Any]:
    """2D Swift–Hohenberg 方程的 Turing 斑图形成（半隐式伪谱步进）。

    .. math:: \\partial_t u = r u - (1 + \\nabla^2)^2 u - u^3

    线性算子在 Fourier 空间对角化为 :math:`\\sigma(k) = r - (1 - k^2)^2`，
    半隐式格式

    .. math::
        \\hat u^{n+1} = \\frac{\\hat u^n - \\Delta t\\,\\mathcal{F}(u^3)}{1 - \\Delta t\\,\\sigma(k)}

    对任意 ``dt`` 线性无条件稳定。域长取 :math:`\\ell = 2\\pi L`（``L=3`` 时临界波数
    ``k_c=1`` 恰好落在整数模 ``|(m,n)| = 3`` 上），谱截断 ``|m| <= 5`` 满足三次非线性的
    1/2 去混叠规则（``3·5 = 15 < 23 - 5``）。
    """
    ell = 2.0 * math.pi * float(L)
    k1 = 2.0 * math.pi * np.fft.fftfreq(n, d=ell / float(n))
    KX, KY = np.meshgrid(k1, k1, indexing="xy")
    K2 = KX * KX + KY * KY
    lin = float(r) - (1.0 - K2) ** 2

    m = np.fft.fftfreq(n, d=1.0 / float(n))
    MX, MY = np.meshgrid(m, m, indexing="xy")
    # 圆形（各向同性）谱截断 |(m,n)| <= cut：既保证三次非线性精确去混叠
    # （3*cut < n - cut），又避免方形截断在方向谱上引入人为各向异性
    band = (MX * MX + MY * MY) <= float(cut * cut)

    rng = np.random.default_rng(seed)
    u = float(amp) * rng.normal(size=(n, n))   # 微小宽带随机扰动（谱截断在时间推进中施加）

    denom = 1.0 - float(dt) * lin
    frames: List[Dict[str, Any]] = []
    all_finite = True
    for j in range(n_frames):
        t = j * float(dt) * float(steps_per_frame)
        var_u = float(np.var(u))
        H = normalize_field(u, vmax=VMAX)
        if not np.all(np.isfinite(H)):
            all_finite = False
        met = frame_metrics(H)
        rec: Dict[str, Any] = {
            "t": float(round(t, 6)),
            "var_u": var_u,
            "mean_FA": met["mean_FA"],
            "SL2_PM": met["SL2_PM"],
            "B_D4": met["B_D4"],
            "H_2D": met["H_2D"],
            "inst_complexity": met["inst_complexity"],
            "field": _round1(H),
        }
        frames.append(rec)
        if j == n_frames - 1:
            break
        for _ in range(int(steps_per_frame)):
            uhat = np.fft.fft2(u) * band
            nl = np.fft.fft2(u * u * u) * band
            u = np.fft.ifft2((uhat - float(dt) * nl) / denom).real
        if not np.all(np.isfinite(u)):
            all_finite = False
            raise FloatingPointError(f"Swift–Hohenberg 演化在第 {j} 帧后出现 NaN/Inf")

    vars_u = [f["var_u"] for f in frames]
    pms = [f["SL2_PM"] for f in frames]
    summary = {
        "grid": [n, n],
        "domain_length": float(ell),
        "L": float(L),
        "r": float(r),
        "dt": float(dt),
        "steps_per_frame": int(steps_per_frame),
        "spectral_cut": int(cut),
        "initial_amp": float(amp),
        "seed": int(seed),
        "all_finite": bool(all_finite),
        "initial_var_u": float(vars_u[0]),
        "final_var_u": float(vars_u[-1]),
        "var_u_gain": float(vars_u[-1] / max(vars_u[0], 1e-300)),
        "initial_SL2_PM": float(pms[0]),
        "final_SL2_PM": float(pms[-1]),
        "peak_SL2_PM": float(max(pms)),
        "SL2_PM_final_ratio": float(pms[-1] / max(pms[0], 1e-30)),
        "t_end": float(frames[-1]["t"]),
    }
    return {"params": summary, "frames": frames}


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

    print("=" * 104)
    print("ADTC v2：有限域离散断层精确逆变换 / 欠定 POCS-ADTC 重构 / 双零点三角 + 2D 非线性 PDE")
    print(f"  p={P}（素数环面），值域=[0, {VMAX}]，POCS steps={POCS_STEPS}, dt={POCS_DT}")
    print("=" * 104)

    assertions: List[Dict[str, Any]] = []

    def add_assert(name: str, passed: bool, detail: str) -> None:
        assertions.append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # ======================= 实验 3 =======================
    print("\n[1/4] 实验 3：F_23^2 算术 Radon 精确逆变换 + 欠定 POCS-ADTC 重构 + 双零点三角")
    fields: Dict[str, np.ndarray] = {
        "shock_vortex_field": gen_shock_vortex_field(),
        "structured_scene": gen_structured_scene(),
        "ulam_prime_spiral": gen_ulam_prime_spiral(),
        "random_white_noise": gen_random_white_noise(seed=0),
    }

    # ---- 3-1 精确逆变换 ----
    exact: Dict[str, Any] = {}
    for name in FIELD_NAMES:
        H = fields[name]
        projs_all = sl2_radon_forward(H, None)
        H_rec = sl2_radon_exact_inverse(projs_all, P)
        err = float(np.max(np.abs(H_rec - H)))
        H_mn = min_norm_backproj(projs_all, list(range(P + 1)), P)
        err_mn = float(np.max(np.abs(H_mn - H)))
        exact[name] = {
            "n_directions": P + 1,
            "max_abs_error_exact_inverse": err,
            "max_abs_error_min_norm_full": err_mn,
            "rel_l2_exact_inverse": _rel_l2(H_rec, H),
        }
        print(
            f"  [radon] {name:<20s} 精确逆变换最大误差={err:.3e} "
            f"（频域满视角反投影={err_mn:.3e}）"
        )

    c1_max = max(v["max_abs_error_exact_inverse"] for v in exact.values())
    add_assert(
        "C1_exact_radon_inverse",
        c1_max < 1e-11,
        f"4 类场满 {P + 1} 视角闭式逆变换最大误差 = {c1_max:.3e}（要求 < 1e-11）",
    )

    # ---- 3-2 欠定视角重构 ----
    print("\n  欠定视角重构对比（min_norm 基线 vs POCS-ADTC）：")
    under: Dict[str, Any] = {}
    snapshots: Dict[str, Any] = {}
    for name in FIELD_NAMES:
        H = fields[name]
        order = _view_order(H)
        projs_all = sl2_radon_forward(H, None)
        rows: List[Dict[str, Any]] = []
        for k in K_LIST:
            dirs = order[:k]
            projs = {d: projs_all[d] for d in dirs}
            mn = min_norm_backproj(projs, dirs, P)
            pc = pocs_adtc_reconstruct(projs, dirs, P)
            e_mn = _rel_l2(mn, H)
            e_pc = _rel_l2(pc, H)
            gain = 0.0 if e_mn < 1e-12 else 100.0 * (e_mn - e_pc) / e_mn
            rows.append(
                {
                    "k": int(k),
                    "rel_l2_min_norm": e_mn,
                    "rel_l2_pocs": e_pc,
                    "psnr_min_norm": _psnr(mn, H),
                    "psnr_pocs": _psnr(pc, H),
                    "gain_pct": float(gain),
                    "ghost_dim": int((P - 1) * (P + 1 - k)),
                }
            )
            if name in SNAPSHOT_FIELDS and k in SNAPSHOT_KS:
                snapshots.setdefault(name, {})[str(k)] = {
                    "orig": _round1(H),
                    "min_norm": _round1(mn),
                    "pocs": _round1(pc),
                }
            print(
                f"    {name:<20s} k={k:>2d} ghost={rows[-1]['ghost_dim']:>4d} "
                f"relL2: min_norm={e_mn:.4f} pocs={e_pc:.4f} "
                f"PSNR: {rows[-1]['psnr_min_norm']:.2f}/{rows[-1]['psnr_pocs']:.2f} dB "
                f"gain={gain:+.2f}%"
            )
        under[name] = {
            "view_order": [int(d) for d in order],
            "view_labels": [
                (f"c = {d}*r + b (mod {P})" if d < P else f"r = b (mod {P}) [斜率无穷]")
                for d in order
            ],
            "rows": rows,
        }

    k8 = {name: next(r for r in under[name]["rows"] if r["k"] == 8) for name in FIELD_NAMES}
    cond_a = (
        k8["shock_vortex_field"]["rel_l2_pocs"] < k8["shock_vortex_field"]["rel_l2_min_norm"]
        and k8["structured_scene"]["rel_l2_pocs"] < k8["structured_scene"]["rel_l2_min_norm"]
    )
    wn_pocs = k8["random_white_noise"]["rel_l2_pocs"]
    wn_mn = k8["random_white_noise"]["rel_l2_min_norm"]
    cond_b = (
        k8["shock_vortex_field"]["rel_l2_pocs"] < 0.85 * wn_pocs
        and k8["structured_scene"]["rel_l2_pocs"] < 0.85 * wn_pocs
    )
    add_assert(
        "C2_pocs_beats_min_norm",
        bool(cond_a and cond_b),
        f"k=8：shock_vortex_field relL2 pocs={k8['shock_vortex_field']['rel_l2_pocs']:.4f} "
        f"< min_norm={k8['shock_vortex_field']['rel_l2_min_norm']:.4f}；"
        f"structured_scene relL2 pocs={k8['structured_scene']['rel_l2_pocs']:.4f} "
        f"< min_norm={k8['structured_scene']['rel_l2_min_norm']:.4f}；"
        f"两者均明显低于 random_white_noise 同 k=8 的 pocs={wn_pocs:.4f}"
        f"（min_norm={wn_mn:.4f}）",
    )

    # ---- 3-3 双零点对极三角重构 ----
    verts = _dodecahedron_vertices(DZ_SCALE, DZ_CENTER)
    dz = dual_zero_point_reconstruct(verts, DZ_O1, DZ_O2, DZ_PLANE)
    print(
        f"  [dual-zero] 20 个三维顶点最大欧氏误差={dz['max_error']:.3e}，"
        f"对极残差={dz['max_epipolar_residual']:.3e}"
    )
    add_assert(
        "C3_dual_zero_point",
        dz["max_error"] < 1e-11,
        f"20 个三维顶点最大欧氏误差 = {dz['max_error']:.3e}（要求 < 1e-11），"
        f"对极残差 = {dz['max_epipolar_residual']:.3e}",
    )

    # ======================= 实验 4 =======================
    print("\n[2/4] 实验 4-1：2D 粘性 Burgers 激波陡化 ...")
    burgers = simulate_burgers()
    bp = burgers["params"]
    print(
        f"  细网格 {bp['grid_fine'][0]}x{bp['grid_fine'][1]} -> 记录 {P}x{P}，dt={bp['dt']:.3e}，"
        f"每帧 {bp['substeps_per_frame']} 子步；max_grad 初值={bp['initial_max_grad']:.3f} "
        f"-> 峰值={bp['peak_max_grad']:.3f}（{bp['max_grad_gain']:.2f}x, t={bp['shock_time']:.3f}）"
        f"-> 末值={bp['final_max_grad']:.3f}；mean_abs_K 峰值/初值={bp['mean_abs_K_gain']:.2f}x"
    )
    add_assert(
        "C4_burgers_shock_detection",
        bool(
            bp["all_finite"]
            and bp["max_grad_gain"] >= 1.5
            and bp["mean_abs_K_gain"] >= 1.5
        ),
        f"全程无 NaN/Inf={bp['all_finite']}；max_grad 峰值/初值={bp['max_grad_gain']:.2f}x"
        f"（>=1.5），mean_abs_K 峰值/初值={bp['mean_abs_K_gain']:.2f}x（>=1.5）",
    )

    print("\n[3/4] 实验 4-2：2D Swift–Hohenberg Turing 斑图形成 ...")
    sh = simulate_swift_hohenberg()
    sp = sh["params"]
    print(
        f"  r={sp['r']}, L={sp['L']}, dt={sp['dt']}, 谱截断 |m|<={sp['spectral_cut']}；"
        f"var_u 放大={sp['var_u_gain']:.3e}x，SL2_PM 初/末/峰="
        f"{sp['initial_SL2_PM']:.3f}/{sp['final_SL2_PM']:.3f}/{sp['peak_SL2_PM']:.3f}"
    )
    add_assert(
        "C5_swift_hohenberg_transition",
        bool(
            sp["all_finite"]
            and sp["var_u_gain"] >= 10.0
            and (sp["SL2_PM_final_ratio"] > 1.5 or sp["peak_SL2_PM"] > 2.5)
        ),
        f"全程无 NaN/Inf={sp['all_finite']}；var_u 放大={sp['var_u_gain']:.3e}x（>=10x），"
        f"SL2_PM 末帧比={sp['SL2_PM_final_ratio']:.2f}（>1.5）、峰值={sp['peak_SL2_PM']:.2f}（>2.5）",
    )

    # ======================= 写 JSON =======================
    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for a in assertions if a["passed"])
    payload: Dict[str, Any] = {
        "meta": {
            "module": "adtc_v2_inverse_pde",
            "p": P,
            "grid_size": [P, P],
            "value_range": [0.0, VMAX],
            "k_list": K_LIST,
            "pocs_steps": POCS_STEPS,
            "pocs_dt": POCS_DT,
            "pocs_alpha": POCS_ALPHA,
            "pocs_sigma": POCS_SIGMA,
            "pocs_kappa": POCS_KAPPA,
            "pocs_gamma": POCS_GAMMA,
            "numpy_version": np.__version__,
            "python_version": sys.version.split()[0],
            "elapsed_seconds": float(elapsed),
            "json_format": "结构化缩进 + 纯数值数组单行紧凑",
        },
        "experiment3_inverse_tomography": {
            "exact_radon": {
                "n_directions": P + 1,
                "formula": "H(r,c) = sum_{d=0}^{p} R_d H(b_d(r,c)) - p*mean(H)",
                "fields": exact,
            },
            "underdetermined": under,
            "snapshots": snapshots,
            "dual_zero_point": {
                "n_vertices": int(verts.shape[0]),
                "O1": list(DZ_O1),
                "O2": list(DZ_O2),
                "plane_z": DZ_PLANE,
                "scale": DZ_SCALE,
                "center": list(DZ_CENTER),
                "max_error": dz["max_error"],
                "mean_error": dz["mean_error"],
                "max_epipolar_residual": dz["max_epipolar_residual"],
                "errors": [float(v) for v in dz["errors"]],
                "vertices": [[float(c) for c in row] for row in verts],
                "reconstructed": [[float(c) for c in row] for row in dz["reconstructed"]],
            },
        },
        "experiment4_nonlinear_pde": {
            "burgers": burgers,
            "swift_hohenberg": sh,
        },
        "assertions": assertions,
        "assertions_summary": {
            "passed": n_pass,
            "total": len(assertions),
            "all_passed": n_pass == len(assertions),
        },
    }

    payload = _py(payload)
    _assert_json_finite(payload)
    text = _dumps(payload)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.write("\n")
    size = len(text.encode("utf-8"))
    print(f"\n[4/4] 已写入 {OUT_JSON}：{size} 字节（{size / 1024.0:.1f} KB，"
          f"上限 {MAX_JSON_BYTES // 1024} KB）")
    if size >= MAX_JSON_BYTES:
        print("  [FAIL] 结果文件体积超出上限")
        return 1

    print(f"\n断言结果: {n_pass}/{len(assertions)} 通过")
    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['name']}")
    print(f"总耗时: {time.perf_counter() - t0:.2f} s")
    return 0 if n_pass == len(assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
