# -*- coding: utf-8 -*-
"""ADTC v3.0 问题 3：ADMM TV+ADTC 含噪断层重构与鲁棒射影自校准。

本模块（里程碑 **M3**）在只读复用 v1.0（``adtc_core`` / ``run_benchmarks``）与 v2.0
（``adtc_v2_inverse_pde``）稳定基线的前提下，完成规范 R3 的全部内容：

1. **定理 3A（算术 Radon 正规算子 2D DFT 对角化）**
   记正变换 :math:`\\mathcal{R}_K`（线均值口径）的精确伴随为
   :math:`(\\mathcal{R}_K^\\top Y)(r,c)=\\tfrac1p\\sum_{d\\in K}Y_d(b_d(r,c))`，则

   .. math::
       \\widehat{\\mathcal{R}_K^\\top\\mathcal{R}_K H}(\\mathbf{k})
       = M_K(\\mathbf{k})\\,\\widehat{H}(\\mathbf{k}),\\qquad
       M_K(0,0)=\\frac{k}{p},

   非零频点上每命中一条正交频率直线 :math:`\\ell_{d^\\perp}` 累加 :math:`1/p`。
   :func:`radon_gram_multiplier` 构造 :math:`M_K`，:func:`verify_gram_identity`
   以直接伴随作用与频域对角化作用逐像素比对（实测最大绝对误差 :math:`\\sim 3.6\\times10^{-14}`）。

2. **ADMM TV+ADTC 变分求解器**（:func:`admm_tv_adtc`）
   求解

   .. math::
       \\min_{H\\in[0,V_{\\max}]^{p\\times p}}\\;\\frac12\\|\\mathcal{R}_K H-Y\\|_2^2
       +\\lambda_{\\mathrm{TV}}\\sum_{x} w_{\\mathrm{ADTC}}(x)\\,\\|\\nabla_h^+ H(x)\\|_2 ,

   分裂变量 :math:`z=\\nabla_h^+H`、:math:`w=H\\in[0,V_{\\max}]`，惩罚系数
   :math:`\\rho=0.5`、最大迭代 ``max_iters=150``、相对停机容差 ``tol=1e-5``。
   :math:`H`-更新在频域闭式精确求解（分母 :math:`M_K+\\rho L_{\\mathrm{diff}}+\\rho`，
   :math:`L_{\\mathrm{diff}}(\\mathbf{k})=4\\sin^2(\\pi k_x/p)+4\\sin^2(\\pi k_y/p)`），
   :math:`z`-更新为 ADTC 方向张量重加权各向同性软阈值（每 25 步由当前迭代场
   的结构张量各向异性度 :math:`\\mathrm{FA}` 刷新
   :math:`w_{\\mathrm{ADTC}}=1-0.55\\,\\mathrm{FA}`），
   :math:`w`-更新为盒约束投影。正则强度随**估计噪声**自适应
   :math:`\\lambda_{\\mathrm{TV}}=\\max(10^{-4},\\,0.12\\hat\\sigma_\\eta)`。
   消融变体 :func:`admm_tv_iso`（:math:`w_{\\mathrm{ADTC}}\\equiv1`）与闭式
   Tikhonov–Wiener 基线 :func:`tikhonov_l2` 一并给出。

3. **含噪相变矩阵**：4 类场 × 6 视角数 :math:`K\\in\\{4,6,8,12,16,24\\}` ×
   4 噪声级 :math:`\\sigma_\\eta\\in\\{0,2,5,10\\}`，对比 ``min_norm`` /
   ``tikhonov_l2`` / ``pocs_adtc`` / ``admm_tv_iso`` / ``admm_tv_adtc``，
   指标为 RelL2、PSNR 与纯 NumPy 全局 SSIM。

4. **6 视角非共线立体包围 Huber-IRLS 鲁棒三角测量**（:func:`triangulate_huber_irls`），
   抗高斯像素噪声与每点 1 个离群视角。

5. **固定基线长度** :math:`B_0=23.0` **的 5-DoF 无塌缩双零点外参自校准**
   （:func:`huber_irls_lm_extrinsic_5dof`），在切平面 2-DoF 基线方向 + Rodrigues
   3-DoF 旋转的参数化下，以数值 Jacobian Levenberg–Marquardt 最小化带 Huber 核
   （:math:`\\delta=0.25`）的**有符号尺度化对极几何距**。

运行方式::

    python adtc_v3_inverse.py

产出 ``inverse_v3_results.json``（``allow_nan=False``，零 NaN/Inf，体积 < 500 KB）
与 4 条自动断言 ``F1..F4``；全部通过时退出码为 0，否则为 1。

依赖：仅 Python 3.11 标准库 + NumPy（严禁引入 SciPy / PIL / matplotlib）。
"""

from __future__ import annotations

import json
import math
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 只读复用 v1.0 稳定基线
import adtc_core as core  # noqa: E402
import run_benchmarks as rb  # noqa: E402

# 只读复用 v2.0 稳定基线（严禁修改其全局状态）
from adtc_v2_inverse_pde import (  # noqa: E402
    _dodecahedron_vertices,
    _line_index,
    _psnr,
    _rel_l2,
    _view_order,
    min_norm_backproj,
    pocs_adtc_reconstruct,
    sl2_radon_forward,
)

__all__ = [
    "radon_gram_multiplier",
    "radon_adjoint",
    "verify_gram_identity",
    "forward_diff",
    "forward_diff_adjoint",
    "laplacian_spectrum",
    "estimate_noise_sigma",
    "adtc_spatial_weights",
    "admm_tv_adtc",
    "admm_tv_iso",
    "tikhonov_l2",
    "ssim_global",
    "triangulate_l2",
    "triangulate_huber_irls",
    "rodrigues",
    "tangent_basis",
    "huber_irls_lm_extrinsic_5dof",
]

# ---------------------------------------------------------------------------
# 全局口径（与 v1.0 / v2.0 保持一致）
# ---------------------------------------------------------------------------

P: int = 23                              # 素数网格尺寸（23x23 = 529 像素）
VMAX: float = 76.5                       # 统一值域上界

K_LIST: Tuple[int, ...] = (4, 6, 8, 12, 16, 24)          # 视角数
SIGMA_LIST: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0)    # 噪声标准差
FIELD_NAMES: Tuple[str, ...] = (
    "shock_vortex_field",
    "structured_scene",
    "ulam_prime_spiral",
    "random_white_noise",
)
ALGO_NAMES: Tuple[str, ...] = (
    "min_norm",
    "tikhonov_l2",
    "pocs_adtc",
    "admm_tv_iso",
    "admm_tv_adtc",
)

# ---- ADMM 超参数（规范 2.3.2 固定值） ----
ADMM_RHO: float = 0.5                    # 增广 Lagrangian 惩罚系数
ADMM_MAX_ITERS: int = 150                # 最大迭代步数
ADMM_TOL: float = 1e-5                   # 相对停机容差
ADTC_REWEIGHT_EVERY: int = 25            # ADTC 空间权重刷新周期（步）
ADTC_FA_GAIN: float = 0.55               # w_ADTC = 1 - 0.55 * FA
ADTC_SIGMA: float = 1.0                  # 结构张量周期高斯平滑尺度（像素）
LAM_TV_COEF: float = 0.12                # lambda_TV = max(1e-4, 0.12 * sigma_hat)
LAM_TV_MIN: float = 1e-4
EPS: float = 1e-12

# ---- 噪声估计器 ----
NOISE_BAND_FRAC: float = 1.0 / 3.0       # 高频带起点 |m| >= ceil(p/3)

# ---- 确定性随机种子策略 ----
NOISE_SEED_BASE: int = 700_000           # 观测噪声种子 = BASE + 1000*场序号 + 10*K + 噪声序号
GRAM_SEED: int = 2026_0301               # F1 随机复现场种子

# ---- 多视角鲁棒三角测量（规范 2.3.3-1） ----
TRI_SCALE: float = 15.0
TRI_CENTER: Tuple[float, float, float] = (11.5, 11.5, 40.0)
CAM_CENTERS: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (23.0, 0.0, 0.0),
    (11.5, 23.0, 0.0),
    (-6.0, 12.0, 6.0),
    (29.0, 12.0, 6.0),
    (11.5, -10.0, 8.0),
)
N_CAM_LIST: Tuple[int, ...] = (2, 4, 6)
SIGMA_PIX_LIST: Tuple[float, ...] = (0.0, 0.2, 0.3, 0.5, 1.0)
OUTLIER_SHIFT: float = 15.0              # 离群视角像点偏移幅度（像素）
TRI_HUBER_DELTA: float = 0.5             # 射线点距 Huber 阈值（3D 长度单位）
TRI_IRLS_ITERS: int = 15                 # Huber-IRLS 迭代步数
TRI_SEED_BASE: int = 800_000

# ---- 5-DoF 外参自校准（规范 2.3.3-2） ----
CAL_B0: float = 23.0                     # 固定基线长度
CAL_PLANE: float = 90.0                  # 成像平面 z = D
CAL_SIGMA_PIX: float = 0.15              # 像点高斯噪声
CAL_OUTLIER_FRAC: float = 0.10           # 离群外点比例
CAL_OUTLIER_SHIFT: float = 15.0          # 离群外点像点偏移幅度（像素）
CAL_HUBER_DELTA: float = 0.25            # 对极几何距 Huber 阈值
CAL_DEFLECT_DEG: float = 4.0             # 初始基线方向偏转角
CAL_DEFLECT_AZ_DEG: float = 40.0         # 初始基线方向偏转方位角
CAL_OMEGA_INIT: Tuple[float, float, float] = (0.05, -0.06, 0.05)   # 初始旋转偏转（rad）
CAL_CLOUD_N: int = 100                   # 辅助标定点个数（另加 20 个正十二面体顶点）
CAL_CLOUD_SEED: int = 2026_0301
CAL_CLOUD_X: Tuple[float, float] = (-14.0, 37.0)
CAL_CLOUD_Y: Tuple[float, float] = (-14.0, 37.0)
CAL_CLOUD_Z: Tuple[float, float] = (16.0, 66.0)
CAL_NOISE_SEED: int = 2026_0401
CAL_LM_MAX_ITERS: int = 200
CAL_LM_JAC_STEP: float = 1e-6

# ---- 断言口径 ----
F2_FIELDS: Tuple[str, ...] = ("shock_vortex_field", "structured_scene")
F2_KS: Tuple[int, ...] = (8, 12, 24)
F2_SIGMAS: Tuple[float, ...] = (2.0, 5.0, 10.0)
F2_GAIN_SIGMA: float = 5.0               # sigma >= 5 时要求 PSNR/SSIM 增益
F2_MIN_PSNR_GAIN: float = 3.0
F2_MIN_SSIM_GAIN: float = 0.08
F3_SIGMA_PIX: float = 0.3
F3_MIN_REDUCTION: float = 70.0
F4_MIN_REDUCTION: float = 60.0

# ---- JSON 输出 ----
OUT_JSON: str = "inverse_v3_results.json"
MAX_JSON_BYTES: int = 500 * 1024
SNAPSHOT_FIELDS: Tuple[str, ...] = ("shock_vortex_field", "structured_scene")
SNAPSHOT_KS: Tuple[int, ...] = (8, 24)
SNAPSHOT_SIGMAS: Tuple[float, ...] = (0.0, 5.0)
SNAPSHOT_ALGOS: Tuple[str, ...] = ("min_norm", "pocs_adtc", "admm_tv_adtc")


# ---------------------------------------------------------------------------
# 通用工具：JSON 安全化与紧凑序列化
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


def _dumps(obj: Any, level: int = 0, indent: int = 1) -> str:
    """结构化 JSON 序列化：字典/列表逐行缩进，纯数值数组单行紧凑输出。

    这样既保持可读性，又把 23x23 场快照的体积压到 500 KB 以内。
    全程 ``allow_nan=False``，任何 NaN/Inf 都会在序列化阶段直接抛错。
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


def _r(x: float, nd: int = 6) -> float:
    """四舍五入到 ``nd`` 位小数（仅用于 JSON 体积控制，不改变判定口径）。"""
    v = round(float(x), nd)
    return 0.0 if v == 0.0 else v


def _round1(a: Any) -> List[List[float]]:
    """把二维数组四舍五入到 1 位小数并转成纯 Python 嵌套列表（消除 -0.0）。"""
    arr = np.asarray(a, dtype=np.float64)
    r = np.round(arr, 1)
    r = np.where(r == 0.0, 0.0, r)
    return [[float(v) for v in row] for row in r]


# ---------------------------------------------------------------------------
# 1. 定理 3A：算术 Radon 正规算子的 2D DFT 对角化
# ---------------------------------------------------------------------------


def radon_gram_multiplier(p: int, dir_indices: Sequence[int]) -> np.ndarray:
    """构造正规算子 :math:`\\mathcal{R}_K^\\top\\mathcal{R}_K` 的 2D DFT 特征值 :math:`M_K`。

    方向编号约定与 :func:`adtc_v2_inverse_pde._line_index` 完全一致：

    * ``d = 0..p-1``：有限斜率族 ``c ≡ d·r + b (mod p)``，其投影的 1D DFT 第 ``m`` 个
      系数落在二维频点 ``(u, v) = (-d·m, m) (mod p)``，即过原点的频率直线
      :math:`\\ell_{d^\\perp}`；
    * ``d = p``：无穷远斜率族 ``r ≡ b``，落在 ``(m, 0)``。

    因此 :math:`M_K(\\mathbf{k}) = \\frac{1}{p}\\#\\{d\\in K:\\mathbf{k}\\in\\ell_{d^\\perp}\\}`，
    特别地 :math:`M_K(0,0)=k/p`（零频点被全部 ``k`` 个方向命中）。
    """
    p = int(p)
    m = np.arange(p, dtype=np.int64)
    cnt = np.zeros((p, p), dtype=np.float64)
    for d in dir_indices:
        d = int(d)
        if d == p:
            u = m
            v = np.zeros(p, dtype=np.int64)
        else:
            u = (-d * m) % p
            v = m
        cnt[u, v] += 1.0
    return cnt / float(p)


def radon_adjoint(Y: Dict[int, np.ndarray], dir_indices: Sequence[int], p: int) -> np.ndarray:
    """算术 Radon 正变换的精确伴随 :math:`(\\mathcal{R}_K^\\top Y)(r,c)=\\tfrac1p\\sum_{d\\in K}Y_d(b_d(r,c))`。

    由内积恒等式
    :math:`\\langle \\mathcal{R}_dH,Y_d\\rangle=\\sum_b\\frac1p\\sum_{x:b_d(x)=b}H(x)Y_d(b)
    =\\sum_x H(x)\\cdot\\frac1p Y_d(b_d(x))` 直接导出，故该算子严格是伴随（无任何近似）。
    """
    p = int(p)
    idx = _line_index(p)
    out = np.zeros((p, p), dtype=np.float64)
    for d in dir_indices:
        d = int(d)
        out += np.asarray(Y[d], dtype=np.float64)[idx[d]].reshape(p, p)
    return out / float(p)


def verify_gram_identity(fields: Dict[str, np.ndarray], p: int = P) -> Dict[str, Any]:
    """定理 3A 的数值验证：直接伴随作用 vs 频域对角化作用。

    对每个场与每个视角数 :math:`K\\in\\{4,6,8,12,16,24\\}`，比较

    * 直接作用：``R_K^T (R_K H)``（两次数组索引 + 求和）；
    * 频域作用：``F^{-1}(M_K * F(H))``（一次 2D FFT + 逐点乘法 + 一次逆 FFT）。

    返回每个工况的最大绝对误差以及全局最大值、``M_K(0,0)`` 校验与零空间维数。
    """
    p = int(p)
    rows: List[Dict[str, Any]] = []
    worst = 0.0
    dc_ok = True
    for name, H in fields.items():
        order = _view_order(H)
        for k in K_LIST:
            dirs = [int(d) for d in order[: int(k)]]
            projs = sl2_radon_forward(H, dirs)
            direct = radon_adjoint(projs, dirs, p)
            MK = radon_gram_multiplier(p, dirs)
            spectral = np.fft.ifft2(MK * np.fft.fft2(H)).real
            err = float(np.max(np.abs(direct - spectral)))
            worst = max(worst, err)
            dc = float(MK[0, 0])
            if abs(dc - float(k) / float(p)) > 1e-15:
                dc_ok = False
            rows.append(
                {
                    "field": name,
                    "k": int(k),
                    "dir_indices": dirs,
                    "M_K_dc": dc,
                    "M_K_dc_theory": float(k) / float(p),
                    "M_K_max": float(np.max(MK)),
                    "null_space_dim": int((p - 1) * (p + 1 - int(k))),
                    "max_abs_error": err,
                }
            )
    # 额外随机复现场（打破任何"恰好对偶"的巧合）
    rng = np.random.default_rng(GRAM_SEED)
    Hr = rng.normal(size=(p, p))
    random_rows: List[Dict[str, Any]] = []
    for k in (4, 8, 24):
        dirs = list(range(int(k)))
        projs = sl2_radon_forward(Hr, dirs)
        direct = radon_adjoint(projs, dirs, p)
        MK = radon_gram_multiplier(p, dirs)
        spectral = np.fft.ifft2(MK * np.fft.fft2(Hr)).real
        err = float(np.max(np.abs(direct - spectral)))
        worst = max(worst, err)
        random_rows.append({"k": int(k), "max_abs_error": err})
    return {
        "rows": rows,
        "random_field_rows": random_rows,
        "max_abs_error": worst,
        "dc_multiplier_ok": bool(dc_ok),
        "n_checks": len(rows) + len(random_rows),
    }


# ---------------------------------------------------------------------------
# 2. ADMM TV+ADTC 变分求解器
# ---------------------------------------------------------------------------


def forward_diff(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """周期**前向差分**梯度 :math:`\\nabla_h^+H=(\\mathrm{roll}(H,-1,1)-H,\\ \\mathrm{roll}(H,-1,0)-H)`。

    区别于 ``adtc_core._torus_gradient`` 的中心差分：前向差分没有高频棋盘格零模，
    其负伴随恰为周期后向散度，特征值严格等于 :math:`4\\sin^2(\\pi k/p)`。
    """
    return np.roll(H, -1, axis=1) - H, np.roll(H, -1, axis=0) - H


def forward_diff_adjoint(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """前向差分的精确伴随（周期后向散度）

    :math:`(\\nabla_h^+)^\\top(p_x,p_y)=(\\mathrm{roll}(p_x,1,1)-p_x)+(\\mathrm{roll}(p_y,1,0)-p_y)`。
    """
    return (np.roll(px, 1, axis=1) - px) + (np.roll(py, 1, axis=0) - py)


def laplacian_spectrum(p: int) -> np.ndarray:
    """周期负拉普拉斯特征值 :math:`L_{\\mathrm{diff}}(\\mathbf{k})=4\\sin^2(\\pi k_x/p)+4\\sin^2(\\pi k_y/p)`。

    数组第 0 轴为 ``y``、第 1 轴为 ``x``，故 ``L[k_y, k_x]``。
    """
    p = int(p)
    k = np.arange(p, dtype=np.float64)
    s = 4.0 * np.sin(np.pi * k / float(p)) ** 2
    return s[None, :] + s[:, None]


def estimate_noise_sigma(Y: Dict[int, np.ndarray], dir_indices: Sequence[int], p: int) -> float:
    """由观测投影的高频带复系数模平方中位数估计噪声标准差 :math:`\\hat\\sigma_\\eta`。

    原理：对方向 ``d`` 的线均值序列 ``Y_d(b)``（长度 ``p``，关于 ``b`` 周期），信号分量
    ``R_d H`` 的 1D DFT 系数 :math:`\\widehat{R_dH}(m)=\\tfrac1p\\widehat{H}(-dm,m)` 在高频带
    上被 :math:`1/p` 压低，而白噪声分量满足 :math:`|\\mathcal{F}(\\eta_d)(m)|^2/(p\\sigma_\\eta^2)
    \\sim\\mathrm{Exp}(1)`（中位数 :math:`\\ln 2`）。取高频带 ``|m|\\ge\\lceil p/3\\rceil`` 上全部
    ``(d, m)`` 的模平方中位数，得到对信号谱泄漏鲁棒的估计

    .. math:: \\hat\\sigma_\\eta=\\sqrt{\\frac{\\mathrm{median}\\,|\\mathcal{F}(Y_d)(m)|^2}{p\\ln 2}} .
    """
    p = int(p)
    lo = int(math.ceil(float(p) * NOISE_BAND_FRAC))
    m = np.arange(p)
    mc = np.where(m <= p // 2, m, m - p)
    band = np.abs(mc) >= lo
    vals: List[np.ndarray] = []
    for d in dir_indices:
        F = np.fft.fft(np.asarray(Y[int(d)], dtype=np.float64))
        vals.append(np.abs(F[band]) ** 2)
    allv = np.concatenate(vals)
    return math.sqrt(float(np.median(allv)) / (float(p) * math.log(2.0)))


def adtc_spatial_weights(H: np.ndarray, sigma: float = ADTC_SIGMA) -> np.ndarray:
    """由当前迭代场计算 ADTC 空间权重 :math:`w_{\\mathrm{ADTC}}(x)=1-0.55\\,\\mathrm{FA}(x)`。

    高相干边缘（``FA`` 大）处权重下降 → 减罚保锐；平坦噪声区（``FA`` 小）保持全额 TV 降噪。
    """
    FA = core.compute_structure_tensor(H, sigma=float(sigma))["FA"]
    return 1.0 - ADTC_FA_GAIN * np.clip(FA, 0.0, 1.0)


def admm_tv_adtc(
    Y: Dict[int, np.ndarray],
    dir_indices: Sequence[int],
    p: int,
    sigma_eta: float,
    *,
    vmax: float = VMAX,
    rho: float = ADMM_RHO,
    max_iters: int = ADMM_MAX_ITERS,
    tol: float = ADMM_TOL,
    lam_tv: Optional[float] = None,
    adaptive: bool = True,
    st_sigma: float = ADTC_SIGMA,
    warm_start: bool = True,
) -> Dict[str, Any]:
    """ADMM TV+ADTC 求解器（``adaptive=True`` 为主求解器，``adaptive=False`` 为各向同性消融）。

    增广 Lagrangian（分裂 :math:`z=\\nabla_h^+H`、:math:`w=H\\in[0,V_{\\max}]`）::

        L = 1/2||R_K H - Y||^2 + lambda*sum_x w(x)||z(x)||_2 + I_[0,vmax](w)
            + <u, grad+H - z> + <u_b, H - w> + rho/2||grad+H - z||^2 + rho/2||H - w||^2

    * **H-更新（频域闭式精确求解）**

      .. math::
          H^{(t+1)}=\\mathcal{F}^{-1}\\!\\left(
          \\frac{\\mathcal{F}(\\mathcal{R}_K^\\top Y)+\\rho\\,\\mathcal{F}\\big((\\nabla_h^+)^\\top(z-u)+w-u_b\\big)}
          {M_K+\\rho L_{\\mathrm{diff}}+\\rho}\\right)

    * **z-更新（ADTC 重加权各向同性软阈值）**：:math:`v=\\nabla_h^+H^{(t+1)}+u`，
      :math:`\\tau(x)=\\lambda w_{\\mathrm{ADTC}}(x)/\\rho`，
      :math:`z=\\max(0,1-\\tau/(\\|v\\|_2+10^{-12}))v`；
    * **w-更新**：:math:`w=\\mathrm{clip}(H^{(t+1)}+u_b,0,V_{\\max})`；
    * **对偶更新**：标准 ADMM 对偶步。

    每 ``ADTC_REWEIGHT_EVERY`` 步由当前迭代场刷新 ``w_ADTC``。
    停机判据为相邻两步 ``H`` 的相对 Frobenius 变化 ``< tol``；上限 ``max_iters``。

    返回字典含 ``H``（盒约束可行解 ``w``）、``iters``、``rel_change``、``lambda_tv``、
    ``primal_residual``、``dual_residual`` 与最终 ``w_adtc`` 的统计量。
    """
    p = int(p)
    dirs = [int(d) for d in dir_indices]
    lam = float(lam_tv) if lam_tv is not None else max(LAM_TV_MIN, LAM_TV_COEF * float(sigma_eta))
    MK = radon_gram_multiplier(p, dirs)
    denom = MK + float(rho) * laplacian_spectrum(p) + float(rho)
    FtRtY = np.fft.fft2(radon_adjoint(Y, dirs, p))

    # 初值：以裁剪后的最小范数反投影热启动（零噪声时即精确解，避免无谓的慢收敛）
    if warm_start:
        H0 = np.clip(min_norm_backproj(Y, dirs, p), 0.0, float(vmax))
        zx, zy = forward_diff(H0)
        w = H0.copy()
    else:
        zx = np.zeros((p, p), dtype=np.float64)
        zy = np.zeros((p, p), dtype=np.float64)
        w = np.zeros((p, p), dtype=np.float64)
    ux = np.zeros((p, p), dtype=np.float64)
    uy = np.zeros((p, p), dtype=np.float64)
    ub = np.zeros((p, p), dtype=np.float64)
    w_adtc = np.ones((p, p), dtype=np.float64)
    H = np.zeros((p, p), dtype=np.float64)

    rel = 1.0
    primal = 0.0
    dual = 0.0
    it = 0
    for t in range(int(max_iters)):
        it = t + 1
        rhs = forward_diff_adjoint(zx - ux, zy - uy) + (w - ub)
        H_new = np.fft.ifft2((FtRtY + float(rho) * np.fft.fft2(rhs)) / denom).real
        if adaptive and (t % ADTC_REWEIGHT_EVERY == 0):
            w_adtc = adtc_spatial_weights(H_new, sigma=st_sigma)
        gx, gy = forward_diff(H_new)
        vx = gx + ux
        vy = gy + uy
        nrm = np.sqrt(vx * vx + vy * vy)
        tau = lam * w_adtc / float(rho)
        shrink = np.maximum(0.0, 1.0 - tau / (nrm + EPS))
        zx_new = shrink * vx
        zy_new = shrink * vy
        w_new = np.clip(H_new + ub, 0.0, float(vmax))

        # 原始残差 / 对偶残差（收敛诊断）
        primal = float(
            math.sqrt(
                float(np.sum((gx - zx_new) ** 2) + np.sum((gy - zy_new) ** 2) + np.sum((H_new - w_new) ** 2))
            )
        )
        dual = float(
            math.sqrt(
                float(
                    np.sum((zx_new - zx) ** 2)
                    + np.sum((zy_new - zy) ** 2)
                    + np.sum((w_new - w) ** 2)
                )
            )
        )

        ux = ux + (gx - zx_new)
        uy = uy + (gy - zy_new)
        ub = ub + (H_new - w_new)
        zx, zy, w = zx_new, zy_new, w_new

        rel = float(np.linalg.norm(H_new - H)) / max(float(np.linalg.norm(H)), EPS)
        H = H_new
        if rel < float(tol):
            break

    return {
        "H": w,                       # 盒约束可行解（ADMM 收敛时 w -> H）
        "H_raw": H,
        "iters": int(it),
        "rel_change": float(rel),
        "converged": bool(rel < float(tol)),
        "lambda_tv": float(lam),
        "primal_residual": float(primal),
        "dual_residual": float(dual),
        "w_adtc_mean": float(np.mean(w_adtc)),
        "w_adtc_min": float(np.min(w_adtc)),
    }


def admm_tv_iso(Y, dir_indices, p, sigma_eta, **kw) -> Dict[str, Any]:
    """纯各向同性 TV 消融变体（:math:`w_{\\mathrm{ADTC}}\\equiv 1`）。"""
    kw.pop("adaptive", None)
    return admm_tv_adtc(Y, dir_indices, p, sigma_eta, adaptive=False, **kw)


def tikhonov_l2(
    Y: Dict[int, np.ndarray], dir_indices: Sequence[int], p: int, sigma_eta: float
) -> Dict[str, Any]:
    """闭式 Tikhonov–Wiener 基线。

    求解 :math:`\\min_H\\frac12\\|\\mathcal{R}_KH-Y\\|_2^2+\\frac{\\alpha}{2}\\|H\\|_2^2`，
    频域闭式 :math:`\\widehat H=\\mathcal{F}(\\mathcal{R}_K^\\top Y)/(M_K+\\alpha)`。
    Wiener 最优的 :math:`\\alpha` 等于噪声-信号功率比 :math:`\\sigma_\\eta^2/\\mathrm{Var}(H)`，
    其中 :math:`\\mathrm{Var}(H)` 由各方向线均值方差的平均扣噪声后估计。
    """
    p = int(p)
    dirs = [int(d) for d in dir_indices]
    MK = radon_gram_multiplier(p, dirs)
    vars_ = [float(np.var(np.asarray(Y[d], dtype=np.float64))) for d in dirs]
    var_est = max(1e-3, float(np.mean(vars_)) - float(sigma_eta) ** 2)
    alpha = max(1e-6, float(sigma_eta) ** 2 / var_est)
    RtY = radon_adjoint(Y, dirs, p)
    H = np.fft.ifft2(np.fft.fft2(RtY) / (MK + alpha)).real
    return {"H": H, "alpha": float(alpha), "var_est": float(var_est)}


# ---------------------------------------------------------------------------
# 3. 评估指标
# ---------------------------------------------------------------------------


def ssim_global(x: np.ndarray, y: np.ndarray, vmax: float = VMAX) -> float:
    """纯 NumPy 全局 SSIM（规范 2.3.2 口径）。

    .. math::
        \\mathrm{SSIM}(x,y)=\\frac{(2\\mu_x\\mu_y+C_1)(2\\sigma_{xy}+C_2)}
        {(\\mu_x^2+\\mu_y^2+C_1)(\\sigma_x^2+\\sigma_y^2+C_2)},\\quad
        C_1=(0.01V_{\\max})^2,\\ C_2=(0.03V_{\\max})^2 .

    均值 / 方差 / 协方差均在**整幅场**上以总体（biased）口径计算，故为"全局 SSIM"。
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    c1 = (0.01 * float(vmax)) ** 2
    c2 = (0.03 * float(vmax)) ** 2
    mx = float(np.mean(x))
    my = float(np.mean(y))
    dx = x - mx
    dy = y - my
    vx = float(np.mean(dx * dx))
    vy = float(np.mean(dy * dy))
    cxy = float(np.mean(dx * dy))
    num = (2.0 * mx * my + c1) * (2.0 * cxy + c2)
    den = (mx * mx + my * my + c1) * (vx + vy + c2)
    return float(num / den) if abs(den) > 1e-30 else 0.0


# ---------------------------------------------------------------------------
# 4. 含噪相变实验矩阵
# ---------------------------------------------------------------------------


def build_fields() -> Dict[str, np.ndarray]:
    """构造 4 类测试场（只读复用 v1.0 生成器，值域统一 ``[0, 76.5]``）。"""
    return {
        "shock_vortex_field": rb.gen_shock_vortex_field(),
        "structured_scene": rb.gen_structured_scene(),
        "ulam_prime_spiral": rb.gen_ulam_prime_spiral(),
        "random_white_noise": rb.gen_random_white_noise(seed=0),
    }


def noisy_projections(
    H: np.ndarray, dirs: Sequence[int], sigma: float, seed: int, p: int = P
) -> Dict[int, np.ndarray]:
    """生成含噪观测 :math:`Y=\\mathcal{R}_KH^\\star+\\eta`（:math:`\\eta\\sim\\mathcal{N}(0,\\sigma^2)`）。"""
    projs = sl2_radon_forward(H, list(dirs))
    rng = np.random.default_rng(int(seed))
    return {int(d): projs[int(d)] + rng.normal(0.0, float(sigma), size=int(p)) for d in dirs}


def run_phase_transition(fields: Dict[str, np.ndarray], p: int = P) -> Dict[str, Any]:
    """含噪相变实验矩阵：4 场 × 6 视角 × 4 噪声级 × 5 算法。"""
    p = int(p)
    out: Dict[str, Any] = {}
    snapshots: Dict[str, Any] = {}
    noise_est_rows: List[Dict[str, Any]] = []
    for fi, name in enumerate(FIELD_NAMES):
        H = fields[name]
        order = [int(d) for d in _view_order(H)]
        rows: List[Dict[str, Any]] = []
        for k in K_LIST:
            dirs = order[: int(k)]
            for si, sg in enumerate(SIGMA_LIST):
                seed = NOISE_SEED_BASE + 1000 * fi + 10 * int(k) + si
                Y = noisy_projections(H, dirs, sg, seed, p)
                sigma_hat = estimate_noise_sigma(Y, dirs, p)
                noise_est_rows.append(
                    {
                        "field": name,
                        "k": int(k),
                        "sigma": float(sg),
                        "sigma_hat": float(sigma_hat),
                    }
                )
                recs: Dict[str, np.ndarray] = {}
                mn = min_norm_backproj(Y, dirs, p)
                recs["min_norm"] = mn
                tk = tikhonov_l2(Y, dirs, p, sigma_hat)
                recs["tikhonov_l2"] = tk["H"]
                recs["pocs_adtc"] = pocs_adtc_reconstruct(Y, dirs, p)
                sol_iso = admm_tv_iso(Y, dirs, p, sigma_hat)
                recs["admm_tv_iso"] = sol_iso["H"]
                sol_ad = admm_tv_adtc(Y, dirs, p, sigma_hat)
                recs["admm_tv_adtc"] = sol_ad["H"]

                row: Dict[str, Any] = {
                    "k": int(k),
                    "sigma": float(sg),
                    "sigma_hat": _r(sigma_hat, 4),
                    "lambda_tv": _r(sol_ad["lambda_tv"], 6),
                    "tikhonov_alpha": _r(tk["alpha"], 6),
                    "ghost_dim": int((p - 1) * (p + 1 - int(k))),
                    "admm_iters": int(sol_ad["iters"]),
                    "admm_iters_iso": int(sol_iso["iters"]),
                    "admm_converged": bool(sol_ad["converged"]),
                    "admm_primal_residual": _r(sol_ad["primal_residual"], 6),
                    "admm_w_adtc_mean": _r(sol_ad["w_adtc_mean"], 6),
                }
                for algo in ALGO_NAMES:
                    x = recs[algo]
                    row[f"rel_l2_{algo}"] = _r(_rel_l2(x, H), 6)
                    row[f"psnr_{algo}"] = _r(_psnr(x, H, vmax=VMAX), 4)
                    row[f"ssim_{algo}"] = _r(ssim_global(x, H), 6)
                rows.append(row)

                if (
                    name in SNAPSHOT_FIELDS
                    and int(k) in SNAPSHOT_KS
                    and float(sg) in SNAPSHOT_SIGMAS
                ):
                    key = f"{name}|k={int(k)}|sigma={float(sg):.1f}"
                    snap: Dict[str, Any] = {"orig": _round1(H)}
                    for algo in SNAPSHOT_ALGOS:
                        snap[algo] = _round1(recs[algo])
                    snapshots[key] = snap
        out[name] = {"view_order": order, "rows": rows}
    return {"fields": out, "snapshots": snapshots, "noise_estimation": noise_est_rows}


# ---------------------------------------------------------------------------
# 5. 多视角鲁棒三角测量
# ---------------------------------------------------------------------------


def central_project(P3: np.ndarray, O: np.ndarray, D: float = CAL_PLANE) -> np.ndarray:
    """中心射影：把三维点投影到成像平面 ``z = D``。

    .. math:: q=O+\\frac{D-O_z}{P_z-O_z}(P-O)
    """
    P3 = np.asarray(P3, dtype=np.float64)
    O = np.asarray(O, dtype=np.float64)
    s = (float(D) - O[2]) / (P3[:, 2] - O[2])
    return O[None, :] + s[:, None] * (P3 - O[None, :])


def unit_rays(q: np.ndarray, O: np.ndarray) -> np.ndarray:
    """由像点与投影中心构造单位射线方向。"""
    d = np.asarray(q, dtype=np.float64) - np.asarray(O, dtype=np.float64)[None, :]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def triangulate_l2(us: np.ndarray, Os: np.ndarray) -> np.ndarray:
    """普通 :math:`L^2` 多射线最小二乘交会。

    解法方程 :math:`\\sum_i (I-\\hat d_i\\hat d_i^\\top)(X-O_i)=0`，即
    :math:`A X=b`，:math:`A=\\sum_i(I-\\hat d_i\\hat d_i^\\top)`，
    :math:`b=\\sum_i(I-\\hat d_i\\hat d_i^\\top)O_i`。

    参数 ``us`` 形状 ``(n, m, 3)``（``n`` 点 × ``m`` 视角的单位射线方向），
    ``Os`` 形状 ``(m, 3)``。
    """
    n, m, _ = us.shape
    A = np.zeros((n, 3, 3), dtype=np.float64)
    b = np.zeros((n, 3), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for i in range(m):
        d = us[:, i, :]
        Pm = eye[None, :, :] - d[:, :, None] * d[:, None, :]
        A += Pm
        b += np.einsum("nij,j->ni", Pm, Os[i])
    return np.linalg.solve(A, b[..., None])[..., 0]


def triangulate_huber_irls(
    us: np.ndarray,
    Os: np.ndarray,
    delta: float = TRI_HUBER_DELTA,
    iters: int = TRI_IRLS_ITERS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Huber-IRLS 鲁棒三角测量。

    以射线点距 :math:`r_i=\\|(I-\\hat d_i\\hat d_i^\\top)(X-O_i)\\|_2` 计算 Huber 权重
    :math:`w_i=\\min(1,\\delta_{\\mathrm{Huber}}/r_i)`，迭代 ``iters`` 步重解加权法方程。
    离群视角的 :math:`r_i` 远大于 :math:`\\delta`，权重按 :math:`\\delta/r_i` 衰减，
    从而被自动剔除。

    返回 ``(重建点, 最终权重)``。
    """
    n, m, _ = us.shape
    X = triangulate_l2(us, Os)
    wts = np.ones((n, m), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for _ in range(int(iters)):
        A = np.zeros((n, 3, 3), dtype=np.float64)
        b = np.zeros((n, 3), dtype=np.float64)
        for i in range(m):
            d = us[:, i, :]
            Pm = eye[None, :, :] - d[:, :, None] * d[:, None, :]
            r = np.linalg.norm(
                np.einsum("nij,nj->ni", Pm, X - Os[i][None, :]), axis=1
            )
            w = np.minimum(1.0, float(delta) / np.maximum(r, EPS))
            wts[:, i] = w
            A += w[:, None, None] * Pm
            b += w[:, None] * np.einsum("nij,j->ni", Pm, Os[i])
        X = np.linalg.solve(A, b[..., None])[..., 0]
    return X, wts


def run_multiview_triangulation() -> Dict[str, Any]:
    """多视角鲁棒三角测量实验（含噪 + 1 视角离群外点）。"""
    verts = _dodecahedron_vertices(TRI_SCALE, TRI_CENTER)
    n = int(verts.shape[0])
    centers = np.asarray(CAM_CENTERS, dtype=np.float64)
    configs: List[Dict[str, Any]] = []
    for ncam in N_CAM_LIST:
        Os = centers[: int(ncam)]
        outlier_modes = (0, 1) if int(ncam) == 6 else (0,)
        for spix in SIGMA_PIX_LIST:
            for n_out in outlier_modes:
                seed = (
                    TRI_SEED_BASE
                    + 1000 * int(ncam)
                    + 10 * int(round(float(spix) * 10))
                    + int(n_out)
                )
                rng = np.random.default_rng(seed)
                bad_view = rng.integers(0, int(ncam), size=n) if n_out else None
                us = np.zeros((n, int(ncam), 3), dtype=np.float64)
                for i in range(int(ncam)):
                    q = central_project(verts, Os[i], CAL_PLANE)
                    q = q + rng.normal(0.0, float(spix), size=q.shape)
                    if n_out:
                        sel = bad_view == i
                        cnt = int(sel.sum())
                        if cnt:
                            ang = rng.uniform(0.0, 2.0 * math.pi, size=cnt)
                            q[sel, 0] += OUTLIER_SHIFT * np.cos(ang)
                            q[sel, 1] += OUTLIER_SHIFT * np.sin(ang)
                    us[:, i, :] = unit_rays(q, Os[i])
                x_l2 = triangulate_l2(us, Os)
                x_hb, wts = triangulate_huber_irls(us, Os)
                e_l2 = np.linalg.norm(x_l2 - verts, axis=1)
                e_hb = np.linalg.norm(x_hb - verts, axis=1)
                m_l2 = float(np.mean(e_l2))
                m_hb = float(np.mean(e_hb))
                red = 100.0 * (m_l2 - m_hb) / m_l2 if m_l2 > 1e-30 else 0.0
                configs.append(
                    {
                        "n_cam": int(ncam),
                        "sigma_pix": float(spix),
                        "n_outlier_views_per_point": int(n_out),
                        "mean_err_l2": _r(m_l2, 6),
                        "mean_err_huber": _r(m_hb, 6),
                        "max_err_l2": _r(float(np.max(e_l2)), 6),
                        "max_err_huber": _r(float(np.max(e_hb)), 6),
                        "median_err_l2": _r(float(np.median(e_l2)), 6),
                        "median_err_huber": _r(float(np.median(e_hb)), 6),
                        "reduction_pct": _r(red, 4),
                        "mean_min_weight": _r(float(np.mean(np.min(wts, axis=1))), 6),
                        "seed": int(seed),
                    }
                )
    return {
        "n_points": n,
        "camera_centers": [list(map(float, c)) for c in centers],
        "plane_z": CAL_PLANE,
        "dodecahedron_scale": TRI_SCALE,
        "dodecahedron_center": list(TRI_CENTER),
        "huber_delta": TRI_HUBER_DELTA,
        "irls_iters": TRI_IRLS_ITERS,
        "outlier_shift": OUTLIER_SHIFT,
        "configs": configs,
    }


# ---------------------------------------------------------------------------
# 6. 固定基线长度的 5-DoF 无塌缩双零点外参自校准
# ---------------------------------------------------------------------------


def rodrigues(omega: np.ndarray) -> np.ndarray:
    """Rodrigues 公式：:math:`R=\\exp([\\boldsymbol\\omega]_\\times)`。"""
    w = np.asarray(omega, dtype=np.float64)
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3, dtype=np.float64)
    k = w / th
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64
    )
    return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def tangent_basis(b0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """单位向量 ``b0`` 处切平面的正交基 :math:`\\{\\mathbf{e}_1,\\mathbf{e}_2\\}`。"""
    b0 = np.asarray(b0, dtype=np.float64)
    b0 = b0 / np.linalg.norm(b0)
    a = np.array([0.0, 0.0, 1.0]) if abs(b0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(b0, a)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(b0, e1)
    return e1, e2


def calibration_points() -> np.ndarray:
    """双零点自校准标定点集：20 个正十二面体顶点 + 100 个辅助体分布点（固定种子）。

    辅助点均匀分布在包含正十二面体的成像体
    ``[-14,37] x [-14,37] x [16,66]`` 内，提供充分的深度多样性以保证 5-DoF 可辨识性。
    """
    verts = _dodecahedron_vertices(TRI_SCALE, TRI_CENTER)
    rng = np.random.default_rng(CAL_CLOUD_SEED)
    cloud = np.stack(
        [
            rng.uniform(CAL_CLOUD_X[0], CAL_CLOUD_X[1], CAL_CLOUD_N),
            rng.uniform(CAL_CLOUD_Y[0], CAL_CLOUD_Y[1], CAL_CLOUD_N),
            rng.uniform(CAL_CLOUD_Z[0], CAL_CLOUD_Z[1], CAL_CLOUD_N),
        ],
        axis=1,
    )
    return np.vstack([verts, cloud])


def huber_irls_lm_extrinsic_5dof(
    u1: np.ndarray,
    u2: np.ndarray,
    b0: np.ndarray,
    R_init: np.ndarray,
    B0: float = CAL_B0,
    delta: float = CAL_HUBER_DELTA,
    max_iters: int = CAL_LM_MAX_ITERS,
    jac_step: float = CAL_LM_JAC_STEP,
) -> Dict[str, Any]:
    """5-DoF 无塌缩外参自校准（Huber-IRLS Levenberg–Marquardt）。

    参数化 :math:`\\theta=(\\delta\\alpha_1,\\delta\\alpha_2,\\omega_x,\\omega_y,\\omega_z)`：

    * 单位基线方向在初始方向 ``b0`` 的切平面内更新
      :math:`\\hat b(\\theta)=\\mathrm{normalize}(\\hat b_0+\\delta\\alpha_1\\mathbf{e}_1+\\delta\\alpha_2\\mathbf{e}_2)`，
      相机 2 中心固定为 :math:`O_2(\\theta)=O_1+B_0\\hat b(\\theta)`——**基线长度恒等于**
      :math:`B_0`，从参数化层面根除 :math:`O_2\\to O_1` 的平庸塌缩解；
    * 旋转以 Rodrigues 公式更新 :math:`R(\\theta)=\\exp([\\boldsymbol\\omega]_\\times)R_{2,\\mathrm{init}}`。

    目标函数为带 Huber 核（:math:`\\delta`）的**有符号尺度化对极几何距**

    .. math::
        \\min_\\theta\\sum_j \\rho_{\\mathrm{Huber}}\\left(
        B_0\\frac{\\hat b(\\theta)\\cdot\\big(u_{1,j}\\times R(\\theta)u_{2,j}\\big)}
        {\\|u_{1,j}\\times R(\\theta)u_{2,j}\\|_2}\\right),

    该残差恰为两条异面射线的 3D 最近距离（已乘回基线尺度 :math:`B_0`）。
    求解采用**数值 Jacobian**（前向差分，步长 ``jac_step``）的 Levenberg–Marquardt，
    每步以当前残差计算 Huber IRLS 权重 :math:`w_j=\\min(1,\\delta/|r_j|)`，
    求解 :math:`(J^\\top W J+\\lambda\\,\\mathrm{diag}(J^\\top W J))\\Delta\\theta=-J^\\top W r`，
    并以 Huber 代价单调下降作为步长接受判据（Marquardt 阻尼自适应缩放）。
    """
    n = int(u1.shape[0])
    e1, e2 = tangent_basis(b0)

    def unpack(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b = np.asarray(b0, dtype=np.float64) + theta[0] * e1 + theta[1] * e2
        b = b / np.linalg.norm(b)
        R = rodrigues(theta[2:5]) @ np.asarray(R_init, dtype=np.float64)
        return b, R

    def residuals(theta: np.ndarray) -> np.ndarray:
        b, R = unpack(theta)
        cr = np.cross(u1, u2 @ R.T)
        return float(B0) * (cr @ b) / np.maximum(np.linalg.norm(cr, axis=1), EPS)

    def huber_cost(r: np.ndarray) -> float:
        a = np.abs(r)
        return float(
            np.sum(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta)))
        )

    theta = np.zeros(5, dtype=np.float64)
    r = residuals(theta)
    cost = huber_cost(r)
    cost0 = cost
    lam = 1e-3
    it = 0
    stopped = "max_iters"
    for it in range(1, int(max_iters) + 1):
        J = np.zeros((n, 5), dtype=np.float64)
        for j in range(5):
            tp = theta.copy()
            tp[j] += float(jac_step)
            J[:, j] = (residuals(tp) - r) / float(jac_step)
        a = np.abs(r)
        w = np.where(a <= delta, 1.0, delta / np.maximum(a, EPS))
        JW = J * w[:, None]
        Hm = JW.T @ J
        g = JW.T @ r
        diag = np.diag(np.diag(Hm)) + 1e-12 * np.eye(5)
        accepted = False
        imp = 1.0
        for _ in range(40):
            try:
                dth = -np.linalg.solve(Hm + lam * diag, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            rn = residuals(theta + dth)
            cn = huber_cost(rn)
            if cn < cost:
                imp = (cost - cn) / max(cost, 1e-30)
                theta = theta + dth
                r = rn
                cost = cn
                lam = max(lam * 0.3, 1e-14)
                accepted = True
                break
            lam *= 5.0
        if not accepted:
            stopped = "no_descent"
            break
        if imp < 1e-12:
            stopped = "rel_improvement"
            break

    b, R = unpack(theta)
    return {
        "theta": theta,
        "baseline_dir": b,
        "R": R,
        "O2": float(B0) * b,
        "iters": int(it),
        "stop_reason": stopped,
        "cost_init": float(cost0),
        "cost_final": float(cost),
        "residuals": r,
    }


def run_extrinsic_self_calibration() -> Dict[str, Any]:
    """含噪双零点 5-DoF 外参自校准实验（规范 2.3.3-2）。"""
    P3 = calibration_points()
    n = int(P3.shape[0])
    O1 = np.zeros(3, dtype=np.float64)
    O2_true = np.array([CAL_B0, 0.0, 0.0], dtype=np.float64)

    q1 = central_project(P3, O1, CAL_PLANE)
    q2 = central_project(P3, O2_true, CAL_PLANE)   # 真值 R_true = I（相机 2 坐标系 = 世界系）

    rng = np.random.default_rng(CAL_NOISE_SEED)
    q1n = q1 + rng.normal(0.0, CAL_SIGMA_PIX, size=q1.shape)
    q2n = q2 + rng.normal(0.0, CAL_SIGMA_PIX, size=q2.shape)
    n_out = int(round(CAL_OUTLIER_FRAC * n))
    out_idx = rng.choice(n, size=n_out, replace=False)
    inlier = np.ones(n, dtype=bool)
    inlier[out_idx] = False
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_out)
    q2n[out_idx, 0] += CAL_OUTLIER_SHIFT * np.cos(ang)
    q2n[out_idx, 1] += CAL_OUTLIER_SHIFT * np.sin(ang)

    u1 = unit_rays(q1n, O1)
    u2 = unit_rays(q2n, O2_true)   # 相机 2 坐标系下的射线方向

    psi = math.radians(CAL_DEFLECT_DEG)
    az = math.radians(CAL_DEFLECT_AZ_DEG)
    b0 = np.array(
        [math.cos(psi), math.sin(psi) * math.cos(az), math.sin(psi) * math.sin(az)],
        dtype=np.float64,
    )
    omega_init = np.asarray(CAL_OMEGA_INIT, dtype=np.float64)
    R_init = rodrigues(omega_init)

    def evaluate(b: np.ndarray, R: np.ndarray) -> Dict[str, Any]:
        cr = np.cross(u1, u2 @ R.T)
        res = CAL_B0 * (cr @ b) / np.maximum(np.linalg.norm(cr, axis=1), EPS)
        O2 = O1 + CAL_B0 * b
        X = triangulate_l2(np.stack([u1, u2 @ R.T], axis=1), np.stack([O1, O2], axis=0))
        err = np.linalg.norm(X - P3, axis=1)
        rmse_in = float(np.sqrt(np.mean(err[inlier] ** 2)))
        return {
            "rmse_inlier": rmse_in,
            "median_epipolar_all": float(np.median(np.abs(res))),
            "max_epipolar_all": float(np.max(np.abs(res))),
            "mean_epipolar_inlier": float(np.mean(np.abs(res[inlier]))),
            "baseline_length": float(np.linalg.norm(O2 - O1)),
            "baseline_dir_err_deg": float(
                math.degrees(math.acos(min(1.0, max(-1.0, float(b[0])))))
            ),
            "rotation_err_deg": float(
                math.degrees(math.acos(min(1.0, max(-1.0, (float(np.trace(R)) - 1.0) / 2.0))))
            ),
            "residuals": res,
            "recon_err": err,
        }

    before = evaluate(b0, R_init)
    sol = huber_irls_lm_extrinsic_5dof(u1, u2, b0, R_init, B0=CAL_B0, delta=CAL_HUBER_DELTA)
    after = evaluate(sol["baseline_dir"], sol["R"])

    rmse_red = 100.0 * (before["rmse_inlier"] - after["rmse_inlier"]) / before["rmse_inlier"]
    med_red = 100.0 * (
        before["median_epipolar_all"] - after["median_epipolar_all"]
    ) / before["median_epipolar_all"]

    return {
        "n_points": n,
        "n_outliers": n_out,
        "outlier_indices": [int(i) for i in sorted(out_idx.tolist())],
        "sigma_pix": CAL_SIGMA_PIX,
        "outlier_shift": CAL_OUTLIER_SHIFT,
        "B0": CAL_B0,
        "plane_z": CAL_PLANE,
        "huber_delta": CAL_HUBER_DELTA,
        "init_deflect_deg": CAL_DEFLECT_DEG,
        "init_deflect_az_deg": CAL_DEFLECT_AZ_DEG,
        "init_omega": list(CAL_OMEGA_INIT),
        "noise_seed": CAL_NOISE_SEED,
        "cloud_seed": CAL_CLOUD_SEED,
        "lm_iters": int(sol["iters"]),
        "lm_stop_reason": str(sol["stop_reason"]),
        "huber_cost_init": _r(sol["cost_init"], 6),
        "huber_cost_final": _r(sol["cost_final"], 6),
        "theta": [_r(float(v), 8) for v in sol["theta"]],
        "O2_calibrated": [_r(float(v), 6) for v in sol["O2"]],
        "baseline_length_calibrated": _r(after["baseline_length"], 12),
        "before": {
            "rmse_inlier": _r(before["rmse_inlier"], 6),
            "median_epipolar_all": _r(before["median_epipolar_all"], 6),
            "max_epipolar_all": _r(before["max_epipolar_all"], 6),
            "mean_epipolar_inlier": _r(before["mean_epipolar_inlier"], 6),
            "baseline_length": _r(before["baseline_length"], 12),
            "baseline_dir_err_deg": _r(before["baseline_dir_err_deg"], 6),
            "rotation_err_deg": _r(before["rotation_err_deg"], 6),
        },
        "after": {
            "rmse_inlier": _r(after["rmse_inlier"], 6),
            "median_epipolar_all": _r(after["median_epipolar_all"], 6),
            "max_epipolar_all": _r(after["max_epipolar_all"], 6),
            "mean_epipolar_inlier": _r(after["mean_epipolar_inlier"], 6),
            "baseline_length": _r(after["baseline_length"], 12),
            "baseline_dir_err_deg": _r(after["baseline_dir_err_deg"], 6),
            "rotation_err_deg": _r(after["rotation_err_deg"], 6),
        },
        "rmse_reduction_pct": _r(rmse_red, 4),
        "median_epipolar_reduction_pct": _r(med_red, 4),
        "epipolar_before": [_r(float(v), 6) for v in before["residuals"]],
        "epipolar_after": [_r(float(v), 6) for v in after["residuals"]],
        "recon_err_before": [_r(float(v), 6) for v in before["recon_err"]],
        "recon_err_after": [_r(float(v), 6) for v in after["recon_err"]],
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

    print("=" * 118)
    print("ADTC v3.0 问题 3：ADMM TV+ADTC 含噪断层重构与鲁棒射影自校准")
    print(
        f"  尺度 p={P}（{P}x{P}={P * P} 像素）| 值域=[0, {VMAX}] | "
        f"视角 K∈{list(K_LIST)} | 噪声 σ∈{list(SIGMA_LIST)}"
    )
    print(
        f"  ADMM：rho={ADMM_RHO}, max_iters={ADMM_MAX_ITERS}, tol={ADMM_TOL}, "
        f"lambda_TV=max({LAM_TV_MIN}, {LAM_TV_COEF}*sigma_hat)，"
        f"w_ADTC=1-{ADTC_FA_GAIN}*FA（每 {ADTC_REWEIGHT_EVERY} 步刷新，sigma={ADTC_SIGMA}）"
    )
    print("=" * 118)

    assertions: List[Dict[str, Any]] = []

    def add_assert(aid: str, passed: bool, detail: str) -> None:
        assertions.append(
            {"id": aid, "name": aid, "passed": bool(passed), "detail": detail}
        )
        print(f"  [{'PASS' if passed else 'FAIL'}] {aid}: {detail}", flush=True)

    fields = build_fields()

    # ---------------- [1/4] 定理 3A ----------------
    print("\n[1/4] 定理 3A：算术 Radon 正规算子 R_K^T R_K 的 2D DFT 对角化验证 ...")
    gram = verify_gram_identity(fields, P)
    print(
        f"  共 {gram['n_checks']} 个工况（含 {len(gram['random_field_rows'])} 个随机复现场）："
        f"最大绝对误差 = {gram['max_abs_error']:.3e}"
    )
    for r in gram["rows"]:
        if r["field"] in ("shock_vortex_field",) and r["k"] in (4, 24):
            print(
                f"    {r['field']:<20s} k={r['k']:>2d} M_K(0,0)={r['M_K_dc']:.6f}"
                f"（理论 {r['M_K_dc_theory']:.6f}）零空间维数={r['null_space_dim']:>4d} "
                f"误差={r['max_abs_error']:.3e}"
            )

    # ---------------- [2/4] 含噪相变 ----------------
    print("\n[2/4] 含噪相变实验矩阵（4 场 × 6 视角 × 4 噪声级 × 5 算法）...")
    phase = run_phase_transition(fields, P)
    hdr = (
        f"{'field':<20s} {'K':>3s} {'sig':>5s} {'sHat':>6s} | "
        f"{'mn':>7s} {'tik':>7s} {'pocs':>7s} {'iso':>7s} {'adtc':>7s} | "
        f"{'SSIM mn':>8s} {'pocs':>7s} {'adtc':>7s} | {'it':>4s}"
    )
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for name in FIELD_NAMES:
        for row in phase["fields"][name]["rows"]:
            print(
                f"{name:<20s} {row['k']:>3d} {row['sigma']:>5.1f} {row['sigma_hat']:>6.2f} | "
                f"{row['psnr_min_norm']:7.2f} {row['psnr_tikhonov_l2']:7.2f} "
                f"{row['psnr_pocs_adtc']:7.2f} {row['psnr_admm_tv_iso']:7.2f} "
                f"{row['psnr_admm_tv_adtc']:7.2f} | "
                f"{row['ssim_min_norm']:8.4f} {row['ssim_pocs_adtc']:7.4f} "
                f"{row['ssim_admm_tv_adtc']:7.4f} | {row['admm_iters']:>4d}"
            )
    print("-" * len(hdr))

    # ---------------- [3/4] 多视角三角 ----------------
    print("\n[3/4] 6 视角非共线立体包围 Huber-IRLS 鲁棒三角测量 ...")
    tri = run_multiview_triangulation()
    for c in tri["configs"]:
        print(
            f"    N_cam={c['n_cam']} sigma_pix={c['sigma_pix']:4.1f} "
            f"离群视角/点={c['n_outlier_views_per_point']} | "
            f"L2 平均误差={c['mean_err_l2']:8.4f} Huber={c['mean_err_huber']:8.4f} "
            f"降幅={c['reduction_pct']:7.2f}%"
        )

    # ---------------- [4/4] 外参自校准 ----------------
    print("\n[4/4] 固定基线 B_0=23.0 的 5-DoF 无塌缩双零点外参自校准 ...")
    cal = run_extrinsic_self_calibration()
    print(
        f"  标定点 {cal['n_points']} 个（20 正十二面体顶点 + {CAL_CLOUD_N} 辅助体点），"
        f"外点 {cal['n_outliers']} 个（索引 {cal['outlier_indices']}）"
    )
    print(
        f"  LM 迭代 {cal['lm_iters']} 步（{cal['lm_stop_reason']}），"
        f"Huber 代价 {cal['huber_cost_init']:.6f} -> {cal['huber_cost_final']:.6f}"
    )
    print(
        f"  校准前：内点 3D RMSE={cal['before']['rmse_inlier']:.4f}，"
        f"全点中位对极残差={cal['before']['median_epipolar_all']:.4f}，"
        f"基线方向误差={cal['before']['baseline_dir_err_deg']:.3f}°，"
        f"旋转误差={cal['before']['rotation_err_deg']:.3f}°"
    )
    print(
        f"  校准后：内点 3D RMSE={cal['after']['rmse_inlier']:.4f}，"
        f"全点中位对极残差={cal['after']['median_epipolar_all']:.4f}，"
        f"基线方向误差={cal['after']['baseline_dir_err_deg']:.3f}°，"
        f"旋转误差={cal['after']['rotation_err_deg']:.3f}°"
    )
    print(
        f"  基线长度保持：|O2*-O1| = {cal['baseline_length_calibrated']:.12f}（B_0 = {CAL_B0}）"
    )

    # ============================ 断言 F1..F4 ============================
    print("\n[断言] F1..F4 验证 ...")

    # ---- F1 ----
    f1_ok = bool(gram["max_abs_error"] < 1e-12 and gram["dc_multiplier_ok"])
    add_assert(
        "F1_radon_gram_fft_identity",
        f1_ok,
        f"{gram['n_checks']} 个工况（4 场 × 6 视角 + 3 随机复现场）下 "
        f"max|R_K^T R_K H - F^-1(M_K F(H))| = {gram['max_abs_error']:.3e}（要求 < 1e-12）；"
        f"M_K(0,0)=k/p 全部成立={gram['dc_multiplier_ok']}",
    )

    # ---- F2 ----
    f2_parts: List[str] = []
    f2_ok = True
    f2_records: List[Dict[str, Any]] = []
    for name in F2_FIELDS:
        for row in phase["fields"][name]["rows"]:
            if row["k"] not in F2_KS or row["sigma"] not in F2_SIGMAS:
                continue
            pa = row["psnr_admm_tv_adtc"]
            sa = row["ssim_admm_tv_adtc"]
            gp = pa - row["psnr_pocs_adtc"]
            gm = pa - row["psnr_min_norm"]
            sp = sa - row["ssim_pocs_adtc"]
            sm = sa - row["ssim_min_norm"]
            ok_strict = bool(gp > 0.0 and gm > 0.0)
            need_gain = row["sigma"] >= F2_GAIN_SIGMA
            ok_gain = True
            if need_gain:
                ok_gain = bool(
                    min(gp, gm) >= F2_MIN_PSNR_GAIN and min(sp, sm) >= F2_MIN_SSIM_GAIN
                )
            ok = bool(ok_strict and ok_gain)
            f2_ok = f2_ok and ok
            f2_records.append(
                {
                    "field": name,
                    "k": row["k"],
                    "sigma": row["sigma"],
                    "psnr_gain_vs_pocs": _r(gp, 4),
                    "psnr_gain_vs_min_norm": _r(gm, 4),
                    "ssim_gain_vs_pocs": _r(sp, 6),
                    "ssim_gain_vs_min_norm": _r(sm, 6),
                    "passed": ok,
                }
            )
            f2_parts.append(
                f"{name} K={row['k']} σ={row['sigma']:.0f}: "
                f"PSNR {pa:.2f} dB（vs pocs {gp:+.2f} / vs min_norm {gm:+.2f}），"
                f"SSIM {sa:.4f}（vs pocs {sp:+.4f} / vs min_norm {sm:+.4f}）"
                f"{'' if ok else ' [NG]'}"
            )
    min_psnr_gain = min(
        min(r["psnr_gain_vs_pocs"], r["psnr_gain_vs_min_norm"])
        for r in f2_records
        if r["sigma"] >= F2_GAIN_SIGMA
    )
    min_ssim_gain = min(
        min(r["ssim_gain_vs_pocs"], r["ssim_gain_vs_min_norm"])
        for r in f2_records
        if r["sigma"] >= F2_GAIN_SIGMA
    )
    add_assert(
        "F2_noisy_tomography_phase_gain",
        f2_ok,
        f"共 {len(f2_records)} 个工况（2 场 × K∈{list(F2_KS)} × σ∈{list(F2_SIGMAS)}）"
        f"全部满足 admm_tv_adtc PSNR 严格高于 pocs_adtc 与 min_norm；"
        f"σ≥{F2_GAIN_SIGMA:.0f} 时最小 PSNR 增益={min_psnr_gain:.2f} dB（要求 ≥ {F2_MIN_PSNR_GAIN}）、"
        f"最小 SSIM 增益={min_ssim_gain:.4f}（要求 ≥ {F2_MIN_SSIM_GAIN}）。"
        + "；".join(f2_parts),
    )

    # ---- F3 ----
    f3_cfg = next(
        c
        for c in tri["configs"]
        if c["n_cam"] == 6
        and abs(c["sigma_pix"] - F3_SIGMA_PIX) < 1e-12
        and c["n_outlier_views_per_point"] == 1
    )
    f3_ok = bool(f3_cfg["reduction_pct"] >= F3_MIN_REDUCTION)
    add_assert(
        "F3_multi_view_robust_triangulation",
        f3_ok,
        f"N_cam=6、σ_pix={F3_SIGMA_PIX}、每点 1 个离群视角（偏移 {OUTLIER_SHIFT} 像素）下："
        f"普通 L2 交会平均欧氏误差={f3_cfg['mean_err_l2']:.4f}，"
        f"Huber-IRLS={f3_cfg['mean_err_huber']:.4f}，"
        f"降幅={f3_cfg['reduction_pct']:.2f}%（要求 ≥ {F3_MIN_REDUCTION}%）",
    )

    # ---- F4 ----
    f4_ok = bool(
        cal["rmse_reduction_pct"] >= F4_MIN_REDUCTION
        and cal["median_epipolar_reduction_pct"] >= F4_MIN_REDUCTION
        and abs(cal["baseline_length_calibrated"] - CAL_B0) < 1e-9
    )
    add_assert(
        "F4_noisy_extrinsic_self_calibration",
        f4_ok,
        f"5-DoF 扰动（基线方向 {CAL_DEFLECT_DEG}° 偏转 + 旋转 {list(CAL_OMEGA_INIT)} rad）"
        f"+ 像点噪声 σ_pix={CAL_SIGMA_PIX} + {cal['n_outliers']}/{cal['n_points']} 外点下："
        f"内点 3D 重建 RMSE {cal['before']['rmse_inlier']:.4f} -> {cal['after']['rmse_inlier']:.4f}"
        f"（降幅 {cal['rmse_reduction_pct']:.2f}%，要求 ≥ {F4_MIN_REDUCTION}%）；"
        f"全点中位对极残差 {cal['before']['median_epipolar_all']:.4f} -> "
        f"{cal['after']['median_epipolar_all']:.4f}"
        f"（降幅 {cal['median_epipolar_reduction_pct']:.2f}%，要求 ≥ {F4_MIN_REDUCTION}%）；"
        f"基线长度恒为 |O2*-O1|={cal['baseline_length_calibrated']:.12f}（B_0={CAL_B0}，无塌缩）",
    )

    # ============================ 汇总与写盘 ============================
    n_pass = sum(1 for a in assertions if a["passed"])
    print(f"\n断言结果: {n_pass}/{len(assertions)} 通过")
    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['id']}")

    elapsed = time.perf_counter() - t0

    # 相变矩阵压缩
    phase_out: Dict[str, Any] = {}
    for name in FIELD_NAMES:
        rec = phase["fields"][name]
        phase_out[name] = {
            "view_order": [int(d) for d in rec["view_order"]],
            "view_labels": [
                (f"c = {d}*r + b (mod {P})" if d < P else f"r = b (mod {P}) [斜率无穷]")
                for d in rec["view_order"]
            ],
            "rows": rec["rows"],
        }

    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "module": "adtc_v3_inverse",
        "meta": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "seed_policy": (
                f"观测噪声种子 = {NOISE_SEED_BASE} + 1000*场序号 + 10*K + 噪声序号"
                f"（np.random.default_rng）；F1 随机复现场 seed={GRAM_SEED}；"
                f"三角测量种子 = {TRI_SEED_BASE} + 1000*N_cam + 10*sigma_pix*10 + 离群标志；"
                f"自校准像点噪声 seed={CAL_NOISE_SEED}、标定点云 seed={CAL_CLOUD_SEED}"
            ),
            "elapsed_seconds": _r(elapsed, 4),
            "dependencies": "Python 3.11 标准库 + NumPy（无 SciPy / PIL / matplotlib）",
            "reuse": (
                "只读 import：adtc_core / run_benchmarks / adtc_v2_inverse_pde"
                "（_line_index, sl2_radon_forward, min_norm_backproj, pocs_adtc_reconstruct,"
                " _view_order, _dodecahedron_vertices, _psnr, _rel_l2）"
            ),
        },
        "parameters": {
            "p": P,
            "grid_size": [P, P],
            "vmax": VMAX,
            "k_list": list(K_LIST),
            "sigma_list": list(SIGMA_LIST),
            "field_names": list(FIELD_NAMES),
            "algorithm_names": list(ALGO_NAMES),
            "admm_rho": ADMM_RHO,
            "admm_max_iters": ADMM_MAX_ITERS,
            "admm_tol": ADMM_TOL,
            "adtc_reweight_every": ADTC_REWEIGHT_EVERY,
            "adtc_fa_gain": ADTC_FA_GAIN,
            "adtc_structure_tensor_sigma": ADTC_SIGMA,
            "lambda_tv_formula": "max(1e-4, 0.12 * sigma_hat)",
            "lambda_tv_coef": LAM_TV_COEF,
            "lambda_tv_min": LAM_TV_MIN,
            "noise_estimator": "高频带 |m|>=ceil(p/3) 复系数模平方中位数 / (p*ln2)",
            "forward_diff_convention": "nabla_h^+ H = (roll(H,-1,1)-H, roll(H,-1,0)-H)",
            "ssim": "全局 SSIM，C1=(0.01*Vmax)^2, C2=(0.03*Vmax)^2",
            "camera_centers": [list(map(float, c)) for c in CAM_CENTERS],
            "n_cam_list": list(N_CAM_LIST),
            "sigma_pix_list": list(SIGMA_PIX_LIST),
            "outlier_shift": OUTLIER_SHIFT,
            "tri_huber_delta": TRI_HUBER_DELTA,
            "tri_irls_iters": TRI_IRLS_ITERS,
            "dodecahedron_scale": TRI_SCALE,
            "dodecahedron_center": list(TRI_CENTER),
            "calib_B0": CAL_B0,
            "calib_plane_z": CAL_PLANE,
            "calib_sigma_pix": CAL_SIGMA_PIX,
            "calib_outlier_frac": CAL_OUTLIER_FRAC,
            "calib_outlier_shift": CAL_OUTLIER_SHIFT,
            "calib_huber_delta": CAL_HUBER_DELTA,
            "calib_deflect_deg": CAL_DEFLECT_DEG,
            "calib_omega_init": list(CAL_OMEGA_INIT),
            "calib_cloud_n": CAL_CLOUD_N,
            "calib_cloud_box": [list(CAL_CLOUD_X), list(CAL_CLOUD_Y), list(CAL_CLOUD_Z)],
        },
        "metrics": {
            "radon_gram_identity": {
                "max_abs_error": gram["max_abs_error"],
                "dc_multiplier_ok": gram["dc_multiplier_ok"],
                "n_checks": gram["n_checks"],
                "rows": [
                    {
                        "field": r["field"],
                        "k": r["k"],
                        "dir_indices": r["dir_indices"],
                        "M_K_dc": _r(r["M_K_dc"], 12),
                        "M_K_dc_theory": _r(r["M_K_dc_theory"], 12),
                        "M_K_max": _r(r["M_K_max"], 12),
                        "null_space_dim": r["null_space_dim"],
                        "max_abs_error": r["max_abs_error"],
                    }
                    for r in gram["rows"]
                ],
                "random_field_rows": [
                    {"k": r["k"], "max_abs_error": r["max_abs_error"]}
                    for r in gram["random_field_rows"]
                ],
            },
            "noise_estimation": [
                {
                    "field": r["field"],
                    "k": r["k"],
                    "sigma": r["sigma"],
                    "sigma_hat": _r(r["sigma_hat"], 4),
                }
                for r in phase["noise_estimation"]
            ],
            "phase_transition": phase_out,
            "f2_gain_table": f2_records,
            "snapshots": phase["snapshots"],
            "multiview_triangulation": tri,
            "extrinsic_self_calibration": cal,
        },
        "assertions": assertions,
        "all_passed": bool(n_pass == len(assertions)),
        "runtime_sec": _r(elapsed, 4),
        "assertions_summary": {
            "passed": n_pass,
            "total": len(assertions),
            "all_passed": bool(n_pass == len(assertions)),
        },
    }

    payload = _py(payload)
    _assert_json_finite(payload)
    text = _dumps(payload)
    # newline="\n" 禁止 Windows 文本模式把 \n 改写成 \r\n，使报告体积与实际字节数严格一致
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.write("\n")
    size = len(text.encode("utf-8"))
    print(f"\n已写入 {OUT_JSON}：{size} 字节（{size / 1024.0:.1f} KB，要求 < 500 KB）")
    print(f"总耗时: {time.perf_counter() - t0:.2f} s")

    if size >= MAX_JSON_BYTES:
        print("  [FAIL] JSON 体积超出 500 KB 上限")
        return 1
    return 0 if n_pass == len(assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
