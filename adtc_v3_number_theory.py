# -*- coding: utf-8 -*-
"""ADTC v3.0 问题 1：高阶素数塔、完备抛物线族算术 Radon 谱与 Gumbel 极值校准。

本模块在 v1.0 / v2.0 只读基线之上实现 ``SPEC_V3.md`` 第 R1 节的全部要求：

1. **7 尺度素数塔** :math:`\\mathcal{P}_{\\mathrm{v3}} = \\{11,23,37,53,71,101,131\\}`，
   最大尺度 :math:`p=131` 对应 :math:`131\\times 131 = 17161` 个像素格点，统一值域上界
   :math:`V_{\\max}=76.5`；
2. **完备抛物线族算术 Radon 谱**（定理 1A / 1B）：三类互斥曲线族共
   :math:`M(p)=2p^2-p+1` 个通道，全部由 **去二次曲率保测切变拉回 + 批量 2D FFT 切片**
   一次性算出，复杂度由 :math:`O(p^4)` 降至 :math:`O(p^3\\log p)`；
3. **Beta 精确矩**（定理 1C）、**Wilson–Hilferty 正态化** :math:`W_\\gamma`、
   **理论 Gumbel 参数** :math:`(\\mu_M,\\beta_M)` 与 **有限样本 Monte Carlo 矩估计校准**；
4. **Jacobsthal 线性盲区反例** ``legendre_parabola_field``：全部有限斜率线谱方差比精确
   均匀平摊为 :math:`1/p`，线谱峰均比 :math:`(p+1)/p<1.5`，而抛物线通道捕获强峰；
5. 8 类基准对象在全部 7 个尺度上的检验矩阵与 5 条定量断言 ``D1..D5``。

运行方式::

    python adtc_v3_number_theory.py

产出 ``number_theory_v3_results.json``（严格 ``allow_nan=False``、零 NaN/Inf、体积
``< 400 KB``）；``D1..D5`` 全部通过时退出码为 0，否则为 1。

依赖：仅 Python 3.11 标准库 + NumPy 2.4.6（严禁 SciPy / PIL / matplotlib）。
本模块以 **只读** 方式复用 ``adtc_core`` / ``run_benchmarks`` / ``adtc_v2_complexity``，
绝不修改任何既有稳定文件，也绝不改动被复用模块的全局状态。
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import adtc_core as core  # noqa: F401  （只读复用：sl2_arithmetic_spectrum 等）
import run_benchmarks as rb  # noqa: F401  （只读复用：螺旋索引 / 素数筛 / π 数字 / CA / SHA256）
import adtc_v2_complexity as v2  # noqa: F401  （只读复用：按尺度 p 参数化的场生成器）

# ---------------------------------------------------------------------------
# 关键陷阱规避：adtc_v2_complexity 在模块顶层执行了 sys.set_int_max_str_digits(10000)，
# 而 v3 素数塔在 p=101（p^2=10201）与 p=131（p^2=17161）处调用 pi_digits(p*p) 会触发
# ValueError。因此必须在 **所有 import 之后** 显式放宽到 50000。
# ---------------------------------------------------------------------------
sys.set_int_max_str_digits(50000)

__all__ = [
    "n_channels",
    "beta_moments",
    "gen_legendre_parabola_field",
    "parabolic_radon_spectrum_fft",
    "parabolic_radon_spectrum_direct",
    "channel_vector",
    "channel_label",
    "wilson_hilferty",
    "gumbel_theory",
    "gumbel_pvalue",
]

# ---------------------------------------------------------------------------
# 全局口径
# ---------------------------------------------------------------------------

PRIMES: Tuple[int, ...] = (11, 23, 37, 53, 71, 101, 131)   # 7 尺度素数塔
VMAX: float = 76.5                                         # 统一值域上界
GAMMA_EM: float = 0.5772156649015329                       # Euler–Mascheroni 常数
N_MC_SMALL: int = 30                                       # p <= 71 的 Monte Carlo 次数
N_MC_LARGE: int = 20                                       # p in {101,131} 的 Monte Carlo 次数
N_MC_LARGE_PRIMES: Tuple[int, ...] = (101, 131)
MC_SEED_BASE: int = 1000                                   # 白噪声种子 = MC_SEED_BASE * p + s
DIRECT_CHECK_PRIMES: Tuple[int, ...] = (11, 23)            # D1 直接像素采样校验尺度
OUT_JSON: str = "number_theory_v3_results.json"
MAX_JSON_BYTES: int = 400 * 1024                           # 结果文件体积上限

# 8 类基准对象（white_noise_mean 为系综统计对象，其余 7 类为确定性单场）
OBJECT_NAMES: Tuple[str, ...] = (
    "white_noise_mean",
    "ulam_prime_spiral",
    "legendre_parabola_field",
    "mobius_mu",
    "pi_digits",
    "sha256_prng",
    "rule30_ca",
    "rule110_ca",
)

# 直方图分箱口径（供前端可视化使用）
HIST_BINS: int = 32
R_HIST_MAX: float = 4.0
W_HIST_MIN: float = -6.0
W_HIST_MAX: float = 10.0
TOP_K_CHANNELS: int = 8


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
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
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

    这样既保持可读性，又把 7 尺度 × 8 对象的谱直方图与线谱数组压到 400 KB 以内。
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
    """四舍五入到 ``nd`` 位小数（仅用于 JSON 体积控制）。"""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"非有限数值: {v}")
    return float(round(v, nd))


def _rl(seq: Sequence[float], nd: int = 6) -> List[float]:
    return [_r(float(v), nd) for v in seq]


# ---------------------------------------------------------------------------
# 定理 1A / 1C：通道计数与 Beta 精确矩
# ---------------------------------------------------------------------------


def n_channels(p: int) -> int:
    """完备抛物线族通道数 :math:`M(p) = 2p^2 - p + 1`（定理 1A）。

    * 竖直系 :math:`y \\equiv a x^2 + b x + c`，:math:`(a,b)\\in\\mathbb{F}_p^2` → :math:`p^2` 个族
      （其中 :math:`a=0` 为 :math:`p` 个有限斜率直线族，:math:`a\\ne 0` 为 :math:`p(p-1)` 个严格二次族）；
    * 水平系 :math:`x \\equiv a y^2 + b y + c`，:math:`(a,b)\\in\\mathbb{F}_p^\\times\\times\\mathbb{F}_p` → :math:`p(p-1)` 个族；
    * 无穷远斜率直线族 :math:`x \\equiv c` → :math:`1` 个族。
    """
    p = int(p)
    return 2 * p * p - p + 1


def beta_moments(p: int) -> Dict[str, float]:
    """定理 1C：白噪声下方差比 :math:`\\rho_\\gamma` 的精确 Beta 分布参数与闭式矩。

    .. math::
        \\rho_\\gamma \\sim \\mathrm{Beta}\\!\\left(\\frac{p-1}{2},\\ \\frac{p(p-1)}{2}\\right),\\quad
        \\mathbb{E}[\\rho_\\gamma]=\\frac{1}{p+1},\\quad
        \\mathrm{Var}(\\rho_\\gamma)=\\frac{2p}{(p+1)^2(p^2+1)}.

    无量纲峰均比通道变量 :math:`r_\\gamma=(p+1)\\rho_\\gamma` 满足 :math:`\\mathbb{E}[r_\\gamma]=1`、
    :math:`\\mathrm{Var}(r_\\gamma)=2p/(p^2+1)`。
    """
    p = int(p)
    alpha = (p - 1) / 2.0
    beta = p * (p - 1) / 2.0
    mean_rho = 1.0 / (p + 1.0)
    var_rho = 2.0 * p / ((p + 1.0) ** 2 * (p * p + 1.0))
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "E_rho": float(mean_rho),
        "Var_rho": float(var_rho),
        "E_r": 1.0,
        "Var_r": float(2.0 * p / (p * p + 1.0)),
    }


# ---------------------------------------------------------------------------
# 场生成：Jacobsthal 线性盲区反例
# ---------------------------------------------------------------------------


def _legendre_table(p: int) -> np.ndarray:
    """二次剩余指示表：``tab[n] = (n/p)``，取值 ``{-1, 0, +1}``。"""
    p = int(p)
    tab = -np.ones(p, dtype=np.int64)
    sq = (np.arange(p, dtype=np.int64) ** 2) % p
    tab[sq] = 1
    tab[0] = 0
    return tab


def gen_legendre_parabola_field(p: int, vmax: float = VMAX) -> np.ndarray:
    """代数数论反例场 :math:`H(y,x)=\\left(\\frac{y-x^2}{p}\\right)\\in\\{-1,0,+1\\}`，线性映射至 :math:`[0,V_{\\max}]`。

    由 **Jacobsthal 二次特征和精确闭式**，对任意有限斜率 :math:`b\\in\\mathbb{F}_p`：

    * 当直线 :math:`y\\equiv bx+c` 与抛物线 :math:`y\\equiv x^2` 相切（判别式
      :math:`b^2+4c\\equiv 0\\pmod p`，恰有 1 条切线 :math:`c\\equiv -b^2/4`）时，
      :math:`-x^2+bx+c\\equiv -(x-b/2)^2`，特征和严格等于 :math:`\\left(\\frac{-1}{p}\\right)(p-1)`；
    * 其余 :math:`p-1` 条相交或相离直线的特征和严格等于 :math:`-\\left(\\frac{-1}{p}\\right)`。

    故每个有限斜率方向的线均值方差为 :math:`(p-1)/p^2`，除以全场方差
    :math:`\\mathrm{Var}(H)=(p-1)/p` 后，**全部** :math:`p` 个有限斜率方向的方差比精确均匀
    平摊为 :math:`\\rho_{0,b}\\equiv 1/p`，无穷斜率方向 :math:`\\rho_\\infty^{(x)}=0`。
    线性 Radon 峰均比因此精确等于 :math:`(p+1)/p<1.5`（在线性 SL(2,F_p) 谱上完全隐身），
    而在抛物线通道 :math:`(a=1,b=0)` 处沿等值抛物线 :math:`y\\equiv x^2+c` 聚能，
    达到 :math:`\\rho=1`（峰均比 :math:`p+1`）。
    """
    p = int(p)
    tab = _legendre_table(p)
    yy, xx = np.meshgrid(
        np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij"
    )
    chi = tab[(yy - xx * xx) % p]
    return (chi.astype(np.float64) + 1.0) * (float(vmax) / 2.0)


def _tower_field(name: str, p: int) -> np.ndarray:
    """按对象名与尺度返回确定性单场（复用 v2.0 只读生成器）。"""
    if name == "ulam_prime_spiral":
        return v2.gen_ulam_prime_spiral_p(p)
    if name == "legendre_parabola_field":
        return gen_legendre_parabola_field(p)
    if name == "mobius_mu":
        return v2.gen_mobius_mu_p(p)
    if name == "pi_digits":
        return v2.gen_pi_digits_p(p)
    if name == "sha256_prng":
        return v2.gen_sha256_prng_p(p)
    if name == "rule30_ca":
        return v2.gen_rule_ca_p(30, p)
    if name == "rule110_ca":
        return v2.gen_rule_ca_p(110, p)
    raise KeyError(f"未知塔对象: {name}")


# ---------------------------------------------------------------------------
# 定理 1B：去二次曲率 Fourier 切片（批量 2D FFT）
# ---------------------------------------------------------------------------


def parabolic_radon_spectrum_fft(H: np.ndarray) -> Dict[str, Any]:
    """批量 2D FFT 计算完备抛物线族算术 Radon 方差比谱（定理 1B）。

    约定数组第 0 轴为 :math:`y`、第 1 轴为 :math:`x`，记 :math:`H_c = H - \\bar{H}`。

    **竖直系**（:math:`y \\equiv a x^2 + b x + c`，:math:`a,b\\in\\mathbb{F}_p`）：
    保测切变拉回场 :math:`H_{\\mathrm{vert}}^{(a)}(y,x) = H((y + a x^2)\\bmod p,\\ x)`，
    沿抛物线均值做 1D DFT 得切片

    .. math::
        \\widehat{R_{a,b}^{(y)}H}(m) = \\frac{1}{p}\\widehat{H_{\\mathrm{vert},c}^{(a)}}(m,\\ -bm\\bmod p),
        \\qquad
        \\rho_{a,b}^{(y)} = \\frac{1}{p^4\\,\\mathrm{Var}(H)}
            \\sum_{m=1}^{p-1}\\left|\\widehat{H_{\\mathrm{vert},c}^{(a)}}(m,\\ -bm\\bmod p)\\right|^2 .

    **水平系**（:math:`x \\equiv a y^2 + b y + c`）：拉回场
    :math:`H_{\\mathrm{horiz}}^{(a)}(y,x) = H(y,\\ (x + a y^2)\\bmod p)`，切片落在
    :math:`(-bm\\bmod p,\\ m)`。

    返回
    ----
    dict
        ``rho_vert`` 形状 ``(p, p)``（下标 ``[a, b]``，``a`` 取遍 :math:`\\mathbb{F}_p`）、
        ``rho_horiz_all`` 形状 ``(p, p)``（``a`` 取遍 :math:`\\mathbb{F}_p`，含 ``a=0`` 仅用于
        Parseval 校验，最终谱集合只保留 :math:`a\\in\\mathbb{F}_p^\\times`）、
        ``rho_inf_x``（列常数线族 :math:`x\\equiv c`）、``rho_inf_y``（行常数线族 :math:`y\\equiv c`）。
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"需要 (p, p) 方阵，收到 {H.shape}")
    p = int(H.shape[0])
    if not rb.is_prime_int(p):
        raise ValueError(f"尺寸 {p} 不是素数：抛物线族算术 Radon 谱仅对奇素数环面定义")
    if p < 3:
        raise ValueError("抛物线族互斥性要求 p >= 3")

    varH = float(np.var(H))
    if not math.isfinite(varH) or varH <= 0.0:
        # 常值场：全部通道方差比定义为 0（避免 0/0）
        zeros = np.zeros((p, p), dtype=np.float64)
        return {
            "p": p,
            "rho_vert": zeros,
            "rho_horiz_all": zeros.copy(),
            "rho_inf_x": 0.0,
            "rho_inf_y": 0.0,
            "varH": 0.0,
        }

    Hc = H - float(H.mean())
    norm = 1.0 / (float(p) ** 4 * varH)

    yy, xx = np.meshgrid(
        np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij"
    )
    x2 = (xx * xx) % p
    y2 = (yy * yy) % p
    a_all = np.arange(p, dtype=np.int64)
    m = np.arange(1, p, dtype=np.int64)             # m = 1..p-1
    b = np.arange(p, dtype=np.int64)
    neg_bm = ((-m[:, None] * b[None, :]) % p)        # 形状 (p-1, p)，下标 [m-1, b]

    # ---------------- 竖直系 ----------------
    shift_v = (a_all[:, None, None] * x2[None, :, :]) % p           # [a, y, x]
    idx_v = (yy[None, :, :] + shift_v) % p
    Gv = np.take_along_axis(np.broadcast_to(H, (p, p, p)), idx_v, axis=1)
    del shift_v, idx_v
    Fv = np.fft.fft2(Gv, axes=(-2, -1))                              # [a, u, v]
    del Gv
    gathered_v = np.take_along_axis(
        Fv[:, 1:, :], np.broadcast_to(neg_bm, (p, p - 1, p)), axis=-1
    )                                                                # [a, m-1, b]
    rho_vert = np.sum(
        gathered_v.real ** 2 + gathered_v.imag ** 2, axis=1
    ) * norm                                                         # [a, b]
    del Fv, gathered_v

    # ---------------- 水平系（含 a=0，仅用于 Parseval 校验） ----------------
    shift_h = (a_all[:, None, None] * y2[None, :, :]) % p           # [a, y, x]
    idx_h = (xx[None, :, :] + shift_h) % p
    Gh = np.take_along_axis(np.broadcast_to(H, (p, p, p)), idx_h, axis=2)
    del shift_h, idx_h
    Fh = np.fft.fft2(Gh, axes=(-2, -1))                              # [a, u, v]
    del Gh
    gathered_h = np.take_along_axis(
        Fh[:, :, 1:].transpose(0, 2, 1), np.broadcast_to(neg_bm, (p, p - 1, p)), axis=-1
    )                                                                # [a, m-1, b]
    rho_horiz_all = np.sum(
        gathered_h.real ** 2 + gathered_h.imag ** 2, axis=1
    ) * norm                                                         # [a, b]
    del Fh, gathered_h

    # ---------------- 无穷远 / 行常数线族 ----------------
    FH = np.fft.fft2(Hc)
    rho_inf_x = float(np.sum(np.abs(FH[0, 1:]) ** 2)) * norm        # 列常数族 x ≡ c
    rho_inf_y = float(np.sum(np.abs(FH[1:, 0]) ** 2)) * norm        # 行常数族 y ≡ c

    return {
        "p": p,
        "rho_vert": rho_vert,
        "rho_horiz_all": rho_horiz_all,
        "rho_inf_x": rho_inf_x,
        "rho_inf_y": rho_inf_y,
        "varH": varH,
    }


def parabolic_radon_spectrum_direct(
    H: np.ndarray, a: int, b: int, family: str
) -> float:
    """直接像素采样计算单个通道的方差比（用于 D1 与 FFT 结果交叉校验）。

    参数
    ----
    family : {"vertical", "horizontal", "inf_x", "inf_y"}
        ``vertical`` 对应 :math:`y\\equiv a x^2+b x+c`；``horizontal`` 对应
        :math:`x\\equiv a y^2+b y+c`；``inf_x`` 对应列常数线族 :math:`x\\equiv c`；
        ``inf_y`` 对应行常数线族 :math:`y\\equiv c`。
    """
    H = np.asarray(H, dtype=np.float64)
    p = int(H.shape[0])
    varH = float(np.var(H))
    if varH <= 0.0:
        return 0.0
    idx = np.arange(p, dtype=np.int64)
    c = idx
    if family == "vertical":
        x = idx
        y = (int(a) * x * x + int(b) * x) % p
        M = H[(y[None, :] + c[:, None]) % p, x[None, :]]             # [c, x]
        R = M.mean(axis=1)
    elif family == "horizontal":
        y = idx
        x = (int(a) * y * y + int(b) * y) % p
        M = H[y[None, :], (x[None, :] + c[:, None]) % p]             # [c, y]
        R = M.mean(axis=1)
    elif family == "inf_x":
        R = H.mean(axis=0)                                           # 列均值
    elif family == "inf_y":
        R = H.mean(axis=1)                                           # 行均值
    else:
        raise ValueError(f"未知曲线族: {family}")
    return float(np.var(R) / varH)


# ---------------------------------------------------------------------------
# 通道拼接与 Wilson–Hilferty / Gumbel 极值统计
# ---------------------------------------------------------------------------


def channel_vector(spec: Dict[str, Any]) -> np.ndarray:
    """把谱结果拼成长度 :math:`M(p)=2p^2-p+1` 的通道方差比向量。

    顺序：竖直系 ``(a, b)`` 按行优先（``a`` 外层）共 :math:`p^2` 项 →
    水平系 :math:`a\\in\\mathbb{F}_p^\\times` 共 :math:`p(p-1)` 项 →
    无穷远斜率直线族 :math:`x\\equiv c` 共 1 项。
    """
    p = int(spec["p"])
    vert = np.asarray(spec["rho_vert"], dtype=np.float64).ravel()
    horiz = np.asarray(spec["rho_horiz_all"], dtype=np.float64)[1:].ravel()
    return np.concatenate([vert, horiz, np.array([float(spec["rho_inf_x"])])])


def channel_label(p: int, idx: int) -> str:
    """把通道线性下标翻译为可读标签。"""
    p = int(p)
    idx = int(idx)
    n_vert = p * p
    n_horiz = p * (p - 1)
    if idx < n_vert:
        a, b = divmod(idx, p)
        return f"竖直 y≡{a}x²+{b}x+c" if a else f"竖直(线性) y≡{b}x+c"
    if idx < n_vert + n_horiz:
        a, b = divmod(idx - n_vert, p)
        return f"水平 x≡{a + 1}y²+{b}y+c"
    return "无穷远 x≡c"


def wilson_hilferty(r: np.ndarray, p: int) -> np.ndarray:
    """Wilson–Hilferty 正态化变换（自由度 :math:`\\nu=p-1`）。

    .. math::
        W_\\gamma = \\frac{r_\\gamma^{1/3} - \\left(1 - \\frac{2}{9\\nu}\\right)}
                          {\\sqrt{\\frac{2}{9\\nu}}} \\;\\xrightarrow{d}\\; \\mathcal{N}(0,1).
    """
    nu = float(p) - 1.0
    c = 2.0 / (9.0 * nu)
    rr = np.maximum(np.asarray(r, dtype=np.float64), 0.0)
    return (np.power(rr, 1.0 / 3.0) - (1.0 - c)) / math.sqrt(c)


def gumbel_theory(M: int) -> Tuple[float, float]:
    """理论渐近 Gumbel 参数 :math:`(\\mu_M,\\beta_M)`。"""
    lnM = math.log(float(M))
    s = math.sqrt(2.0 * lnM)
    mu = s - (math.log(lnM) + math.log(4.0 * math.pi)) / (2.0 * s)
    beta = 1.0 / s
    return float(mu), float(beta)


def gumbel_pvalue(w_max: float, mu: float, beta: float) -> Dict[str, float]:
    """数值稳定的 Gumbel :math:`p`-value 与对数尾。

    .. math::
        z=\\frac{W_{\\max}-\\mu_M}{\\beta_M},\\quad
        p_{\\mathrm{Gumbel}}=
        \\begin{cases}
        -\\mathrm{expm1}(-\\exp(-z)), & z\\le 30,\\\\
        \\exp(-z), & z>30,
        \\end{cases}
    """
    z = (float(w_max) - float(mu)) / float(beta)
    if z <= 30.0:
        pv = -math.expm1(-math.exp(-z))
        neg_log10 = -math.log10(pv)
    else:
        pv = math.exp(-z)
        neg_log10 = z / math.log(10.0)
    return {"z": float(z), "p_gumbel": float(pv), "neg_log10_p": float(neg_log10)}


# ---------------------------------------------------------------------------
# 单场完整分析
# ---------------------------------------------------------------------------


def _histogram(values: np.ndarray, lo: float, hi: float, bins: int) -> Dict[str, Any]:
    """固定区间直方图（区间外单独计数，避免极端通道把分箱拉散）。"""
    v = np.asarray(values, dtype=np.float64).ravel()
    edges = np.linspace(lo, hi, bins + 1)
    counts, _ = np.histogram(v, bins=edges)
    under = int(np.sum(v < lo))
    over = int(np.sum(v > hi))
    return {
        "lo": float(lo),
        "hi": float(hi),
        "bins": int(bins),
        "counts": [int(c) for c in counts.tolist()],
        "underflow": under,
        "overflow": over,
    }


def analyze_field(H: np.ndarray, name: str) -> Dict[str, Any]:
    """对单个场计算全部问题 1 指标。"""
    p = int(H.shape[0])
    spec = parabolic_radon_spectrum_fft(H)
    rho = channel_vector(spec)
    r = (p + 1.0) * rho
    w = wilson_hilferty(r, p)
    M = int(rho.size)
    mu, beta = gumbel_theory(M)

    idx_max = int(np.argmax(w))
    w_max = float(w[idx_max])
    g = gumbel_pvalue(w_max, mu, beta)

    # 线性方向 = 竖直系 a=0 的 p 个有限斜率族 + 无穷远斜率族（x ≡ c）
    rho_lin = np.concatenate(
        [np.asarray(spec["rho_vert"], dtype=np.float64)[0].ravel(),
         np.array([float(spec["rho_inf_x"])])]
    )
    lin_idx_max = int(np.argmax(rho_lin))
    lin_peak_to_mean = float((p + 1.0) * rho_lin[lin_idx_max])

    # 严格二次（抛物线）通道：竖直 a != 0 与水平 a != 0
    rho_par_v = np.asarray(spec["rho_vert"], dtype=np.float64)[1:].ravel()
    rho_par_h = np.asarray(spec["rho_horiz_all"], dtype=np.float64)[1:].ravel()
    par_v_max = float(np.max(rho_par_v)) if rho_par_v.size else 0.0
    par_h_max = float(np.max(rho_par_h)) if rho_par_h.size else 0.0

    top_idx = np.argsort(-w)[:TOP_K_CHANNELS]
    return {
        "name": name,
        "p": p,
        "M_channels": M,
        "var_H": float(spec["varH"]),
        "W_max": float(w_max),
        "W_max_channel": channel_label(p, idx_max),
        "W_max_channel_index": idx_max,
        "rho_max": float(rho[idx_max]),
        "r_max": float(r[idx_max]),
        "z_gumbel": float(g["z"]),
        "p_gumbel": float(g["p_gumbel"]),
        "neg_log10_p_gumbel": float(g["neg_log10_p"]),
        "linear_peak_to_mean": lin_peak_to_mean,
        "linear_max_rho": float(rho_lin[lin_idx_max]),
        "linear_argmax": (
            f"y≡{lin_idx_max}x+c" if lin_idx_max < p else "无穷远 x≡c"
        ),
        "linear_rho_inf_x": float(spec["rho_inf_x"]),
        "parabolic_vertical_max_r": float((p + 1.0) * par_v_max),
        "parabolic_horizontal_max_r": float((p + 1.0) * par_h_max),
        "parabolic_max_r": float((p + 1.0) * max(par_v_max, par_h_max)),
        "parabolic_max_rho": float(max(par_v_max, par_h_max)),
        "rho_mean_all_channels": float(np.mean(rho)),
        "rho_expected_white": float(1.0 / (p + 1.0)),
        "rho_sum_all_channels": float(np.sum(rho)),
        "linear_spectrum_r": _rl((p + 1.0) * rho_lin, 6),
        "r_histogram": _histogram(r, 0.0, R_HIST_MAX, HIST_BINS),
        "W_histogram": _histogram(w, W_HIST_MIN, W_HIST_MAX, HIST_BINS),
        "top_channels": [
            {
                "rank": int(k + 1),
                "label": channel_label(p, int(i)),
                "index": int(i),
                "rho": _r(float(rho[int(i)]), 9),
                "r": _r(float(r[int(i)]), 6),
                "W": _r(float(w[int(i)]), 6),
            }
            for k, i in enumerate(top_idx.tolist())
        ],
    }


# ---------------------------------------------------------------------------
# 实验 A：FFT 抛物线谱 vs 直接像素采样（D1）
# ---------------------------------------------------------------------------


def experiment_fft_equivalence() -> Dict[str, Any]:
    """在 p=11, 23 上把 FFT 切片谱与直接像素采样逐通道对比，并校验逐切片 Parseval 恒等式。"""
    records: Dict[str, Any] = {}
    max_dev_all = 0.0
    max_parseval_all = 0.0
    for p in DIRECT_CHECK_PRIMES:
        H = v2.gen_white_noise_p(p, seed=MC_SEED_BASE * p + 77)
        spec = parabolic_radon_spectrum_fft(H)
        dev = 0.0
        for a in range(p):
            for b in range(p):
                dev = max(
                    dev,
                    abs(parabolic_radon_spectrum_direct(H, a, b, "vertical")
                        - float(spec["rho_vert"][a, b])),
                )
                dev = max(
                    dev,
                    abs(parabolic_radon_spectrum_direct(H, a, b, "horizontal")
                        - float(spec["rho_horiz_all"][a, b])),
                )
        dev = max(dev, abs(parabolic_radon_spectrum_direct(H, 0, 0, "inf_x")
                           - float(spec["rho_inf_x"])))
        dev = max(dev, abs(parabolic_radon_spectrum_direct(H, 0, 0, "inf_y")
                           - float(spec["rho_inf_y"])))

        # 竖直系逐切片 Parseval：Σ_b ρ_{a,b}^{(y)} + ρ_∞^{(x)} ≡ 1
        pars_v = float(np.max(np.abs(
            np.sum(spec["rho_vert"], axis=1) + float(spec["rho_inf_x"]) - 1.0
        )))
        # 水平系逐切片 Parseval：Σ_b ρ_{a,b}^{(x)} + ρ_∞^{(y)} ≡ 1
        pars_h = float(np.max(np.abs(
            np.sum(spec["rho_horiz_all"], axis=1) + float(spec["rho_inf_y"]) - 1.0
        )))
        pars = max(pars_v, pars_h)
        max_dev_all = max(max_dev_all, dev)
        max_parseval_all = max(max_parseval_all, pars)
        records[str(p)] = {
            "p": p,
            "M_channels": n_channels(p),
            "n_channels_checked": int(2 * p * p + 2),
            "max_abs_dev_fft_vs_direct": float(dev),
            "parseval_residual_vertical": pars_v,
            "parseval_residual_horizontal": pars_h,
            "parseval_residual_max": pars,
            "rho_inf_x": float(spec["rho_inf_x"]),
            "rho_inf_y": float(spec["rho_inf_y"]),
        }
        print(
            f"  [D1] p={p:3d}: max|FFT-直接采样|={dev:.3e}，"
            f"Parseval 残差 竖直={pars_v:.3e} 水平={pars_h:.3e}",
            flush=True,
        )
    return {
        "primes": list(DIRECT_CHECK_PRIMES),
        "per_scale": records,
        "max_abs_dev_fft_vs_direct": float(max_dev_all),
        "max_parseval_residual": float(max_parseval_all),
    }


# ---------------------------------------------------------------------------
# 实验 B：白噪声系综 Gumbel 极值校准（D2）
# ---------------------------------------------------------------------------


def experiment_gumbel_calibration() -> Dict[str, Any]:
    """在全部 7 个尺度上做有限样本 Monte Carlo 交叉校准。"""
    out: Dict[str, Any] = {}
    for p in PRIMES:
        M = n_channels(p)
        mu, beta = gumbel_theory(M)
        th_mean = mu + GAMMA_EM * beta
        th_std = math.pi / math.sqrt(6.0) * beta
        n_mc = N_MC_LARGE if p in N_MC_LARGE_PRIMES else N_MC_SMALL
        seeds = [MC_SEED_BASE * p + s for s in range(n_mc)]

        t0 = time.perf_counter()
        w_list: List[float] = []
        rho_mean_list: List[float] = []
        r_max_list: List[float] = []
        for sd in seeds:
            H = v2.gen_white_noise_p(p, seed=sd)
            spec = parabolic_radon_spectrum_fft(H)
            rho = channel_vector(spec)
            r = (p + 1.0) * rho
            w = wilson_hilferty(r, p)
            w_list.append(float(np.max(w)))
            rho_mean_list.append(float(np.mean(rho)))
            r_max_list.append(float(np.max(r)))
        dt = time.perf_counter() - t0

        w_arr = np.asarray(w_list, dtype=np.float64)
        m_hat = float(np.mean(w_arr))
        s_hat = float(np.std(w_arr))
        beta_hat = math.sqrt(6.0) / math.pi * s_hat
        mu_hat = m_hat - GAMMA_EM * beta_hat

        bm = beta_moments(p)
        out[str(p)] = {
            "p": p,
            "M_channels": M,
            "n_mc": n_mc,
            "seeds": seeds,
            "theory": {
                "mu_M": float(mu),
                "beta_M": float(beta),
                "E_W_max": float(th_mean),
                "Std_W_max": float(th_std),
            },
            "empirical": {
                "mean_W_max": m_hat,
                "std_W_max": s_hat,
                "min_W_max": float(np.min(w_arr)),
                "max_W_max": float(np.max(w_arr)),
                "q05_W_max": float(np.quantile(w_arr, 0.05)),
                "q95_W_max": float(np.quantile(w_arr, 0.95)),
                "beta_hat": float(beta_hat),
                "mu_hat": float(mu_hat),
                "abs_diff_mean": float(abs(m_hat - th_mean)),
                "abs_diff_std": float(abs(s_hat - th_std)),
                "mean_rho_all_channels": float(np.mean(rho_mean_list)),
                "mean_r_max": float(np.mean(r_max_list)),
            },
            "beta_distribution": bm,
            "raw_W_max": _rl(w_list, 6),
            "raw_r_max": _rl(r_max_list, 6),
            "elapsed_sec": float(dt),
        }
        print(
            f"  [D2] p={p:4d} M={M:6d} N_mc={n_mc:2d}: "
            f"经验 W_max={m_hat:.4f}±{s_hat:.4f} | 理论 {th_mean:.4f}±{th_std:.4f} | "
            f"|Δ均值|={abs(m_hat - th_mean):.4f} |Δ标准差|={abs(s_hat - th_std):.4f} | "
            f"μ̂={mu_hat:.4f} β̂={beta_hat:.4f} | {dt:.2f}s",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 实验 C：8 类对象 × 7 尺度检验矩阵（D3 / D4 / D5）
# ---------------------------------------------------------------------------


def experiment_object_matrix(gumbel_cal: Dict[str, Any]) -> Dict[str, Any]:
    """对 8 类基准对象在全部 7 个素数尺度上计算问题 1 指标。"""
    tower: Dict[str, Any] = {}
    for p in PRIMES:
        scale: Dict[str, Any] = {"p": p, "M_channels": n_channels(p), "objects": {}}
        # (1) 白噪声系综统计对象（由 Monte Carlo 标定给出）
        gc = gumbel_cal[str(p)]
        emp = gc["empirical"]
        scale["objects"]["white_noise_mean"] = {
            "name": "white_noise_mean",
            "p": p,
            "M_channels": gc["M_channels"],
            "n_mc": gc["n_mc"],
            "W_max_mean": emp["mean_W_max"],
            "W_max_std": emp["std_W_max"],
            "W_max_min": emp["min_W_max"],
            "W_max_max": emp["max_W_max"],
            "W_max_q05": emp["q05_W_max"],
            "W_max_q95": emp["q95_W_max"],
            "W_max_band_halfwidth_2sigma": float(2.0 * emp["std_W_max"]),
            "theory_E_W_max": gc["theory"]["E_W_max"],
            "theory_Std_W_max": gc["theory"]["Std_W_max"],
            "mu_hat": emp["mu_hat"],
            "beta_hat": emp["beta_hat"],
            "mean_rho_all_channels": emp["mean_rho_all_channels"],
            "rho_expected_white": gc["beta_distribution"]["E_rho"],
            "mean_r_max": emp["mean_r_max"],
        }
        print(f"  [塔] p={p:4d} ...", flush=True)
        for name in OBJECT_NAMES[1:]:
            H = _tower_field(name, p)
            rec = analyze_field(H, name)
            scale["objects"][name] = rec
            print(
                f"    {name:<24s} W_max={rec['W_max']:9.4f} "
                f"-log10p={rec['neg_log10_p_gumbel']:9.4f} "
                f"线谱峰均比={rec['linear_peak_to_mean']:9.5f} "
                f"抛物线峰均比={rec['parabolic_max_r']:9.4f}",
                flush=True,
            )
        tower[str(p)] = scale
    return tower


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
    print("ADTC v3.0 问题 1：7 尺度素数塔 / 完备抛物线族算术 Radon 谱 / Gumbel 极值校准")
    print(
        f"  素数塔 p={list(PRIMES)} | 值域上界 V_max={VMAX} | "
        f"通道数 M(p)=2p²-p+1 | 整数串上限={sys.get_int_max_str_digits()}"
    )
    print("=" * 112)

    assertions: List[Dict[str, Any]] = []

    def add_assert(aid: str, passed: bool, detail: str) -> None:
        assertions.append({"id": aid, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {aid}: {detail}", flush=True)

    # ---------------- 1. D1：FFT 抛物线谱等价性 ----------------
    print("\n[1/4] 实验 A：FFT 抛物线谱 vs 直接像素采样 + 逐切片 Parseval 恒等式 ...")
    fft_eq = experiment_fft_equivalence()

    # ---------------- 2. D2：Gumbel 极值校准 ----------------
    print("\n[2/4] 实验 B：白噪声系综 Gumbel 极值 Monte Carlo 校准 ...")
    gumbel_cal = experiment_gumbel_calibration()

    # ---------------- 3. 8 类对象 × 7 尺度 ----------------
    print("\n[3/4] 实验 C：8 类基准对象 × 7 尺度检验矩阵 ...")
    tower = experiment_object_matrix(gumbel_cal)

    # ---------------- 4. 断言 ----------------
    print("\n[4/4] 定量验收断言 D1..D5 ...")

    # D1
    d1_ok = (
        fft_eq["max_abs_dev_fft_vs_direct"] < 1e-12
        and fft_eq["max_parseval_residual"] < 1e-12
    )
    add_assert(
        "D1_parabolic_fft_equivalence",
        d1_ok,
        f"p={list(DIRECT_CHECK_PRIMES)} 上 FFT 抛物线谱与直接像素采样最大绝对偏差="
        f"{fft_eq['max_abs_dev_fft_vs_direct']:.3e}（要求 < 1e-12）；"
        f"全切片 Parseval 残差最大值={fft_eq['max_parseval_residual']:.3e}（要求 < 1e-12）",
    )

    # D2
    d2_parts: List[str] = []
    d2_ok = True
    for p in PRIMES:
        if p < 23:
            continue
        emp = gumbel_cal[str(p)]["empirical"]
        ok = emp["abs_diff_mean"] < 0.35 and emp["abs_diff_std"] < 0.15
        d2_ok = d2_ok and bool(ok)
        d2_parts.append(
            f"p={p}: |Δ均值|={emp['abs_diff_mean']:.4f} |Δ标准差|={emp['abs_diff_std']:.4f} "
            f"-> {'OK' if ok else 'NG'}"
        )
    add_assert(
        "D2_gumbel_calibration_accuracy",
        d2_ok,
        "白噪声系综经验 W_max 与理论 μ_M+γ_EM·β_M 的绝对差（要求均值 < 0.35、标准差 < 0.15）："
        + "；".join(d2_parts),
    )

    # D3
    ulam = {p: tower[str(p)]["objects"]["ulam_prime_spiral"] for p in PRIMES}
    lin_pm = [ulam[p]["linear_peak_to_mean"] for p in PRIMES]
    monotone = all(lin_pm[i + 1] > lin_pm[i] for i in range(len(lin_pm) - 1))
    d3_ok = bool(
        ulam[131]["W_max"] > 15.0
        and ulam[131]["neg_log10_p_gumbel"] > 10.0
        and monotone
    )
    add_assert(
        "D3_ulam_gumbel_significance",
        d3_ok,
        f"ulam_prime_spiral 在 p=131：W_max={ulam[131]['W_max']:.4f} > 15.0、"
        f"-log10 p_Gumbel={ulam[131]['neg_log10_p_gumbel']:.4f} > 10；"
        f"最大线谱峰均比 p=11→131 = "
        + " → ".join(f"{v:.4f}" for v in lin_pm)
        + f"，严格递增={'是' if monotone else '否'}",
    )

    # D4
    d4_parts: List[str] = []
    d4_ok = True
    for p in PRIMES:
        if p < 23:
            continue
        rec = tower[str(p)]["objects"]["legendre_parabola_field"]
        exact = (p + 1.0) / p
        err = abs(rec["linear_peak_to_mean"] - exact)
        ok = bool(
            err < 1e-12
            and exact < 1.5
            and rec["parabolic_max_r"] > 0.5 * p
            and rec["W_max"] > 15.0
            and rec["neg_log10_p_gumbel"] > 10.0
        )
        d4_ok = d4_ok and ok
        d4_parts.append(
            f"p={p}: 线谱峰均比={rec['linear_peak_to_mean']:.12f}（精确 (p+1)/p="
            f"{exact:.12f}，误差 {err:.2e}）；抛物线 (p+1)ρ_max="
            f"{rec['parabolic_max_r']:.4f} > {0.5 * p:.1f}；W_max={rec['W_max']:.4f}；"
            f"-log10 p={rec['neg_log10_p_gumbel']:.4f} -> {'OK' if ok else 'NG'}"
        )
    add_assert(
        "D4_weil_parabola_stealth_breakthrough",
        d4_ok,
        "legendre_parabola_field（Jacobsthal 二次和均匀平摊 vs 抛物线去切变）："
        + "；".join(d4_parts),
    )

    # D5
    null_names = ("pi_digits", "sha256_prng", "mobius_mu")
    d5_parts: List[str] = []
    d5_ok = True
    min_p = 1.0
    worst = ""
    for p in PRIMES:
        for nm in null_names:
            rec = tower[str(p)]["objects"][nm]
            pv = rec["p_gumbel"]
            if pv < min_p:
                min_p = pv
                worst = f"{nm}@p={p}"
            if not pv > 0.01:
                d5_ok = False
    w_pi = tower["131"]["objects"]["pi_digits"]["W_max"]
    w_sha = tower["131"]["objects"]["sha256_prng"]["W_max"]
    w_ulam = ulam[131]["W_max"]
    delta_w = w_ulam - max(w_pi, w_sha)
    d5_ok = bool(d5_ok and delta_w > 10.0)
    add_assert(
        "D5_pseudorandom_null_band",
        d5_ok,
        f"全 7 尺度 pi_digits / sha256_prng / mobius_mu 的 p_Gumbel 最小值={min_p:.6f}"
        f"（{worst}，要求 > 0.01）；p=131 分离度 ΔW_max = W_max(Ulam) - "
        f"max{{W_max(π), W_max(SHA256)}} = {w_ulam:.4f} - {max(w_pi, w_sha):.4f} = "
        f"{delta_w:.4f}（要求 > 10.0）",
    )

    # ---------------- 汇总与写盘 ----------------
    n_pass = sum(1 for a in assertions if a["passed"])
    print(f"\n断言结果: {n_pass}/{len(assertions)} 通过")
    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['id']}")

    elapsed = time.perf_counter() - t0
    payload: Dict[str, Any] = {
        "schema_version": "3.0",
        "module": "adtc_v3_number_theory",
        "meta": {
            "python_version": sys.version.split()[0],
            "numpy_version": str(np.__version__),
            "seed_policy": (
                f"白噪声 Monte Carlo 种子 = {MC_SEED_BASE}*p + s（s=0..N_mc-1，"
                f"p<=71 取 N_mc={N_MC_SMALL}，p in {list(N_MC_LARGE_PRIMES)} 取 "
                f"N_mc={N_MC_LARGE}）；D1 直接采样校验场种子 = {MC_SEED_BASE}*p + 77；"
                "其余 7 类确定性对象无随机性。"
            ),
            "int_max_str_digits": int(sys.get_int_max_str_digits()),
            "runtime_env": "Python 3.11 + NumPy（无 SciPy / PIL / matplotlib）",
        },
        "parameters": {
            "primes": list(PRIMES),
            "vmax": VMAX,
            "gamma_em": GAMMA_EM,
            "n_mc_small": N_MC_SMALL,
            "n_mc_large": N_MC_LARGE,
            "n_mc_large_primes": list(N_MC_LARGE_PRIMES),
            "mc_seed_base": MC_SEED_BASE,
            "direct_check_primes": list(DIRECT_CHECK_PRIMES),
            "object_names": list(OBJECT_NAMES),
            "hist_bins": HIST_BINS,
            "r_hist_max": R_HIST_MAX,
            "W_hist_range": [W_HIST_MIN, W_HIST_MAX],
            "top_k_channels": TOP_K_CHANNELS,
            "max_json_bytes": MAX_JSON_BYTES,
        },
        "metrics": {
            "channel_count_formula": "M(p) = 2p^2 - p + 1",
            "channel_counts": {str(p): n_channels(p) for p in PRIMES},
            "beta_moments": {str(p): beta_moments(p) for p in PRIMES},
            "fft_equivalence": fft_eq,
            "gumbel_calibration": gumbel_cal,
            "prime_tower": tower,
        },
        "assertions": assertions,
        "all_passed": bool(n_pass == len(assertions)),
        "runtime_sec": float(elapsed),
    }

    payload = _py(payload)
    _assert_json_finite(payload)
    text = _dumps(payload)
    # 二次校验：标准 json 解析 + allow_nan=False 往返
    json.loads(text)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.write("\n")
    size_bytes = os.path.getsize(OUT_JSON)
    print(f"已写入 {OUT_JSON}（{size_bytes} 字节 = {size_bytes / 1024.0:.1f} KB，"
          f"上限 {MAX_JSON_BYTES / 1024.0:.0f} KB）")
    print(f"总耗时: {elapsed:.2f} s")

    if size_bytes >= MAX_JSON_BYTES:
        print("警告：JSON 体积超出上限！")
        return 1
    return 0 if n_pass == len(assertions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
