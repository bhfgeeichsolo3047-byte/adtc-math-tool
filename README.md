# ADTC v3.0 — 算术–扩散张量微积分

**Arithmetic–Diffusion Tensor Calculus (ADTC) v3.0: Finite-Field Arithmetic Geometry, Phase-Robust Complexity, Discrete Tomography, Critical Dynamics & Lean 4 Formal Verification**

[![Lean 4.16.0](https://img.shields.io/badge/Lean_4.16.0-38%2F38_Theorems_Verified-2ea44f)](lean4_verify/lean4_verification_report.json)
[![Zero Sorry](https://img.shields.io/badge/sorry_%2F_custom_axioms-0-brightgreen)](lean4_verify/ADTC/CheckAxioms.lean)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-19%2F19_v3_%2B_18%2F18_v1%2Fv2_PASS-blue)](benchmark_v3_summary.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 简介 / Overview

ADTC v3.0 是一个从二维离散 RGB 高度场与零点射影几何出发，统一融合**有限域算术几何、空间各向异性扩散张量与射影不变量**的数学分析与计算验证框架。项目覆盖四大跨学科核心问题，实现了从理论推导（v1.0 → v3.0）、纯 Python/NumPy 可复现数值实测，到**零外部依赖纯 Lean 4.16.0 形式化机器证明**的完整闭环。

- **📄 学术论文（Markdown 完整版）**：[PAPER_ADTC_V3.md](PAPER_ADTC_V3.md)
- **📄 学术论文（LaTeX `ctexart` 源码）**：[PAPER_ADTC_V3.tex](PAPER_ADTC_V3.tex)（支持 Overleaf / XeLaTeX 一键编译）
- **🔬 交互式可视化实验室**：[adtc_v3_lab.html](adtc_v3_lab.html)（单文件 `214.40 KB`，零第三方图表库，下载后浏览器直接打开）
- **✅ Lean 4.16.0 形式化验证工程**：[lean4_verify/](lean4_verify/)（`38/38` 定理通过，5 条零公理，`0` 条使用 `Classical.choice`）

---

## 核心验证摘要 / Verification Summary

| 验证门控 | 结果 | 说明 |
|---|---|---|
| **Lean 4.16.0 形式化机器验证** | **38 / 38 PASS** | 零外部依赖（纯 `Init`/`Std`），全量冷编译 `3.13 s`、0 警告、`sorry=0`、`admit=0`、自定义公理 `=0` |
| **v3.0 全量数值断言（`D1..G5`）** | **19 / 19 PASS** | M1 数论 (5) + M2 复杂度 (5) + M3 逆问题/几何 (4) + M4 PDE/EWS (5) |
| **v1.0 / v2.0 隔离回归** | **18 / 18 PASS** | 在 `tempfile.TemporaryDirectory()` 中独立执行，13 个基线文件 SHA-256 **13 / 13** 零篡改 |
| **交互实验室静态合规校验** | **9 / 9 PASS** | 体积 `214.40 KB < 400 KB`，动态主题变量合规，JSON 零 `NaN`/`Infinity` |

---

## 快速复现 / Reproducibility

环境要求：Python 3.11+ 与 NumPy（无需 SciPy / PIL / matplotlib）；形式化验证需要 Lean `4.16.0` / Lake `5.0.0`。

```bash
# 1. 克隆仓库
git clone https://github.com/bhfgeeichsolo3047-byte/adtc-math-tool.git
cd adtc-math-tool

# 2. 运行 ADTC v3.0 全量门控与 v1.0/v2.0 隔离回归
python run_benchmarks_v3.py

# 3. 执行 Lean 4.16.0 形式化冷编译与 #print axioms 公理审计
cd lean4_verify
lake clean
python run_lean4_audit.py
cd ..

# 4. 重新生成交互实验室 HTML
python build_explorer_v3.py

# 5. 编译学术论文 PDF（需安装 TeX Live / XeLaTeX 或上传至 Overleaf）
xelatex PAPER_ADTC_V3.tex && xelatex PAPER_ADTC_V3.tex
```

---

## 仓库结构 / Repository Layout

| 路径 | 内容说明 |
|---|---|
| `PAPER_ADTC_V3.md` / `PAPER_ADTC_V3.tex` | ADTC v3.0 正式学术论文（中英文摘要、完整定理证明要点、Lean 4 38 定理审计清单、实测数据表与理论极限声明） |
| `THEORY.md` / `THEORY_V2.md` / `THEORY_V3.md` | v1.0 → v3.0 三代演进理论分卷 |
| `lean4_verify/` | 零外部依赖 Lean `4.16.0` 工程（`NumberTheory`, `Complexity`, `InverseGeometry`, `DynamicsPDE`, `CheckAxioms`, `run_lean4_audit.py`, `lean4_verification_report.json`） |
| `adtc_v3_number_theory.py` / `number_theory_v3_results.json` | 问题 1（M1）：7 尺度素数塔、抛物线 Radon FFT、Gumbel 校准与 Legendre 反例 |
| `adtc_v3_complexity.py` / `complexity_v3_results.json` | 问题 2（M2）：110 个等功率谱相位代理对抗与 `ADPC-v3` |
| `adtc_v3_inverse.py` / `inverse_v3_results.json` | 问题 3（M3）：Radon Gram 2D DFT 对角化、18 工况含噪断层 ADMM-TV+ADTC、Huber-IRLS 与 5-DoF 无塌缩外参自校准 |
| `adtc_v3_pde_ews.py` / `pde_ews_v3_results.json` | 问题 4（M4）：Swift–Hohenberg 临界慢化与 EWS、Gray–Scott 12 点 4 相态分类、2D NS 拟涡能级联与间歇性 |
| `run_benchmarks_v3.py` / `benchmark_v3_summary.json` | M5 总控门控与隔离回归套件 |
| `build_explorer_v3.py` / `adtc_v3_lab.html` | v3.0 单页交互数学实验室 |
| `adtc_core.py`, `run_benchmarks.py`, `adtc_v2_*.py`, `*.html` | v1.0 / v2.0 受保护基线代码、实测 JSON 与交互页（SHA-256 逐字节零篡改） |

---

## 科学边界与不可越过理论极限声明

本项目严格区分**可证定理、有限尺度实证发现与不可越过理论极限**，明确**不构成**：
1. 黎曼猜想、Möbius/Sarnak 随机性猜想或 $\pi$ 正规性的无穷证明；
2. SHA-256 密码学单向性/抗碰撞性证明或任何密码分析攻击；
3. 与不可计算的 Kolmogorov 复杂度 $K(x)$ 等价的泛函（`ADPC-v3` 仍是多项式时间代理测度）；
4. 千禧年难题三维不可压 Navier–Stokes 方程光滑解存在性与全局正则性的任何蕴含（问题 4 仅研究缺乏涡旋拉伸项的二维周期环面衰减湍流）；
5. 消除欠定算术 Radon 幽灵零空间下界 $(p-1)(p+1-k)$ 或无条件预警一切非准静态突变分岔。

## License

本项目采用 [MIT License](LICENSE) 开源许可。
