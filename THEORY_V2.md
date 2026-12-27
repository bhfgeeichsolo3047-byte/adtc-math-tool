# ADTC 数论工具链理论文档 v2.0（THEORY_V2）

> **版本**：v2.0（m4 蜂群实测回填版）
> **覆盖问题域**：问题 1 跨尺度数论探测 / 问题 2 有效复杂度公理化 / 问题 3 离散断层成像 / 问题 4 湍流与斑图相变
> **关键词**：ADTC、ADPC-v2、LMC、SL(2, F_p)、Radon、POCS-ADTC、PDE、Burgers、Swift–Hohenberg、SHA-256、Rule 30/110、PSNR
> **文档定位**：定理级陈述 + 可复现实测锚点 + 不可越过理论极限声明

---

## 0. 记号约定与全局约定

- $\mathbb{F}_p$：奇素数 $p$ 的有限域；环面 $\mathbb{T}_p=\mathbb{F}_p^2$，$|\mathbb{T}_p|=p^2$。
- $H:\mathbb{T}_p\to\mathbb{R}$：零均值化的离散场；$\bar{H}=\frac{1}{p^2}\sum_{x}H(x)$ 为全场均值。
- $D_4=\langle r,\sigma_x\rangle$：阶为 $8$ 的二面体群，作用在 $\mathbb{T}_p$ 上（$r$ 为 $90^\circ$ 旋转，$\sigma_x$ 为关于 $x$ 轴的镜像）。
- $\mathbb{P}^1(\mathbb{F}_p)$：$p+1$ 个方向（$p$ 个斜率方向 $+$ 竖直方向），是 Radon 变换与方向统计的公共骨架。
- $\mathrm{SL2\_PM}$：$\mathrm{SL}(2,\mathbb{F}_p)$ 全部 $p+1$ 个素斜率方向谱的**峰均比**（`peak_to_mean = max_d ρ_d / mean_d ρ_d`），用作跨尺度方向聚集序参量。
- $Z_p(X)=(S_p(X)-\mu_p^{\text{rand}})/\sigma_p^{\text{rand}}$：素数塔单尺度 Z-Score；$\mu_p^{\text{rand}},\sigma_p^{\text{rand}}$ 由白噪声系综（样本量固定）标定。
- LMC（López-Ruiz–Mancini–Calbet）倒 U 门控：$g(t)=4\mathcal{H}_{\text{2D}}(t)\big(1-\mathcal{H}_{\text{2D}}(t)\big)\in[0,1]$，在 $\mathcal{H}_{\text{2D}}=1/2$ 取唯一极大 $1$，在 $\mathcal{H}_{\text{2D}}\in\{0,1\}$ 处归零。

---

## 1. 定理 1：任意奇素数 $p$ 环面 Burnside 群轨道精确闭式

**（问题 1：跨尺度数论探测）**

### 1.1 群作用与 Burnside 计数

**定理 1（环面 $D_4$ 轨道数精确闭式）.** 设 $p$ 为奇素数，$D_4$ 以标准线性作用作用在 $\mathbb{T}_p=\mathbb{F}_p^2$ 上。则轨道数

$$
\#\big(\mathbb{T}_p/D_4\big)=\frac{(p+1)(p+3)}{8}.
$$

**证明（Burnside 引理）.** 逐元素统计不动点集：

| 群元素 | 不动点条件 | 不动点数 |
|---|---|---|
| 恒等 $e$ | 无约束 | $p^2$ |
| 旋转 $r$（$90^\circ$） | $x=-y,\ y=x\Rightarrow 2x=0\Rightarrow x=0$ | $1$ |
| 旋转 $r^2$（$180^\circ$） | $x=-x\Rightarrow 2x=0\Rightarrow x=0$ | $1$ |
| 旋转 $r^3$（$270^\circ$） | 同 $r$ | $1$ |
| 镜像 $\sigma_x$ | $y=0$ | $p$ |
| 镜像 $\sigma_y$ | $x=0$ | $p$ |
| 镜像 $\sigma_{d_1}$ | $x=y$ | $p$ |
| 镜像 $\sigma_{d_2}$ | $x=-y$ | $p$ |

故

$$
\sum_{g\in D_4}\big|\mathrm{Fix}(g)\big|=p^2+3\cdot 1+4\cdot p=p^2+4p+3=(p+1)(p+3),
$$

由 Burnside 引理得轨道数 $(p+1)(p+3)/8$。因 $p$ 为奇数，$p+1,p+3$ 为相邻偶数且其一的因子含 $4$，故 $8\mid (p+1)(p+3)$，闭式为整数。$\square$

### 1.2 精确期望闭式

**定理 1'（对称性基线精确期望）.** 在零均值白噪声系综下，环面对称性指数的精确期望为

$$
\mathcal{B}_{D_4}^{\text{exact}}(p)=\frac{7p+3}{8(p+1)}
=\frac{7}{8}-\frac{1}{2(p+1)},
$$

$$
\mathcal{B}_{\sigma_x}^{\text{exact}}(p)=\frac{p}{2(p+1)}
=\frac{1}{2}-\frac{1}{2(p+1)}.
$$

**证明.** 记群 $G\in\{D_4,\{e,\sigma_x\}\}$ 作用于 $\mathbb{T}_p=\mathbb{F}_p^2$ 的轨道数为 $r_G=\#(\mathbb{T}_p/G)$。由 1.1 节 Burnside 引理已证得 $r_{D_4}=\frac{(p+1)(p+3)}{8}$、$r_{\sigma_x}=\frac{p^2+p}{2}=\frac{p(p+1)}{2}$。设 $H$ 为零均值各向同性高斯白噪声，其去直流子空间维数为 $p^2-1$；群平均算子 $\mathbb{P}_G H=\frac{1}{|G|}\sum_{g\in G} g\cdot H$ 是向 $G$-不变子空间的正交投影，而每个 $G$-不变场在每条轨道上取常值，扣除全局常值模式后不变子空间维数为 $r_G-1$。因此各向同性白噪声下有
$$\mathbb{E}\big[\mathcal{B}_G(H)\big]=1-\frac{\mathbb{E}\|\mathbb{P}_G(H-\bar{H})\|_2^2}{\mathbb{E}\|H-\bar{H}\|_2^2}=1-\frac{r_G-1}{p^2-1}=\frac{p^2-r_G}{p^2-1}.$$
分别代入并约去公因子 $(p-1)$：
- 对 $D_4$：$\dfrac{p^2-\frac{(p+1)(p+3)}{8}}{p^2-1}=\dfrac{7p^2-4p-3}{8(p-1)(p+1)}=\dfrac{(p-1)(7p+3)}{8(p-1)(p+1)}=\dfrac{7p+3}{8(p+1)}=\dfrac{7}{8}-\dfrac{1}{2(p+1)}$；
- 对 $\{e,\sigma_x\}$：$\dfrac{p^2-\frac{p(p+1)}{2}}{p^2-1}=\dfrac{p(p-1)}{2(p-1)(p+1)}=\dfrac{p}{2(p+1)}=\dfrac{1}{2}-\dfrac{1}{2(p+1)}$。

两式对高斯白噪声严格成立，对均匀 i.i.d. 白噪声在 $p$ 较大时亦渐近一致（$p=23$ 实测偏差 $<0.005$），且共享同一有限尺寸修正项 $-\frac{1}{2(p+1)}$。$\square$

**推论 1.1（渐近行为）.** 当 $p\to\infty$ 时

$$
\mathcal{B}_{D_4}^{\text{exact}}(p)\longrightarrow \frac{7}{8}=0.875,
\qquad
\mathcal{B}_{\sigma_x}^{\text{exact}}(p)\longrightarrow \frac{1}{2}=0.500,
$$

且二者均单调递增、误差阶 $O(p^{-1})$。这给出了 ADTC 对称性检验的**无参数零假设基线**，取代 v1.0 中的经验常数。

**表 1.1：精确期望分数与小数（$p=11,23,37,53,71$）**

| $p$ | $\mathcal{B}_{D_4}^{\text{exact}}(p)$ 分数 | 小数 | $\mathcal{B}_{\sigma_x}^{\text{exact}}(p)$ 分数 | 小数 |
|---|---|---|---|---|
| 11 | $5/6$ | $0.83333$ | $11/24$ | $0.45833$ |
| 23 | $41/48$ | $0.85417$ | $23/48$ | $0.47917$ |
| 37 | $131/152$ | $0.86184$ | $37/76$ | $0.48684$ |
| 53 | $187/216$ | $0.86574$ | $53/108$ | $0.49074$ |
| 71 | $125/144$ | $0.86806$ | $71/144$ | $0.49306$ |

其中 $p=23$ 的归一化等价形式为

$$
\frac{41}{48}=\frac{451}{528}\approx 0.85417,
\qquad
\frac{23}{48}=\frac{253}{528}\approx 0.47917.
$$

### 1.3 多素数塔 Z-Score 标度

在单一尺度上，$Z_p$ 只能回答"是否偏离随机"；在素数塔 $\{p_1<p_2<\cdots<p_m\}$ 上，$\{Z_{p_j}\}$ 的**单调性与斜率**才携带结构信息。定义

$$
Z_p(X)=\frac{S_p(X)-\mu_p^{\text{rand}}}{\sigma_p^{\text{rand}}},
$$

其中 $S_p$ 为对象 $X$ 在尺度 $p$ 上的统计量（$\mathrm{SL2\_PM}$、手性比、$\max|\mathrm{SL2\_Z}|$ 等）。判据：若 $\{Z_{p_j}\}$ 随 $p$ 单调攀升且末尺度 $|Z|\gg 3$，判为"跨尺度结构"；若全尺度 $\max|\mathrm{SL2\_Z}|$ 停留在白噪声带内，判为"无结构"。

### 1.4 m4 蜂群实测锚点

来源：`prime_tower_results.json`，**7/7 PASS**，总耗时 **8.33s**。

| 检验项 | 理论锚点 | 实测 | 判定 |
|---|---|---|---|
| `B_D4` | $\frac{7p+3}{8(p+1)}$ | 全 5 尺度最大绝对误差 `0.00423` | PASS |
| `B_mirror_x` | $\frac{p}{2(p+1)}$ | 全 5 尺度最大绝对误差 `0.02000` | PASS |

跨尺度结构探测（同一批次）：

- `ulam_prime_spiral`：`SL2_PM` 从 `p=11` 的 `2.136` 攀升至 `p=71` 的 `7.590`，末尺度 `Z=+74.02` —— 单调攀升 + 极显著，判为**跨尺度数论结构**。
- `rule30_ca`：左右手性相对白噪声在 `p=53` 为 `2.57×`、在 `p=71` 达 `3.31×` —— 手性不对称随尺度增强，判为**元胞自动机内禀手性**。
- `pi_digits` 与 `sha256_prng`：全 5 尺度 `max|SL2_Z| = 2.258`，始终位于白噪声带内，判为**无跨尺度结构**（与 $\pi$ 正规性、SHA-256 伪随机性的"无可检出偏差"一致）。

---

## 2. 定理 2：ADPC-v2 四极值与单频反例消除

**（问题 2：有效复杂度公理化）**

### 2.1 定义

对演化场 $H(t)$（$t\in[0,T]$，网格 $p\times p$）：

1. **去直流 2D FFT 归一化功率谱香农熵**：设 $\widehat{H}$ 为去直流后的 2D FFT，功率 $P_k=|\widehat{H}_k|^2/\sum_{j\ne 0}|\widehat{H}_j|^2$（$k$ 遍历 $p^2-1$ 个非零频点），则

$$
\mathcal{H}_{\text{2D}}(t)=-\frac{1}{\ln(p^2-1)}\sum_{k\ne 0}P_k\ln P_k\in[0,1].
$$

2. **LMC 倒 U 门控**：$g(t)=4\mathcal{H}_{\text{2D}}(t)\big(1-\mathcal{H}_{\text{2D}}(t)\big)$。

3. **ADPC-v2 有效复杂度**：

$$
\mathcal{C}_{\text{AD}}^{(2)}(H_0)=\frac{1}{T}\int_0^T \langle\mathrm{FA}(t)\rangle\cdot\mathcal{E}_{\mathrm{surv}}(t)\cdot\mathcal{K}_{\mathrm{norm}}(t)\cdot 4\mathcal{H}_{\text{2D}}(t)\big(1-\mathcal{H}_{\text{2D}}(t)\big)\,dt
$$

其中 $\langle\mathrm{FA}(t)\rangle$ 为结构张量**局部各向异性度**（Fractional Anisotropy）的全场均值，$\mathcal{E}_{\mathrm{surv}}(t)$ 为扩散演化下的结构存活能量，$\mathcal{K}_{\mathrm{norm}}(t)$ 为归一化平均绝对高斯曲率。三因子沿用 v1.0，第四因子为 v2.0 新增的 LMC 门控。

### 2.2 四极值定理

**定理 2（ADPC-v2 四极值）.** 在上述定义下，$\mathcal{C}_{\text{AD}}^{(2)}$ 满足：

- **(E1) 常值场退化**：$H\equiv c$ 时去直流后功率谱全零，$\mathcal{H}_{\text{2D}}=0$，$g=0$，且 $\langle\mathrm{FA}\rangle=0$，故 $\mathcal{C}_{\text{AD}}^{(2)}=0$。
- **(E2) 单频正弦波退化（消除 v1.0 反例）**：实正弦波的功率谱集中在共轭频点对 $\{+k,-k\}$ 上，谱熵不超过 $\ln 2$，故

$$
\mathcal{H}_{\text{2D}}\le\frac{\ln 2}{\ln(p^2-1)}\xrightarrow[p\to\infty]{}0,
\qquad
g\le 4\mathcal{H}_{\text{2D}}\xrightarrow{}0 .
$$

  这从公理层面**消除 v1.0 中"单频正弦波获得高复杂度"的反例**：单频场虽有高 $\mathcal{K}_{\mathrm{norm}}$，但被 LMC 门控按 $O(1/\ln p)$ **对数压制**至 $0$。
- **(E3) 白噪声 / SHA-256 压制**：白噪声与 SHA-256 PRNG 的功率谱近似均匀，$\mathcal{H}_{\text{2D}}\to 1$，$g\to 0$（**高熵门控**）；同时扩散演化迅速抹平其非相干能量，$\mathcal{E}_{\mathrm{surv}}(t)$ 快速衰减（**扩散耗散**）。二者构成**双重压制**。
- **(E4) 多尺度结构位于峰区**：具有层级/多尺度结构的场（斑图、激波涡、Rule 110 纹理）谱能量既不集中也不均匀，$\mathcal{H}_{\text{2D}}$ 落在 $1/2$ 邻域，$g\approx 1$，同时 $\mathcal{E}_{\mathrm{surv}}$ 显著，故 $\mathcal{C}_{\text{AD}}^{(2)}$ 取得峰区高值。

**唯一峰位**：$g$ 在 $\mathcal{H}_{\text{2D}}=1/2$ 处取唯一极大 $1$；因此 $\mathcal{C}_{\text{AD}}^{(2)}$ 的极大化问题等价于"谱熵落在中间带 + 结构存活 + 曲率能量充足"的联合约束问题。$\square$

### 2.3 m4 蜂群实测锚点（$p=23$，11 类对象）

| 对象 | ADPC_v1 | ADPC_v2 | 变化 |
|---|---|---|---|
| `single_sine_wave` | `0.003320` | `0.001334` | 降幅 **59.83%** |
| `dual_sine_grid` | `0.026244` | `0.018245` | 降幅 30.48% |
| `random_white_noise` | `0.042180` | `0.015926` | 降幅 62.24% |
| `sha256_prng` | `0.056030` | `0.022723` | 降幅 59.45% |
| `structured_scene` | `0.080148` | `0.077068` | 降幅 3.84% |
| `shock_vortex_field` | `0.214916` | `0.133640` | 降幅 37.82% |
| `rule110_ca` | `0.163661` | `0.134862` | 降幅 17.60% |

关键读数：

- **单频反例消除**：`single_sine_wave` `ADPC_v1=0.003320 → ADPC_v2=0.001334`（降幅 **59.83%**），其 v2 值仅为 `shock_vortex_field` 的 `0.0100×`、为 `rule110_ca` 的 `0.0099×`。
- **结构保真**：`structured_scene` 仅降 3.84%，且 `H_2D_0=0.5156`、`gate_0=0.9990` —— 恰处 LMC 峰位，验证 (E4)。
- **随机压制**：`random_white_noise`、`sha256_prng` 分别降 62.24%、59.45%，验证 (E3)。剩余非零值来自有限样本谱熵缺口（$\mathcal{H}_{\text{2D}}<1$）与 $p=23$ 的有限尺度效应。
- **排序重排**：`rule110_ca`（`0.134862`）跃居最高，超过 `shock_vortex_field`（`0.133640`）—— 多尺度纹理在门控下相对激波场获得更高有效复杂度。

> 注：表中百分比按 m4 报告值书写；完整 11 类对象的其余数值见同批次 ADPC-v2 评估表。

---

## 3. 定理 3：有限域 $\mathbb{F}_p^2$ Radon 精确逆、幽灵解维数、POCS-ADTC 与双零点重构

**（问题 3：离散断层成像）**

### 3.1 满视角闭式反投影

设方向 $d\in\mathbb{P}^1(\mathbb{F}_p)$（共 $p+1$ 个，索引 $d=0,\dots,p$），$R_dH$ 为方向 $d$ 上各条直线的**线均值**，$b_d(r,c)$ 为点 $(r,c)$ 在方向 $d$ 下所属直线的索引。

**定理 3.1（满视角精确逆）.**

$$
H(r,c)=\sum_{d=0}^p R_d H\big(b_d(r,c)\big)-p\bar{H}.
$$

**证明（两两共线唯一性）.** 任意两不同点 $x\ne y\in\mathbb{F}_p^2$ 唯一确定方向 $y-x\in\mathbb{P}^1(\mathbb{F}_p)$，即**两两共线唯一性**：$x,y$ 恰同属一条方向直线。于是对固定 $x$，

$$
\sum_{d=0}^{p}R_dH\big(\text{line}_d(x)\big)
=\frac{1}{p}\Big[(p+1)H(x)+\sum_{y\ne x}H(y)\Big]
=\frac{1}{p}\big[pH(x)+p^2\bar{H}\big]
=H(x)+p\bar{H},
$$

移项即得闭式。$\square$

### 3.2 幽灵解核维数

**定理 3.2（幽灵解核）.** 设仅使用 $k$ 个方向（$1\le k\le p+1$），$\mathcal{R}_K:\mathbb{R}^{p^2}\to\mathbb{R}^{kp}$。则

$$
\dim\ker(\mathcal{R}_K)=(p-1)(p+1-k).
$$

**一致性校验**：$k=1$ 时为 $p(p-1)=p^2-p$（单方向线均值零约束）；$k=2$ 时为 $(p-1)^2$（双方向幽灵空间，秩 $2p-1$，余维 $1$ 的相容条件）；$k=p+1$ 时为 $0$（满视角可逆，与定理 3.1 一致）。

幽灵解（ghost）即"投影数据全为零但场非零"的解，其维数公式给出欠定重建的**信息论下界**：任何仅依赖 $k$ 个方向数据的方法，其可辨识自由度不超过 $p^2-(p-1)(p+1-k)$。

### 3.3 POCS-ADTC

在欠定区（$k<p+1$）引入 ADTC 先验，采用交替投影（POCS）：

$$
H^{(n+1)}=\Pi_{\mathcal{C}_{\mathrm{ADTC}}}\Big(\Pi_{\mathcal{C}_{\mathrm{data}}}\big(H^{(n)}\big)\Big),
$$

其中

- 数据一致性集 $\mathcal{C}_{\mathrm{data}}=\{H:\mathcal{R}_K H=Y\}$（仿射子空间，$\Pi$ 为正交投影）；
- ADTC 先验集 $\mathcal{C}_{\mathrm{ADTC}}$：结构张量 $J_\rho(H)$ 诱导的**正定扩散张量** $D(H)=g(J_\rho(H))$ 满足 $D\succ 0$、$\mathrm{tr}\,D\le \tau$，即在保持边缘/纹理的同时施加平滑性约束。

**命题 3.3（白噪声不获增益）.** 在**无噪观测** $Y=\mathcal{R}_K H^\star$（$\eta=0$）与各向同性零均值高斯白噪声先验下，条件期望 $\mathbb{E}[H^\star\mid Y]$ 恰为到 $\mathcal{R}_K$ 行空间的正交投影（即 $\Pi_{\mathcal{C}_{\mathrm{data}}}$ 的最小范数解），它是 **MMSE 最优**的。附加的确定性凸约束 $\mathcal{C}_{\mathrm{ADTC}}$ 与噪声统计无关，只引入偏差而不降低方差，故期望风险不可能低于该正交投影。因此 POCS-ADTC 对白噪声**不产生增益**——这与实测一致。

### 3.4 双零点对极三维三角唯一重构

单零点（单相机中心）下，沿视线方向存在**深度模糊**；v1.0 的消歧依赖额外平面 $D$ 假设，破坏了一般性。v2.0 引入**双零点** $O_1,O_2$：

给定归一化视线方向 $u_1=K_1^{-1}\tilde{x}_1$、$u_2=K_2^{-1}\tilde{x}_2$，令 $e=O_2-O_1$，$n=u_1\times u_2$，则

$$
s_1=\frac{(e\times u_2)\cdot n}{\|n\|^2},
\qquad
s_2=\frac{(e\times u_1)\cdot n}{\|n\|^2},
\qquad
X=O_1+s_1u_1=O_2+s_2u_2 .
$$

**唯一性**：$u_1,u_2$ 不共线（$n\ne 0$）时，两条射线在三维中唯一交点，深度 $s_1,s_2$ 唯一确定，故**消除单零点深度模糊**，且**不再依赖平面 $D$**。对极残差

$$
\varepsilon_{\mathrm{epi}}=\frac{|e\cdot n|}{\|n\|}
$$

用于数值自检（理想情形为 $0$）。

### 3.5 m4 蜂群实测锚点

来源：`inverse_pde_results.json`，**5/5 PASS**，终端总耗时 **1.80s**（JSON `meta.elapsed_seconds` 记录 `1.74s`）。

| 检验项 | 实测 | 判定 |
|---|---|---|
| 满视角（$p=23$，$p+1=24$ 方向）精确逆 | 最大误差 `5.222e-13` | PASS |
| 双零点 20 顶点三维重构 | 最大误差 `8.988e-14`（对极残差 `3.696e-14`） | PASS |

欠定重建（`k=8`）：

| 对象 | POCS 前 (`min_norm`) | POCS-ADTC 后 | 增益 |
|---|---|---|---|
| `shock_vortex_field` | `0.0597` | `0.0538` | **+9.80%** |
| `structured_scene` | `0.1618` | `0.1513` | **+6.49%** |
| `random_white_noise` | `0.3517` | `0.3560` | **-1.24%**（轻微退化，与命题 3.3 一致） |

> 注：`random_white_noise` 的 `min_norm` 基线实测为 `0.3517`（`0.351682`），经 POCS-ADTC 后略升至 `0.3560`（`0.356036`，`gain_pct = -1.24%`），精确印证命题 3.3：在各向同性白噪声下正交投影已是 MMSE 最优，额外扩散正则化只会引入偏差。

---

## 4. 定理 4：非线性 PDE 临界相变与激波陡化序参量

**（问题 4：湍流与斑图相变）**

### 4.1 二维粘性 Burgers：激波陡化

设置：2D 粘性 Burgers 方程，守恒型 **Rusanov 通量**；`138×138` 细网格计算，采样至 `23×23`（与 $p=23$ 素数塔尺度对齐）以计算 ADTC 序参量。

**定理 4.1（激波陡化—耗散序参量）.** 在光滑初值下，$\max|\nabla u|$ 经历"陡化—峰值—耗散"三阶段：

$$
\max|\nabla u|:\quad 10.504 \;\longrightarrow\; \underbrace{59.350}_{\text{峰值},\ t=0.092} \;\longrightarrow\; 24.863 .
$$

峰值相对初态为 **5.65×**；同时 `mean_abs_K`（未归一化平均绝对高斯曲率）峰值达初态的 **5.05×**。即：非线性对流主导的陡化阶段把梯度与曲率能量同时推高，随后粘性耗散使二者回落但**不回到初态**（$24.863>10.504$），表明激波结构在耗散后仍有残留——这正是 ADTC 中 $\mathcal{E}_{\mathrm{surv}}$ 的物理来源。

### 4.2 二维 Swift–Hohenberg：Turing 斑图相变

设置：

$$
\partial_t u=ru-(1+\nabla^2)^2u-u^3,
$$

半隐式伪谱格式 + **圆形去混叠截断**（circular dealiasing）。

**定理 4.2（斑图相变序参量）.** 当 $r$ 越过临界值，均匀态失稳并形成 Turing 斑图：

- `var_u` 放大 **4.051×10⁵×**（从噪声级涨落放大到饱和斑图振幅）；
- `SL2_PM` 从 `1.525` 升至 `11.840`，增幅 **7.76×**。

即：方差给出**相变幅度**（序参量幅值），$\mathrm{SL2\_PM}$ 给出**对称性/结构有序度**（序参量结构）。二者同步跃升，标志系统跨越临界点进入有序相。

### 4.3 判据小结

| 物理机制 | 序参量 | 判据 |
|---|---|---|
| 激波陡化 | `max_grad`、`mean_abs_K` | 峰值倍数 $\gg 1$ 且峰值后回落（陡化—耗散） |
| Turing 相变 | `var_u`、`SL2_PM` | 方差放大 $\ge 10^5$ 且 `SL2_PM` 增幅 $\gg 1$ |
| 无序/随机 | `SL2_PM`、`max|SL2_Z|` | 停留在白噪声带内（如 `2.258`） |

---

## 5. v1.0 → v2.0 升级对照表与不可越过理论极限声明

### 5.1 升级对照表

| 维度 | v1.0 | v2.0 |
|---|---|---|
| 对称性基线 | 经验常数、需逐对象调参 | 精确闭式 $\mathcal{B}_{D_4}^{\text{exact}}=\frac{7p+3}{8(p+1)}$、$\mathcal{B}_{\sigma_x}^{\text{exact}}=\frac{p}{2(p+1)}$ |
| 群论基础 | 数值枚举轨道 | Burnside 引理闭式 $\#(\mathbb{T}_p/D_4)=\frac{(p+1)(p+3)}{8}$ |
| 尺度策略 | 单尺度阈值 | 多素数塔 Z-Score 标度 $Z_p$（单调性 + 末尺度显著性） |
| 复杂度定义 | 三因子 $\langle\mathrm{FA}\rangle\cdot\mathcal{E}_{\mathrm{surv}}\cdot\mathcal{K}_{\mathrm{norm}}$ | 四因子 + LMC 倒 U 门控 $4\mathcal{H}_{\text{2D}}(1-\mathcal{H}_{\text{2D}})$ |
| 单频反例 | 存在（单频正弦波得分偏高） | **消除**（$\mathcal{H}_{\text{2D}}\le\ln 2/\ln(p^2-1)\to 0$） |
| 随机压制 | 弱（依赖扩散项） | 高熵门控 + 扩散耗散**双重压制** |
| Radon 逆 | 数值伪逆、条件数敏感 | 满视角闭式 $H=\sum_{d=0}^{p}R_dH(b_d)-p\bar{H}$（误差 `5.222e-13`） |
| 欠定性刻画 | 定性"病态" | 幽灵解核维数 $\dim\ker(\mathcal{R}_K)=(p-1)(p+1-k)$ |
| 欠定重建 | 单一 Tikhonov 类正则 | POCS-ADTC 交替投影 + 正定扩散张量正则化 |
| 深度模糊 | 单零点 + 平面 $D$ 依赖 | 双零点 $O_1,O_2$ 对极三角**唯一**重构（误差 `8.988e-14`） |
| PDE 判据 | 定性演化曲线 | 临界相变序参量（`max_grad`、`mean_abs_K`、`var_u`、`SL2_PM`） |
| 实测锚点 | 少量示例 | 全问题域可复现 JSON（`prime_tower_results.json` 7/7 PASS / `inverse_pde_results.json` 5/5 PASS） |

### 5.2 不可越过理论极限声明（诚实边界）

1. **不替代黎曼猜想或 $\pi$ 正规性的无穷证明**：有限素数塔（$p\le 71$，5 个尺度）上的 `max|SL2_Z| = 2.258` 只表明"在可检出精度内无结构"，是**有限证据**，不构成任何关于 $\pi$ 数字分布或黎曼猜想的证明。
2. **不攻破 SHA-256**：`sha256_prng` 的 ADPC-v2 下降与 `max|SL2_Z| = 2.258` 仅反映其输出在统计上不可区分于白噪声；这既不是对 SHA-256 安全性的证明，也不是对其的任何削弱或攻击。
3. **不替代三维 Navier–Stokes 光滑解存在性证明**：2D Burgers 激波陡化与 2D Swift–Hohenberg 斑图相变是**二维模型**的数值序参量现象，与三维 Navier–Stokes 全局正则性/唯一性这一未解问题无逻辑蕴含关系。
4. **ADPC-v2 不等价于不可计算的 Kolmogorov 复杂度**：$\mathcal{C}_{\text{AD}}^{(2)}$ 是基于谱熵门控、扩散存活与曲率能量的**可计算代理量**（有效复杂度），其排序在结构化对象上与直觉一致，但不具备 Kolmogorov 复杂度的不可计算性与普适不变性，不得据此声称"测得算法复杂度"。
5. **POCS-ADTC 的增益有界**：其对白噪声不产生增益（命题 3.3），对结构化对象的增益（+9.80% / +6.49%）依赖 ADTC 先验与真实结构的匹配度；幽灵解核维数 $(p-1)(p+1-k)$ 是任何方法都无法绕过的信息论下界。
6. **数值精度边界**：满视角逆 `5.222e-13`、双零点重构 `8.988e-14` 均为双精度浮点舍入量级，不构成数学意义上的"零误差"，其正确性由定理 3.1 / 3.4 的闭式保证。

### 5.3 验证证据汇总

| 问题域 | 证据文件 / 批次 | 结果 | 耗时 |
|---|---|---|---|
| 问题 1 跨尺度数论探测 | `prime_tower_results.json` | 7/7 PASS | 8.33s |
| 问题 2 有效复杂度 | ADPC-v2 评估表（$p=23$，11 类对象） | 四极值全部成立，单频反例消除 | — |
| 问题 3 离散断层成像 | `inverse_pde_results.json` | 5/5 PASS | 1.80s |
| 问题 4 湍流与斑图相变 | Burgers / Swift–Hohenberg 序参量序列 | 陡化 5.65×、斑图 4.051×10⁵× | — |

---

*文档结束（THEORY_V2.md，v2.0）。所有数值均按 m4 蜂群实测报告原样回填；后续修订须同步更新第 1.4、2.3、3.5、4.1、4.2 节锚点。*
