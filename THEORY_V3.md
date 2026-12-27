# 算术扩散张量几何与零点射影理论（ADTC）v3.0 理论报告

> **版本**：v3.0（增量构建于 `THEORY.md` v1.0 与 `THEORY_V2.md` v2.0 之上；全部 13 个 v1.0/v2.0 基线文件 SHA-256 零篡改）
> **实证环境**：Python 3.11.9 + NumPy 2.4.6（无 SciPy / PIL / matplotlib），确定性随机种子全流程可复现
> **汇总基准**：[`benchmark_v3_summary.json`](benchmark_v3_summary.json) —— v3.0 断言 **19/19 PASS**，v1.0/v2.0 隔离临时目录回归 **18/18 PASS**，13 个受保护基线文件 **13/13 零改动**
> **结构承诺**：严格遵循**三元分区**——（一）可证定理；（二）实证算法与数值发现；（三）不可越过理论极限声明。严禁把有限尺度数值现象夸大为未解数学猜想的无穷证明。

---

## 一、可证定理

本节仅陈述可在有限维代数、离散傅里叶分析、概率论、凸优化及线性化偏微分方程框架内严格推导或证明的命题。

### 1.1 定理 1A：有限域抛物线族互斥轨道定理

设 $p$ 为奇素数，环面网格 $\mathbb{F}_p^2 = \{(x, y) \in \mathbb{F}_p^2\}$。定义两条互不退化的二次抛物线族：

1. **竖直抛物线族** $\mathcal{P}_{\mathrm{V}}$（参数 $(a, b) \in \mathbb{F}_p^2$，截距 $c \in \mathbb{F}_p$）：
   $$
   L_{a,b,c}^{\mathrm{V}} = \left\{(x, y) \in \mathbb{F}_p^2 : y \equiv a x^2 + b x + c \pmod p\right\}.
   $$
2. **水平抛物线族** $\mathcal{P}_{\mathrm{H}}$（限定 $a \in \mathbb{F}_p^\times$ 以剔除与竖直斜率族重复的纯直线，参数 $b \in \mathbb{F}_p$，截距 $c \in \mathbb{F}_p$）：
   $$
   L_{a,b,c}^{\mathrm{H}} = \left\{(x, y) \in \mathbb{F}_p^2 : x \equiv a y^2 + b y + c \pmod p\right\}.
   $$

再计入水平/竖直基坐标直线簇（等价于 $L^{\mathrm{V}}$ 在 $a=0$ 时的退化情形和竖直线 $x=c$），总通道数满足：

$$
M(p) = \underbrace{p^2}_{\mathcal{P}_{\mathrm{V}}:\ (a,b)\in\mathbb{F}_p^2} + \underbrace{p(p-1)}_{\mathcal{P}_{\mathrm{H}}:\ a\in\mathbb{F}_p^\times,\ b\in\mathbb{F}_p} + \underbrace{1}_{x\equiv c} = 2p^2 - p + 1.
$$

**证明**：
- 对固定的 $(a, b) \in \mathbb{F}_p^2$，映射 $\pi_{a,b}^{\mathrm{V}}(x, y) = (y - ax^2 - bx) \bmod p$ 是 $\mathbb{F}_p^2 \to \mathbb{F}_p$ 的满射，且每个原像纤维 $L_{a,b,c}^{\mathrm{V}}$ 恰含 $p$ 个像素；因此 $\{L_{a,b,c}^{\mathrm{V}}\}_{c=0}^{p-1}$ 构成 $\mathbb{F}_p^2$ 的一个**精确 $p$-划分**（两两互不相交，并集为全网格）。
- 对固定的 $a \in \mathbb{F}_p^\times,\ b \in \mathbb{F}_p$，映射 $\pi_{a,b}^{\mathrm{H}}(x, y) = (x - ay^2 - by) \bmod p$ 同理构成 $\mathbb{F}_p^2$ 的一个精确 $p$-划分。
- 任一 $L_{a,b,c}^{\mathrm{H}}$（$a \ne 0$）不可能等于任何 $L_{a',b',c'}^{\mathrm{V}}$：前者在某个 $x_0$ 上有 2 个不同的 $y$ 值（因二次方程 $ay^2+by+(c-x_0)=0$ 在奇素数域 $\mathbb{F}_p$ 中判别式为非零平方元的 $x_0$ 恰有 $(p-1)/2$ 个），而后者对每个 $x$ 恰有唯一 $y$ 值。同理竖直线 $x=c$ 不属于前两族。因此 $2p^2 - p + 1$ 个通道**两两严格不重复**。$\square$

---

### 1.2 定理 1B：去二次曲率 Fourier 切片 Parseval 守恒定理

对任意实值零均值场 $H : \mathbb{F}_p^2 \to \mathbb{R}$（满足 $\sum_{x,y} H(x,y)=0$ 且 $\mathrm{Var}(H) = p^{-2}\|H\|_2^2 > 0$），设 $F = \mathcal{F}_{2\mathrm{D}}(H)$ 为二维离散傅里叶变换：
$$
F(u, v) = \sum_{x=0}^{p-1}\sum_{y=0}^{p-1} H(x, y)\, e^{-2\pi i (ux + vy)/p}.
$$
对固定竖直抛物线参数 $(a, b)$，定义**去二次曲率剪切场**：
$$
\widetilde{H}_{a}(x, y') = H\bigl(x,\, (y' + ax^2) \bmod p\bigr).
$$
则 $\widetilde{H}_a$ 的沿 $x$ 方向线性斜率 $b$ 的抛物线 Radon 投影均值与二维傅里叶切片严格满足：
$$
\widehat{S}_{a,b}^{\mathrm{V}}(m) := \sum_{c=0}^{p-1} \left(\sum_{x=0}^{p-1} H\bigl(x, (ax^2 + bx + c)\bmod p\bigr)\right) e^{-2\pi i m c / p} = \bigl[\mathcal{F}_{2\mathrm{D}}(\widetilde{H}_a)\bigr]\bigl((-bm)\bmod p,\, m\bigr).
$$
同理，对水平剪切场 $\widetilde{H}_a^{\mathrm{H}}(x', y) = H((x' + ay^2)\bmod p, y)$，有：
$$
\widehat{S}_{a,b}^{\mathrm{H}}(m) = \bigl[\mathcal{F}_{2\mathrm{D}}(\widetilde{H}_a^{\mathrm{H}})\bigr]\bigl(m,\, (-bm)\bmod p\bigr).
$$
记该通道归一化投影能量占比为：
$$
\rho_{a,b} := \frac{\sum_{c=0}^{p-1} \bigl(\sum_{(x,y)\in L_{a,b,c}} H(x,y)\bigr)^2}{p \sum_{x,y} H(x,y)^2} = \frac{\sum_{m=1}^{p-1} |\widehat{S}_{a,b}(m)|^2}{p^2 \sum_{x,y} H(x,y)^2}.
$$
则每个抛物线参数切片都严格满足 **Parseval 守恒**：
$$
\sum_{m=1}^{p-1} |\widehat{S}_{a,b}(m)|^2 = p \sum_{c=0}^{p-1} \bigl(S_{a,b}(c)\bigr)^2, \qquad \rho_{a,b} \in [0, 1].
$$

**证明**：将 $y = (y' + ax^2)\bmod p$ 代入后，抛物线族 $y \equiv ax^2 + bx + c$ 化为直线族 $y' \equiv bx + c$；对直线族应用二维离散傅里叶切片定理（注意 $e^{-2\pi i [(-bm)x + m y']/p} = e^{-2\pi i m(y' - bx)/p} = e^{-2\pi i m c/p}$），即得切片恒等式。零均值条件保证 $m=0$ 分量为 0，再由一维 DFT Parseval 等式 $\sum_{m=1}^{p-1} |\widehat{S}(m)|^2 = p\sum_{c=0}^{p-1} S(c)^2$ 即证。$\square$

---

### 1.3 定理 1C：有限域随机 $p$-划分方差比 Beta 分布闭式与 Gumbel 校准

设 $H$ 为 $\mathbb{F}_p^2$ 上零均值独立同分布标准正态场 $\mathcal{N}(0,1)$ 经去均值后的高斯随机场（有效自由度 $p^2 - 1$）。对任一固定 $p$-划分（直线或抛物线通道）$\{L_c\}_{c=0}^{p-1}$：
- 投影和 $S(c) = \sum_{(x,y)\in L_c} H(x,y)$ 满足 $\sum_{c=0}^{p-1} S(c) = 0$，其自由度为 $p - 1$；
- 正交补空间（每条线内零均值振荡分量）的自由度为 $(p^2 - 1) - (p - 1) = p(p - 1)$。

由高斯向量在正交子空间分解下的 Cochran 定理，通道能量占比 $\rho$ 精确服从 **Beta 分布**：
$$
\rho \;\sim\; \mathrm{Beta}\!\left(\alpha,\, \beta\right), \qquad \alpha = \frac{p-1}{2},\quad \beta = \frac{p(p-1)}{2}.
$$
由此立得精确一二阶矩与峰均比尺度 $r := (p+1)\rho$ 的理论矩：
$$
\mathbb{E}[\rho] = \frac{\alpha}{\alpha + \beta} = \frac{1}{p+1}, \qquad \mathrm{Var}(\rho) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)} = \frac{2p}{(p+1)^2(p^2+1)},
$$
$$
\mathbb{E}[r] = 1, \qquad \mathrm{Var}(r) = \frac{2p}{p^2+1}.
$$

**Wilson–Hilferty + Gumbel 极值校准**：在白噪声零假设下，单个通道统计量 $X = (p-1)r = \frac{p^2-1}{p}\cdot \frac{\|S\|_2^2}{\|H\|_2^2}$ 渐近近似 $\chi^2_{p-1}$ 分布。经 Wilson–Hilferty 立方根正态化变换：
$$
W_j := \frac{\bigl(r_j\bigr)^{1/3} - \left(1 - \frac{2}{9(p-1)}\right)}{\sqrt{\frac{2}{9(p-1)}}} \;\xrightarrow{d}\; \mathcal{N}(0, 1) \quad (j = 1, \dots, M(p)).
$$
对 $M = M(p) = 2p^2 - p + 1$ 个近似独立的标准化通道取极大值 $W_{\max} = \max_{1\le j \le M} W_j$，由经典 Fisher–Tippett–Gnedenko 极值理论得 Gumbel 位置与尺度参数：
$$
\mu_M = \sqrt{2\ln M} - \frac{\ln\ln M + \ln(4\pi)}{2\sqrt{2\ln M}}, \qquad \beta_M = \frac{1}{\sqrt{2\ln M}},
$$
对应的理论极值均值/标准差与尾概率 $p$-value 为：
$$
\mathbb{E}[W_{\max}] \approx \mu_M + \gamma_{\mathrm{EM}} \beta_M, \qquad \mathrm{Std}(W_{\max}) \approx \frac{\pi}{\sqrt{6}} \beta_M,
$$
$$
p_{\mathrm{Gumbel}}(W_{\max}) = 1 - \exp\!\left(-\exp\!\left(-\frac{W_{\max} - \mu_M}{\beta_M}\right)\right).
$$
（注：由于不同通道存在有限重叠相关，Gumbel 公式在有限 $p$ 下为极值启发式校准，需由 M1 Monte Carlo 系综实测检验精度。）

---

### 1.4 奇素数环面共轭对称相位随机化与 $\mathcal{C}_{\mathrm{AD}}^{(3)}$ 公理化性质

#### 命题 2A（奇素数环面精确保功率谱相位随机化定理）
设 $p$ 为奇素数，$H : \mathbb{F}_p^2 \to \mathbb{R}$ 为实值场，$F = \mathcal{F}_{2\mathrm{D}}(H)$。由于 $p$ 为奇数，非零频率集合 $\mathbb{F}_p^2 \setminus \{(0,0)\}$ **不含任何自共轭非零点**（$(-u, -v) \equiv (u, v) \pmod p \iff u=v=0$），因此恰好可划分为 $(p^2-1)/2$ 个互不相交的共轭对 $\{(u, v), (-u, -v)\}$。

对每一共轭对独立均匀抽取随机相位 $\theta_{u,v} \sim \mathrm{Uniform}[0, 2\pi)$，构造：
$$
F_{\mathrm{surr}}(0,0) = F(0,0), \qquad F_{\mathrm{surr}}(u,v) = |F(u,v)| e^{i\theta_{u,v}}, \qquad F_{\mathrm{surr}}(-u,-v) = \overline{F_{\mathrm{surr}}(u,v)}.
$$
则反变换场 $H_{\mathrm{surr}} = \mathcal{F}_{2\mathrm{D}}^{-1}(F_{\mathrm{surr}})$ 严格为实值场，且满足：
$$
|F_{\mathrm{surr}}(u,v)|^2 \equiv |F(u,v)|^2\quad (\forall u,v\in\mathbb{F}_p^2), \qquad H_{2\mathrm{D}}(H_{\mathrm{surr}}) \equiv H_{2\mathrm{D}}(H).
$$
**推论**：任何仅依赖二维功率谱（如 `ADPC-v2` 中的纯谱熵 $H_{2\mathrm{D}}$ 与谱门控）的泛函在相位随机化对抗攻击下必然**失效或存在盲区**。

#### 命题 2B（二维平稳高斯随机场梯度四阶矩比值恒等式）
设 $H$ 为任意二维各向同性平稳高斯随机场，其梯度分量 $(H_x, H_y)$ 在任意点处独立同分布于 $\mathcal{N}(0, \sigma_g^2)$（$\sigma_g > 0$）。记 $G = |\nabla H|^2 = H_x^2 + H_y^2$，则 $G / \sigma_g^2 \sim \chi^2_2 = \mathrm{Exp}(1/2)$，故：
$$
\mathbb{E}[G] = 2\sigma_g^2, \qquad \mathbb{E}[G^2] = 8\sigma_g^4 \implies \frac{\mathbb{E}[|\nabla H|^4]}{\bigl(\mathbb{E}[|\nabla H|^2]\bigr)^2} = \frac{8\sigma_g^4}{4\sigma_g^4} \equiv 2.
$$
因此，超越基线 2 的高梯度峰度（超额重尾性）严格度量非高斯空间相位相干与激波/边缘集中度。

#### 定义 2C（第三代算术扩散持久复杂度 $\mathcal{C}_{\mathrm{AD}}^{(3)}$ / `ADPC-v3`）
在 v2.0 复杂度骨架上引入两项抗相位随机化因子，构造：
$$
\mathcal{C}_{\mathrm{AD}}^{(3)}(H) = \mathcal{C}_{\mathrm{AD}}^{(2)}(H) \cdot \Phi_{\mathrm{phase}}(H) \cdot \Theta_{\mathrm{topo}}(H),
$$
其中：
- **非饱和跨频带相位相干因子 $\Phi_{\mathrm{phase}}(H)$**：将非零频率划分为三等分互斥径向带（低/中/高频带），通过逆变换重建空间梯度并检验相邻频带相位锁定与非高斯梯度峰度偏差；对常数场及纯单/双频正弦场严格归零；
- **扩散持久拓扑因子 $\Theta_{\mathrm{topo}}(H)$**：衡量结构在空间扩散张量演化过程中的二次加权有效持久寿命，区分长寿命有序斑图与瞬态湮灭的噪声/高频伪随机结构。

由此可证：（i）常数场 $H \equiv c$ 时 $\mathcal{C}_{\mathrm{AD}}^{(3)} = 0$；（ii）单频/双频正弦网格因跨带相干为零（$\Phi_{\mathrm{phase}} = 0$）而严格归零；（iii）该泛函满足周期平移不变性。

---

### 1.5 定理 3A：算术 Radon 正规算子 2D DFT 对角化定理

设 $p$ 为奇素数，$K \subset \{0, 1, \dots, p-1, \infty\}$ 为含 $k = |K|$ 个不同斜率的视角集合。算术 Radon 算子 $\mathcal{R}_K : \mathbb{R}^{p\times p} \to \mathbb{R}^{k\times p}$ 定义为每条离散直线 $L_{s,c} = \{(x,y) \in \mathbb{F}_p^2 : y \equiv sx + c\}$（$s=\infty$ 时为 $x=c$）上的求和投影，其伴随（反投影）算子为 $\mathcal{R}_K^\top$。

**定理**：正规算子（Gram 算子）$\mathcal{R}_K^\top \mathcal{R}_K$ 是二维环面上的块循环卷积算子，精确由二维 DFT 对角化：
$$
\mathcal{R}_K^\top \mathcal{R}_K H = \mathcal{F}_{2\mathrm{D}}^{-1}\!\bigl(M_K \odot \mathcal{F}_{2\mathrm{D}}(H)\bigr),
$$
其中对角乘子 $M_K(u, v)$ 为各视角对偶直线穿过频率点 $(u, v)$ 的重数（归一化算子版本除以 $p$ 后，$M_K(0, 0) = k/p$）：
$$
M_K^{\mathrm{raw}}(u, v) = p \cdot \#\left\{s \in K : (u, v) \perp \mathbf{d}_s\right\} = p \cdot \sum_{s \in K} \mathbf{1}\bigl[u + s v \equiv 0 \pmod p\bigr]
$$
（对 $s = \infty$ 条件改为 $v \equiv 0 \pmod p$）。

**证明**：对任意单个斜率 $s \in \mathbb{F}_p$，反投影后 $(x, y)$ 像素接收所有与其共线像素 $(x', y')$ 的求和，即 $y' - sx' \equiv y - sx \pmod p$。令 $\Delta x = x - x', \Delta y = y - y'$，则核函数为 $g_s(\Delta x, \Delta y) = \mathbf{1}[\Delta y \equiv s\Delta x \pmod p]$。对其作 2D DFT 得：
$$
\widehat{g}_s(u, v) = \sum_{\Delta x=0}^{p-1} e^{-2\pi i (u + sv)\Delta x / p} = p \cdot \mathbf{1}[u + sv \equiv 0 \pmod p].
$$
对 $K$ 中全部视角求和并由 2D 卷积定理即证；在零频率 $(0,0)$ 处每个视角都贡献 $p$，若算子带 $1/p$ 均值归一化则 $M_K(0,0) = k/p$。$\square$

**推论（ADMM 精确频域子问题）**：引入前向差分算子 $\nabla = (D_x, D_y)$，带各向同性/ADTC 加权 TV 正则的最小二乘问题 $\min_H \frac{1}{2}\|\mathcal{R}_K H - Y\|_2^2 + \frac{\rho}{2}\|\nabla H - Z + U\|_2^2$ 的 $H$-子问题具有 $O(p^2 \log p)$ 精确闭式频域解：
$$
\widehat{H}^{(t+1)}(u,v) = \frac{\widehat{\mathcal{R}_K^\top Y}(u,v) + \rho\,\widehat{\nabla^\top(Z^{(t)} - U^{(t)})}(u,v)}{M_K(u,v) + \rho\bigl(|1 - e^{-2\pi i u/p}|^2 + |1 - e^{-2\pi i v/p}|^2\bigr)}.
$$

**固定基线 5-DoF 无塌缩外参参数化**：双零点射影三角测量中，若允许自由优化基线长度 $\|O_2 - O_1\|$，易产生 $O_2 \to O_1$ 的尺度塌缩平庸解。将相机基线固定在球面 $\|O_2 - O_1\| \equiv B_0 = 23.0$ 上，仅用 2 个基线方向切空间坐标 $(\delta\phi, \delta\psi)$ 与 3 个 Rodrigues 旋转向量分量 $\boldsymbol{\omega} = (\omega_x, \omega_y, \omega_z)$ 构成 $\boldsymbol{\theta} \in \mathbb{R}^5$ 参数化，在数学上严格排除基线零塌缩。

---

### 1.6 临界慢化标度指数与二维 Navier–Stokes 耗散恒等式

#### 命题 4A（Swift–Hohenberg 线性化临界慢化与超临界振幅标度）
考虑二维周期环面上的 Swift–Hohenberg 方程：
$$
\partial_t \psi = \bigl[r - (1 + \Delta)^2\bigr]\psi - \psi^3.
$$
- **亚临界区（$r < 0$）**：临界波数环 $|\mathbf{k}| = 1$ 处线性算子特征值为 $\lambda(\mathbf{k}) = r - (1 - |\mathbf{k}|^2)^2$，主模态最慢衰减率为 $|\lambda_{\max}| = |r|^1$，故特征弛豫时间满足 $\tau_{\mathrm{rel}} = |r|^{-\gamma_{\mathrm{SH}}}$，理论指数 **$\gamma_{\mathrm{SH}} = 1$**。
- **超临界区（$r > 0$，单模态 + 严格 1/2 去混叠截断）**：设 $\psi \approx A \cos(x)$，代入 $\cos^3(x) = \frac{3}{4}\cos(x) + \frac{1}{4}\cos(3x)$，三次谐波被截断后平衡方程为 $r A - \frac{3}{4} A^3 = 0$，故 $A = \sqrt{4r/3}$，均方根振幅精确满足 $A_{\mathrm{rms}} = A/\sqrt{2} = \sqrt{2r/3} \propto r^{\beta}$，理论指数 **$\beta = 1/2$**。

#### 定理 4B（2D 不可压 Navier–Stokes 能量-拟涡能耗散恒等式）
在二维周期环面 $\mathbb{T}^2 = [0, 2\pi)^2$ 上，不可压涡量方程 $\partial_t \omega + \mathbf{u}\cdot\nabla\omega = \nu \Delta \omega$（其中 $\Delta\psi = -\omega,\ \mathbf{u} = (\partial_y\psi, -\partial_x\psi),\ \nabla\cdot\mathbf{u} = 0$）满足：
$$
E(t) = \frac{1}{2}\langle |\mathbf{u}|^2 \rangle, \qquad Z(t) = \frac{1}{2}\langle \omega^2 \rangle, \qquad \frac{dE}{dt} = -2\nu Z(t).
$$
**证明**：以流函数 $\psi$ 乘以涡量方程并在周期域上分部积分：
- 左端时间项：$\langle \psi \partial_t \omega \rangle = -\langle \psi \Delta \partial_t \psi \rangle = \langle \nabla\psi \cdot \partial_t \nabla\psi \rangle = \frac{1}{2}\frac{d}{dt}\langle |\mathbf{u}|^2 \rangle = \frac{dE}{dt}$；
- 对流项：$\langle \psi (\mathbf{u}\cdot\nabla\omega) \rangle = -\langle \omega (\mathbf{u}\cdot\nabla\psi) \rangle = 0$（因为 $\mathbf{u} \perp \nabla\psi$）；
- 粘性项：$\nu \langle \psi \Delta \omega \rangle = \nu \langle (\Delta\psi) \omega \rangle = -\nu \langle \omega^2 \rangle = -2\nu Z(t)$。
即证。$\square$

---

## 二、实证算法与数值发现

本节全部数值均直接取自 M1–M4 实测 JSON 文件及 [`benchmark_v3_summary.json`](benchmark_v3_summary.json)，未作任何人工插值或修饰。

### 2.1 问题 1（M1）：7 尺度素数塔与抛物线算术 Radon 谱

数据源：[`number_theory_v3_results.json`](number_theory_v3_results.json)（199,246 B，耗时 `17.60 s`）。抛物线总通道数公式 $M(p)=2p^2-p+1$；白噪声 Monte Carlo 系综在 $p\le 71$ 取 $N_{\mathrm{mc}}=30$，$p\in\{101,131\}$ 取 $N_{\mathrm{mc}}=20$。

| $p$ | 通道数 $M(p)$ | 理论 $\mathbb{E}[W_{\max}]\pm\mathrm{Std}$ | 经验均值 $\pm$ 标准差 | $|\Delta\mu|$ | $|\Delta\sigma|$ | Ulam 线谱峰均比 | Ulam $W_{\max}$ ($-\log_{10} p_G$) | Legendre 线谱峰均比 | Legendre $(p+1)\rho_{\max}$ | Legendre $W_{\max}$ ($-\log_{10} p_G$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 232 | `2.8352 ± 0.3886` | `2.6040 ± 0.2604` | `0.2312` | `0.1282` | `2.1363` | `2.9106` (`0.4504`) | `1.090909` | `12.0000` | `8.7988` (`8.7989`) |
| 23 | 1,036 | `3.2817 ± 0.3442` | `3.1390 ± 0.3401` | `0.1428` | `0.0040` | `3.5123` | `5.2752` (`3.4769`) | `1.043478` | `24.0000` | `18.8510` (`25.4475`) |
| 37 | 2,702 | `3.5422 ± 0.3226` | `3.4973 ± 0.3321` | `0.0449` | `0.0095` | `5.0956` | `9.2530` (`10.1101`) | `1.027027` | `38.0000` | `30.1416` (`46.1739`) |
| 53 | 5,566 | `3.7281 ± 0.3088` | `3.6102 ± 0.2181` | `0.1179` | `0.0907` | `6.4691` | `13.2712` (`17.4637`) | `1.018868` | `54.0000` | `42.5876` (`70.3416`) |
| 71 | 10,012 | `3.8732 ± 0.2988` | `3.8848 ± 0.4238` | `0.0116` | `0.1250` | `7.5902` | `17.1879` (`25.0704`) | `1.014085` | `72.0000` | `56.1438` (`97.6874`) |
| 101 | 20,302 | `4.0418 ± 0.2880` | `3.9255 ± 0.2775` | `0.1163` | `0.0105` | `9.4947` | `23.7533` (`38.3785`) | `1.009901` | `102.0000` | `77.9490` (`143.2088`) |
| 131 | 34,192 | `4.1621 ± 0.2807` | `4.0855 ± 0.2484` | `0.0766` | `0.0323` | `11.6907` | `30.7486` (`53.0107`) | `1.007634` | `132.0000` | `99.0050` (`188.4634`) |

**伪随机零假设带实测（`pi_digits` / `sha256_prng` / `mobius_mu`）**：

| $p$ | $\pi$ 十进制：$W_{\max}$ ($p_G$) | SHA-256 PRNG：$W_{\max}$ ($p_G$) | Möbius $\mu$：$W_{\max}$ ($p_G$) |
|---:|---:|---:|---:|
| 11 | `2.5917` (`0.7147`) | `2.4029` (`0.9035`) | `3.1491` (`0.1807`) |
| 23 | `2.8840` (`0.9156`) | `3.4982` (`0.2217`) | `2.9632` (`0.8412`) |
| 37 | `4.2499` (`0.0331`) | `3.4976` (`0.4886`) | `4.2817` (`0.0293`) |
| 53 | `3.6257` (`0.5764`) | `3.5435` (`0.7014`) | `3.2522` (`0.9826`) |
| 71 | `4.1047` (`0.1877`) | `3.5324` (`0.9114`) | `4.0001` (`0.2779`) |
| 101 | `3.5755` (`0.9887`) | `3.5005` (`0.9981`) | `3.9640` (`0.5479`) |
| 131 | `4.1218` (`0.4909`) | `3.9186` (`0.8189`) | `4.1061` (`0.5158`) |

- **核心发现**：
  - `D1`：FFT 抛物线谱与直接像素采样最大绝对偏差 **`1.388e-16`**（`< 1e-12`），全切片 Parseval 残差最大值 **`4.441e-16`**（`< 1e-12`）。
  - `D4`：`legendre_parabola_field` 完美揭示线性 Radon 盲区——在 $p=23$ 处线性峰均比精准等于 `(p+1)/p = 1.043478260870`（误差 `2.22e-16`），而抛物线切片在 $y \equiv x^2 + c$ 处瞬间锁定 **`(p+1)ρ_max = 24.0000`**（$\rho_{\max}=1.0$）、**$W_{\max} = 18.8510$**（$-\log_{10} p_G = 25.4475$），并在 $p=131$ 处飙升至 $W_{\max}=99.0050$（$-\log_{10} p_G = 188.4634$）。
  - `D5`：全 7 尺度上三类伪随机场最小 $p_{\mathrm{Gumbel}} = 0.029252$（`mobius_mu@p=37`），远大于 $0.01$；在 $p=131$ 处与 Ulam 螺旋分离度高达 $\Delta W_{\max} = 30.7486 - 4.1218 = 26.6268$。

| 断言 ID | 状态 | 核心判据与实测摘要 |
|---|---|---|
| `D1_parabolic_fft_equivalence` | **PASS** | 最大偏差 `1.388e-16 < 1e-12`，Parseval 最大残差 `4.441e-16 < 1e-12` |
| `D2_gumbel_calibration_accuracy` | **PASS** | $p\ge 23$ 全部满足 $|\Delta\mu|<0.35$、$|\Delta\sigma|<0.15$ |
| `D3_ulam_gumbel_significance` | **PASS** | $p=131$: $W_{\max}=30.7486$，$-\log_{10}p_G=53.0107$；线谱峰均比严格递增 |
| `D4_weil_parabola_stealth_breakthrough` | **PASS** | 线性盲区精准贴合 $(p+1)/p$，抛物线通道 $\rho_{\max}=1.0$ 彻底击破 |
| `D5_pseudorandom_null_band` | **PASS** | 最小 $p_G=0.029252>0.01$，$p=131$ 处 $\Delta W_{\max}=26.6268$ |

---

### 2.2 问题 2（M2）：相位随机化对抗代理与 $\mathcal{C}_{\mathrm{AD}}^{(3)}$

数据源：[`complexity_v3_results.json`](complexity_v3_results.json)（161,424 B，耗时 `6.03 s`）。除零方差 `constant_field` 外，对其余 11 类非平凡对象各生成 10 个等功率谱相位代理场（共 **110 个代理场**），2D 功率谱相对 $L_2$ 误差最大值 **`9.100e-16`**，$|H_{2\mathrm{D}}(H) - H_{2\mathrm{D}}(H_{\mathrm{surr}})|$ 最大值 **`3.331e-16`**。

| 对象 | $\mathcal{C}_{\mathrm{AD}}^{(2)}$ | $\Phi_{\mathrm{phase}}$ | $\Theta_{\mathrm{topo}}$ | $\mathcal{C}_{\mathrm{AD}}^{(3)}$ | 代理比值 $R_{\mathrm{surr}}$ | 分离 $Z_{\mathrm{surr}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `constant_field` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | — | — |
| `single_sine_wave` | `0.001334` | `0.000000` | `0.005327` | `0.000000` | — | `0.00` |
| `dual_sine_grid` | `0.018245` | `0.000000` | `0.445236` | `0.000000` | — | `0.00` |
| `random_white_noise` | `0.015926` | `0.016329` | `0.073350` | `0.000019` | `0.21x` | `-1.27` |
| `pi_digits` | `0.016651` | `0.000000` | `0.062992` | `0.000000` | `0.00x` | `-1.61` |
| `sha256_prng` | `0.022723` | `0.080114` | `0.072545` | `0.000132` | `2.00x` | `+1.82` |
| `mobius_mu` | `0.020372` | `0.046090` | `0.078923` | `0.000074` | `0.89x` | `-0.14` |
| `rule30_ca` | `0.076043` | `0.114389` | `0.100554` | `0.000875` | `2.96x` | `+3.26` |
| `rule110_ca` | `0.134862` | `0.285106` | `0.122878` | `0.004725` | `7.05x` | `+16.02` |
| `ulam_prime_spiral` | `0.084975` | `0.492045` | `0.061004` | `0.002551` | `11.48x` | `+19.43` |
| `structured_scene` | `0.077068` | `0.694101` | `0.099144` | `0.005303` | `13.97x` | `+21.33` |
| `shock_vortex_field` | `0.133640` | `0.946195` | `0.086926` | `0.010992` | `5.45x` | `+5.10` |

| 断言 ID | 状态 | 核心判据与实测摘要 |
|---|---|---|
| `E1_surrogate_spectrum_invariance` | **PASS** | 110 个代理场功率谱误差 max=`9.100e-16`，$|ΔH_{2D}|$ max=`3.331e-16` |
| `E2_trivial_and_sine_eliminated` | **PASS** | 常数、单频与双频正弦场 $\mathcal{C}_{\mathrm{AD}}^{(3)}$ 全部精准为 `0.000e+00` |
| `E3_noise_and_prng_suppressed` | **PASS** | 白噪声 `0.000019`、SHA-256 `0.000132` 均远低于阈值 `0.001181` |
| `E4_surrogate_adversarial_separation` | **PASS** | `structured_scene` $R=13.97\times, Z=+21.33$；`shock_vortex_field` $R=5.45\times, Z=+5.10$ |
| `E5_complexity_ordering_preserved` | **PASS** | `rule110_ca (0.004725) > rule30_ca (0.000875) > random_white_noise (0.000019) > single_sine_wave (0.000000)` |

---

### 2.3 问题 3（M3）：含噪离散断层相变与鲁棒几何自校准

数据源：[`inverse_v3_results.json`](inverse_v3_results.json)（210,707 B，耗时 `8.23 s`）。

1. **Radon Gram 2D DFT 对角化验证（`F1`）**：在 27 个工况（4 场 × 6 视角 + 3 随机复现场）下，`max|R_K^T R_K H - F^-1(M_K F(H))| = 3.553e-14 < 1e-12`，且所有工况均满足 $M_K(0,0) = k/p$。
2. **18 工况含噪断层相变增益（`F2`：`admm_tv_adtc` 相对 `pocs_adtc` 与 `min_norm`）**：

| 场景 | $K$ | $\sigma$ | $\Delta\mathrm{PSNR}$ vs `pocs` (dB) | $\Delta\mathrm{PSNR}$ vs `min_norm` (dB) | $\Delta\mathrm{SSIM}$ vs `pocs` | $\Delta\mathrm{SSIM}$ vs `min_norm` |
|---|---:|---:|---:|---:|---:|---:|
| `shock_vortex_field` | 8 | 2.0 | `+3.19` | `+2.70` | `+0.0182` | `+0.0144` |
| `shock_vortex_field` | 8 | 5.0 | `+7.01` | `+5.77` | `+0.1402` | `+0.1011` |
| `shock_vortex_field` | 8 | 10.0 | `+9.45` | `+8.00` | `+0.3886` | `+0.3078` |
| `shock_vortex_field` | 12 | 2.0 | `+3.92` | `+3.30` | `+0.0266` | `+0.0207` |
| `shock_vortex_field` | 12 | 5.0 | `+7.06` | `+5.34` | `+0.2102` | `+0.1357` |
| `shock_vortex_field` | 12 | 10.0 | `+8.71` | `+7.85` | `+0.3747` | `+0.3257` |
| `shock_vortex_field` | 24 | 2.0 | `+5.00` | `+5.00` | `+0.0503` | `+0.0503` |
| `shock_vortex_field` | 24 | 5.0 | `+7.31` | `+7.31` | `+0.2487` | `+0.2487` |
| `shock_vortex_field` | 24 | 10.0 | `+8.71` | `+8.71` | `+0.4094` | `+0.4094` |
| `structured_scene` | 8 | 2.0 | `+1.06` | `+0.90` | `+0.0132` | `+0.0109` |
| `structured_scene` | 8 | 5.0 | `+4.33` | `+3.85` | `+0.1616` | `+0.1394` |
| `structured_scene` | 8 | 10.0 | `+8.45` | `+7.38` | `+0.3786` | `+0.3317` |
| `structured_scene` | 12 | 2.0 | `+1.48` | `+1.49` | `+0.0200` | `+0.0227` |
| `structured_scene` | 12 | 5.0 | `+6.13` | `+5.25` | `+0.2373` | `+0.1879` |
| `structured_scene` | 12 | 10.0 | `+8.82` | `+8.02` | `+0.3798` | `+0.3478` |
| `structured_scene` | 24 | 2.0 | `+4.26` | `+4.26` | `+0.0895` | `+0.0895` |
| `structured_scene` | 24 | 5.0 | `+6.11` | `+6.11` | `+0.2752` | `+0.2752` |
| `structured_scene` | 24 | 10.0 | `+8.99` | `+8.99` | `+0.2679` | `+0.2679` |

3. **多视角 Huber-IRLS 鲁棒三角测量（`F3`）**：$N_{\mathrm{cam}}=6,\ \sigma_{\mathrm{pix}}=0.3$，每点混入 1 个 15.0 px 离群视角时，普通 L2 交会平均欧氏误差 **`2.3145`** 降至 Huber-IRLS **`0.3367`**（降幅 **`85.45%`**）；无外点纯噪声下仅相差 `-0.62%`（`0.1514` vs `0.1524`）。
4. **5-DoF 无塌缩双零点外参自校准（`F4`）**：120 个 3D 点含 12 个 15.0 px 外点、像点噪声 $\sigma_{\mathrm{pix}}=0.15$、初值基线方向偏转 `4.0°` 与旋转扰动 `[0.05, -0.06, 0.05]` rad，经 9 次 Levenberg–Marquardt 迭代（Huber 代价 `42.0545 -> 8.8314`）：
   - 内点 3D RMSE：**`7.6954 -> 0.7930`**（降幅 **`89.70%`**）；
   - 全点中位对极残差：**`1.5380 -> 0.0711`**（降幅 **`95.38%`**）；
   - 基线方向误差：`4.000° -> 0.362°`；旋转误差：`5.313° -> 0.371°`；
   - 基线长度恒定：**`23.000000000000`**（严格无塌缩）。

| 断言 ID | 状态 | 核心判据与实测摘要 |
|---|---|---|
| `F1_radon_gram_fft_identity` | **PASS** | 27 工况最大误差 `3.553e-14 < 1e-12`，$M_K(0,0)=k/p$ 全成立 |
| `F2_noisy_tomography_phase_gain` | **PASS** | 18/18 工况全胜；$\sigma\ge 5$ 最小 PSNR 增益 `3.85 dB`、最小 SSIM 增益 `0.1011` |
| `F3_multi_view_robust_triangulation` | **PASS** | 6 视角+1 外点误差 `2.3145 -> 0.3367`（降幅 `85.45% >= 70%`） |
| `F4_noisy_extrinsic_self_calibration` | **PASS** | 内点 RMSE 降幅 `89.70%`，中位对极残差降幅 `95.38%`，基线恒为 `23.0` |

---

### 2.4 问题 4（M4）：临界慢化预警、反应扩散相图与 2D 湍流级联

数据源：[`pde_ews_v3_results.json`](pde_ews_v3_results.json)（233,424 B，耗时 `9.51 s`）。

1. **4A Swift–Hohenberg 临界慢化与慢坡 EWS（`G1`, `G2`）**：
   - 静态扫描：亚临界弛豫标度指数 **$\gamma_{\mathrm{SH}} = 0.997040$**（理论 `1.0`, $R^2 = 0.999999$）；超临界振幅标度指数 **$\beta = 0.499999$**（理论 `0.5`, $R^2 = 1.000000$）。
   - 慢坡穿越（601 帧，预警窗 322 帧）：Kendall **$\tau(\mathrm{Var}) = 0.7526$**（$p = 2.81 \times 10^{-90}$），**$\tau(\mathrm{AC}(1)) = 0.8029$**（$p = 1.71 \times 10^{-102}$），频谱红化 $\tau = 0.6370$（$p = 3.31 \times 10^{-65}$），`SL2_PM` $\tau = 0.3884$（$p = 2.51 \times 10^{-25}$）。
2. **4B Gray–Scott 12 点 4 相态自动分类（`G3`）**：$M=53$ 素数环面，全部 12 组有限，无泄漏确定性规则准确分类 **12/12（100.0%）**：

| 序号 | $(F, k)$ | 期望相态 | 预测相态 | 判别依据摘要 |
|---:|---|---|---|---|
| 0 | `(0.014, 0.060)` | `extinction` | `extinction` | $\mathrm{Var}(v) < 10^{-5}$ |
| 1 | `(0.020, 0.065)` | `extinction` | `extinction` | $\mathrm{Var}(v) < 10^{-5}$ |
| 2 | `(0.050, 0.070)` | `extinction` | `extinction` | $\mathrm{Var}(v) < 10^{-5}$ |
| 3 | `(0.026, 0.061)` | `spots` | `spots` | $n_{\mathrm{islands}} = 10 \ge 6$ |
| 4 | `(0.030, 0.062)` | `spots` | `spots` | $n_{\mathrm{islands}} = 10 \ge 6$ |
| 5 | `(0.034, 0.063)` | `spots` | `spots` | $n_{\mathrm{islands}} = 8 \ge 6$ |
| 6 | `(0.038, 0.061)` | `stripes` | `stripes` | $n_{\mathrm{islands}}=1 \le 5,\ \text{occ}=0.441 < 0.5$ |
| 7 | `(0.042, 0.062)` | `stripes` | `stripes` | $n_{\mathrm{islands}}=1 \le 5,\ \text{occ}=0.323 < 0.5$ |
| 8 | `(0.046, 0.063)` | `stripes` | `stripes` | $n_{\mathrm{islands}}=1 \le 5,\ \text{occ}=0.192 < 0.5$ |
| 9 | `(0.030, 0.055)` | `labyrinth` | `labyrinth` | $n_{\mathrm{islands}}=1 \le 5,\ \text{occ}=0.789 \ge 0.5$ |
| 10 | `(0.037, 0.058)` | `labyrinth` | `labyrinth` | $n_{\mathrm{islands}}=1 \le 5,\ \text{occ}=0.667 \ge 0.5$ |
| 11 | `(0.052, 0.060)` | `labyrinth` | `labyrinth` | $n_{\mathrm{islands}}=1 \le 5,\ \text{occ}=0.980 \ge 0.5$ |

3. **4C 2D 不可压 Navier–Stokes 衰减湍流（`G4`, `G5`）**：$N=67,\ \nu=3\times 10^{-4},\ \Delta t=0.004$, 1000 步至 $t_{\mathrm{end}}=4.0$：
   - 动能 $E: 0.8127 \to 0.7731$，拟涡能 $Z: 18.0000 \to 14.3851$，能量-拟涡能耗散平衡平均相对残差 **`1.070e-03`**（最大 `2.397e-03`）；
   - 末段（$t \ge 3.2$，21 帧时间平均）惯性区 $k\in[6,18]$ 能谱斜率 **$\alpha_{\mathrm{NS}} = -2.5392$**（$R^2 = 0.9656$，位于 Kraichnan 正级联区间 `[-3.9, -2.3]`；末帧瞬时参考斜率 `-2.1889`）；
   - 间歇性涡丝拉伸：$\mathrm{Kurt}(|\nabla\omega|)$ 初值 `2.8799`，峰值 **`5.4178`**（$t=0.4$，提升 **`1.8812x`**）；高斯曲率平均绝对值 `mean_abs_K` 增长 **`12.67x`**（`0.0611 -> 0.7748`）。

| 断言 ID | 状态 | 核心判据与实测摘要 |
|---|---|---|
| `G1_sh_critical_slowing_down` | **PASS** | $\gamma_{\mathrm{SH}}=0.997040\ (R^2=0.999999)$, $\beta=0.499999\ (R^2=1.000000)$ |
| `G2_sh_ews_detection` | **PASS** | $\tau(\mathrm{Var})=0.7526\ (p=2.81\times 10^{-90})$, $\tau(\mathrm{AC1})=0.8029\ (p=1.71\times 10^{-102})$ |
| `G3_gray_scott_phase_classification` | **PASS** | 12/12 有限且 4 类相态分类一致率 **100%** |
| `G4_ns2d_cascade_and_conservation` | **PASS** | 耗散平衡平均残差 `1.070e-03 < 0.03`，$\alpha_{\mathrm{NS}}=-2.5392$ |
| `G5_ns2d_intermittency_curvature` | **PASS** | $\max_t\mathrm{Kurt}(|\nabla\omega|)=5.4178 > 5.0$，相对初态提升 `1.8812x >= 1.8x` |

---

### 2.5 总回归验证与基线完整性汇总

数据来源：[`benchmark_v3_summary.json`](benchmark_v3_summary.json)（总运行耗时 `12.45 s`）。

| 验证维度 | 结果 | 说明 |
|---|---|---|
| v3.0 全量断言（`D1..G5`） | **19 / 19 PASS** | 覆盖 M1（5 项）、M2（5 项）、M3（4 项）、M4（5 项） |
| v1.0 隔离回归（`run_benchmarks.py`） | **6 / 6 PASS** | 在 `tempfile.TemporaryDirectory` 中独立执行，退出码 `0` |
| v2.0 隔离回归（`complexity` + `inverse_pde`） | **12 / 12 PASS**（7/7 + 5/5） | 在独立临时目录中执行，退出码 `0` |
| 13 个受保护基线文件 SHA-256 校验 | **13 / 13 零篡改** | v1.0（6 文件）+ v2.0（7 文件）与基线哈希逐字节完全一致 |
| JSON 严格性校验 | **零 NaN / Infinity** | 全部序列化均启用 `allow_nan=False` |

---

## 三、不可越过理论极限声明

为保持严格科学诚实，以下边界明确划定本工具与 v3.0 实证**不能证明、不能宣称、亦未解决**的数学与物理问题：

1. **不构成黎曼猜想、Möbius/Sarnak 随机性猜想或 $\pi$ 正规性的无穷证明**：在有限素数塔（$p \le 131$）上观测到 $\mu(n)$ 与 $\pi$ 十进制展开落在 Gumbel 校准零假设带内（最小 $p_{\mathrm{Gumbel}} = 0.029252$），仅属于有限样本尺度下的未检出偏差事实，**绝不**构成对黎曼猜想、Möbius 随机性猜想（Sarnak 猜想）或 $\pi$ 正规性的数学证明。
2. **不构成 SHA-256 密码学不可逆性证明或密码分析攻击**：`sha256_prng` 在直线与抛物线算术 Radon 谱及 $\mathcal{C}_{\mathrm{AD}}^{(3)}$ 上与真随机白噪声不可区分，既不能证明 SHA-256 的抗碰撞/单向性密码学安全假设，也不代表对其存在任何密码分析突破。
3. **$\mathcal{C}_{\mathrm{AD}}^{(3)}$（ADPC-v3）不等价于不可计算的 Kolmogorov 复杂度**：尽管 `ADPC-v3` 修复了纯正弦波与等功率谱相位随机化代理两类对抗反例，它仍是多项式时间可计算的有效复杂度代理测度。受图灵–Chaitin 不可计算性定理限制，任何可计算泛函都无法判定高计算深度下的密码学伪随机序列，也无法给出真实的 Kolmogorov 复杂度 $K(x)$。
4. **不涉及三维 Navier–Stokes 全局正则性与光滑解存在性**：问题 4 仅研究二维周期环面上的不可压 Navier–Stokes 衰减湍流；二维涡量方程缺乏涡旋拉伸项 $(\boldsymbol{\omega}\cdot\nabla)\mathbf{u} \equiv \mathbf{0}$，其全局光滑解的存在唯一性早已是经典已知定理，与千禧年未解难题“三维 Navier–Stokes 方程光滑解存在性与正则性”没有任何数学蕴含关系。
5. **逆问题幽灵维数下界与 EWS 条件依赖性**：欠定算术 Radon 重建的零空间（幽灵模式）维数下界 $(p-1)(p+1-k)$ 在数学上不可消除，`admm_tv_adtc` 仅在目标场满足分段平滑或方向相干先验时产生 PSNR/SSIM 增益；临界慢化早期预警（EWS）依赖准静态慢坡与弱加性涨落假设，剧烈瞬态外激或无前兆突变分岔可导致预警指标失灵。
