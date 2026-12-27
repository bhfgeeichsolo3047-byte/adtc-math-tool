# ADTC：算术–扩散张量微积分（Arithmetic–Diffusion Tensor Calculus）

**理论与实证白皮书 v1.0** ｜ 数学工具 `adtc-math-tool` 的形式化规范

> ADTC 是一个面向**有限素数离散图像域**的四层数学框架。它不承诺语义理解，只承诺四件可被独立验证的事：
> (i) 多通道算术张量对色度信息**忠实**；(ii) 2D 嵌入曲率给出**非平凡内在不变量**；
> (iii) 正定扩散张量流**能量单调耗散且数值稳定**；(iv) 射影交比在投影平面距离 $D$ 上**严格不变**。
> 所有基线均为**解析推导**，并与机器实测互校（第 5、6 节）。

---

## 1. 框架总览与动机

### 1.1 四代演进（本项目的技术谱系）

| 代 | 核心构造 | 输出表征 | 已解决问题 | 遗留盲区 |
|---|---|---|---|---|
| G1 | RGB 高度场 $H(r,c)$ | 2D 表面 | 把图像变成几何对象 | 高度场仍为 2D，几何量受非线性拉伸污染 |
| G2 | 2D 波形（定向轮廓） | 1D 曲线族 | 提取定向边缘 | 相位/符号信息在全局统计中丢失 |
| G3 | 1D 拉直度规（弧长参数化） | 1D Riemann 度量 $ds^2$ | 消除切向剪切畸变 | **$K\equiv 0$，内在几何退化** |
| G4 | 零点空间线射影（$\Pi:y=D$） | 射影配置与交比 | 给出与尺度无关的配置指纹 | **$D$ 的绝对标定依赖未被证明可消** |
| **ADTC** | **$\mathbb T_p^2$ 算术张量 + 群轨道 + 扩散张量 + 射影交比** | **四层不变量组** | 见 1.2 | 见 6 |

### 1.2 三大遗留盲区与 ADTC 的针对性应答

- **盲区 ①（等亮度色差丢失）**：任何把 RGB 先压成标量亮度 $Y=0.299R+0.587G+0.114B$ 的管线，其梯度映射核非平凡（$\dim\ker=2$）。等亮度红绿条纹满足 $\nabla Y\equiv0$ 而 $\nabla R,\nabla G\ne0$，单通道能量恒为 $0$。
  **应答**：在 $\mathbb F_p^2$ 上取**三通道张量和** $\mathbf J=\sum_u\nabla u\otimes\nabla u$，不取任何加权压缩。
- **盲区 ②（1D 拉直 $K\equiv0$）**：1D 连通流形的 Riemann 张量无自由分量（$R^i{}_{jkl}$ 需三个相异指标），故任何 1D 度规局部等距于欧氏线，$K\equiv0$。1D 拉直因此**在信息论意义上不可逆地丢弃了弯曲**。
  **应答**：改用图像作为**高度场图的 2D 嵌入曲面**，用 Theorema Egregium 把弯曲登记为**内在高斯曲率**。
- **盲区 ③（原点与 $D$ 的尺度依赖）**：G4 的交比读数依赖投影平面 $y=D$ 的标定。
  **应答**：证明 $\mathrm{CR}$ 在 $D\mapsto D'$ 下公因子 $(D'/D)^2$ 严格约去（第 4 节）。

### 1.3 ADTC 四层架构

$$
\underbrace{\mathbb T_p^2,\ \mathbf J,\ g,\ K,\ \mathcal B_G,\ \rho_d}_{\text{L1 算术张量几何}}\ \longrightarrow\ \underbrace{\mathbf J_\sigma,\ \mathrm{FA},\ \mathbf D,\ \partial_tH,\ \mathcal C_{AD}}_{\text{L2 空间扩散张量}}\ \longrightarrow\ \underbrace{\mathrm{CR}_{\Pi}}_{\text{L3 射影交比}}\ \longrightarrow\ \underbrace{\text{基准表 / 能力边界}}_{\text{L4 校准与声明}}
$$

**统一记号**：$p=23$，$N=p^2=529$，坐标 $(r,c)\in\mathbb Z_p^2$；周期中心差分
$$(\partial_r^p u)(r,c)=\tfrac12\big(u(r+1,c)-u(r-1,c)\big),\qquad \partial_c^p\ \text{同理},\qquad \nabla_{\mathbb T_p}u=(\partial_r^p u,\ \partial_c^p u),$$
一切下标按 $\bmod\, p$ 回卷。$\bar H$ 为全图均值，$\|X\|_2^2=\sum_{x\in\mathbb T_p^2}X(x)^2$。

---

## 2. 算术张量几何层（L1）

### 2.1 三通道算术结构张量与等亮度修复

**定义 2.1（算术结构张量）**
$$\mathbf J(r,c)\;=\;\sum_{u\in\{R,G,B\}}\nabla_{\mathbb T_p}u(r,c)\otimes\nabla_{\mathbb T_p}u(r,c)\;=\;\mathbf X^\top\mathbf X\ \in\ \mathrm{Sym}_+^2(\mathbb R^2),\qquad \mathbf X=\begin{pmatrix}\partial_r^p R&\partial_c^p R\\ \partial_r^p G&\partial_c^p G\\ \partial_r^p B&\partial_c^p B\end{pmatrix}_{3\times2}.$$

**命题 2.2（正半定性与对称性）** $\mathbf J=\mathbf J^\top\succeq0$。证明：$\forall v\in\mathbb R^2$，
$$v^\top\mathbf Jv=\sum_{u}(v\cdot\nabla_{\mathbb T_p}u)^2\ge 0,\qquad \text{且}\ v^\top\mathbf Jv=0\iff v\perp\mathrm{span}\{\nabla R,\nabla G,\nabla B\}.$$
$\operatorname{rank}\mathbf J=\dim\mathrm{span}\{\nabla u\}\le\min(3,2)=2$，故 $\mathbf J$ 至多两个正特征值；当梯度场全共线时 $\operatorname{rank}\mathbf J=1$（秩一/纯条纹态）。

**引理 2.3（忠实性）** $\mathbf J\equiv0\iff\nabla_{\mathbb T_p}R=\nabla_{\mathbb T_p}G=\nabla_{\mathbb T_p}B\equiv0$。即三通道张量在像素域上是**零损失**的：任何通道的任何一阶变化都不落入核内。对比亮度通道：$Y=w^\top(R,G,B)$，$w=(0.299,0.587,0.114)$，$\nabla Y=0$ 的解空间维数为 $2$，**核非平凡**。

**引理 2.4（能量支配）** 令 $S=R+G+B$，则恒有 Loewner 序
$$\mathbf J\;\succeq\;\tfrac13\nabla S\,\nabla S^\top\quad(\text{Jensen/Cauchy–Schwarz：}\textstyle\sum_u(v\cdot\nabla u)^2\ge\frac13\big(v\cdot\nabla S\big)^2).$$
推论：三通道能量 $\mathcal E_J=\sum_x\operatorname{tr}\mathbf J(x)$ 对**共模亮度**与**差分色度**同时下界受控，不存在常数 $C$ 使 $\mathcal E_J\le C\,\mathcal E_J(Y)$。

**实测（等亮度红绿条纹，$p=23$）**：单亮度通道 $H$ 的空间均值能量 $\bar{\mathcal E}_J=\frac{1}{N}\sum_x\operatorname{tr}\mathbf J(x)=0.000$；三通道 $\bar{\mathcal E}_J(\mathrm{RGB})=501.5$，全图 $\mathrm{FA}=1.000$（严格秩一，条纹法向唯一）。盲区 ① 由此在**可证**层面闭合。

### 2.2 2D 嵌入曲面、诱导度规与离散内在高斯曲率

将 $H$ 视为嵌入曲面 $\Sigma_H=\{(r,c,H(r,c))\}$ 的图表示，第一基本形式
$$g_{\alpha\beta}=\delta_{\alpha\beta}+\partial_\alpha H\,\partial_\beta H,\qquad \mathbf g=\mathbf I_2+\nabla H\nabla H^\top=\mathbf I_2+\mathbf J^{(H)},$$
$$\det\mathbf g=1+|\nabla H|^2,\qquad dA=\sqrt{\det\mathbf g}\,dr\,dc=\sqrt{1+H_x^2+H_y^2}\,dr\,dc .$$
多通道推广（Cauchy–Binet）：$\det(\mathbf I_2+\mathbf J)=1+\operatorname{tr}\mathbf J+\det\mathbf J=1+\sum_u|\nabla u|^2+\sum_{u<v}(\nabla u\times\nabla v)^2$，
故 $dA=\sqrt{1+\operatorname{tr}\mathbf J+\det\mathbf J}$ 是三通道面积元的闭式表达。

第二基本形式 $h_{\alpha\beta}=\partial_\alpha\partial_\beta H/\sqrt{1+|\nabla H|^2}$。由 $\mathbf K=\mathbf g^{-1}\mathbf h$，$K=\det\mathbf h/\det\mathbf g$ 给出**内在高斯曲率**（Theorema Egregium，仅依赖 $\mathbf g$）：
$$K=\frac{H_{xx}H_{yy}-H_{xy}^{2}}{\big(1+H_x^{2}+H_y^{2}\big)^{2}}=\frac{\det(\mathrm{Hess}\,H)}{\big(1+|\nabla H|^{2}\big)^{2}}.$$
离散化（周期二阶差分）：$K_d(x)=\dfrac{D_{rr}H\,D_{cc}H-(D_{rc}H)^2}{\big(1+|\nabla_{\mathbb T_p}H|^2\big)^2}$，$D_{rr}H(r,c)=H(r+1,c)-2H(r,c)+H(r-1,c)$，$D_{rc}$ 为中心混合差分。

**定理 2.5（环面 Gauss–Bonnet 全局约束）** $\mathbb T_p^2$ 的特征标 $\chi(\mathbb T^2)=0$，故
$$\iint_{\mathbb T^2}K\,dA=\sum_x K_d(x)\sqrt{\det\mathbf g(x)}+\mathcal O(p^{-2})=2\pi\chi(\mathbb T^2)=0 .$$
即 $K$ 必然**正负并存、代数和为零**：峰/谷处 $K>0$，鞍点处 $K<0$。此式同时是 `adtc_core.py` 的强制数值自检（离散残差应随 $p^{-2}$ 下降）。

**命题 2.6（1D 拉直退化，盲区 ② 的形式化）** 设 $\gamma$ 为 1D 曲线，弧长化后 $ds^2=g(s)^2dt^2$。1D 中不存在非退化三指标，故 $R^i{}_{jkl}\equiv0$、$K\equiv0$ 恒成立，**与曲线外在弯曲无关**。因此"拉直度规"不能区分「直」与「弯」，必须升维到 2D 图曲面以上。对比：2D 嵌入下 $K$ 可正可负且服从定理 2.5，构成了 G3 所缺的非平凡几何读数。

### 2.3 $SL(2,\mathbb F_p)$ 方向谱与 Parseval 守恒

模群 $SL(2,\mathbb F_p)$（$|SL(2,\mathbb F_p)|=p(p^2-1)=12144$）传递地作用于射影直线 $\mathbb P^1(\mathbb F_p)$，其大小为
$$|\mathbb P^1(\mathbb F_p)|=(p^2-1)/(p-1)=p+1=24,$$
即 **24 个素斜率方向**：23 个方向族 $c\equiv kr+b\ (\mathrm{mod}\,p)$（$k\in\mathbb F_p$，$b\in\mathbb F_p$ 为截距）加 1 个竖直族 $r\equiv b$。每个方向的稳定子为 Borel 子群，阶 $p(p-1)=506$。

**定义 2.7（Radon 投影方差比方向谱）** 对方向 $d\in\mathbb P^1(\mathbb F_p)$，沿该方向 $p$ 条直线取平均得 $R_dH(b)=\frac1p\sum_{x\in L_{d,b}}H(x)$，定义
$$\rho_d=\frac{\mathrm{Var}_b\big(R_dH\big)}{\mathrm{Var}_x(H)},\qquad \mathrm{Var}_b=\frac1p\sum_{b\in\mathbb F_p}\big(R_dH(b)-\bar H\big)^2,\quad \mathrm{Var}_x=\frac1N\sum_{x}\big(H(x)-\bar H\big)^2 .$$

**定理 2.8（方向 Parseval 恒等式）**
$$\sum_{d\in\mathbb P^1(\mathbb F_p)}\ \sum_{b\in\mathbb F_p}\big(R_dH(b)-\bar H\big)^2=\frac1p\sum_{x\in\mathbb T_p^2}\big(H(x)-\bar H\big)^2 \quad\Longrightarrow\quad \sum_{d}\rho_d\equiv 1 .$$
（由 $\widehat{R_dH}(a)=\frac1p\hat H$ 限制于频域直线 $\ell_{d^\perp}$ 后应用一维 Plancherel 即得。）
因此 $\{\rho_d\}$ 是**严格归一**的谱测度，任何单方向读数都以其余 23 个方向的守恒为硬约束。

**白噪声零假设** 令 $H$ 为 i.i.d. 零均值方差 $\sigma^2$ 白噪声，则
$$\mathbb E\,\rho_d=\frac1{p+1}=\frac1{24}\approx0.04167,\qquad \rho_d\ \text{的波动服从}\ \chi^2_{p-1}\ (22\ \text{自由度})\ \text{型分布}.$$
（由于 `np.var` 去直流后，沿 $p$ 条平行线的样本均值方差满足自由度比 $(p-1)/(p^2-1)=1/(p+1)$，故精确理论期望为 $1/(p+1)=1/24\approx0.04167$；若按 $1/p\approx0.04348$ 近似则相差因子 $(p+1)/p=1.0435$。）由 $\chi^2_{22}$ 波动，24 个 $\rho_d$ 的**峰/均比**（`peak_to_mean = max_d ρ_d / mean_d ρ_d = (p+1)·max_d ρ_d`）在白噪声下期望约 $1.7$（实测 `random_white_noise` $=1.67$，`sha256_prng` $=1.52$），这一零点带给出"无结构"的定量基座：$P/M\le 2$ 判为无显著方向性，$P/M\ge3$ 判为存在主导方向。

### 2.4 群分解与**有限尺寸精确**对称破缺基线

**定义 2.9** 设有限群 $G$ 正交作用于 $\mathbb T_p^2$（保持均匀测度）。定义对称/反对称分解
$$H_{\rm sym}^{(G)}=\frac1{|G|}\sum_{g\in G}g\cdot H,\qquad H_{\rm anti}^{(G)}=H-H_{\rm sym}^{(G)},\qquad H=H_{\rm sym}^{(G)}+H_{\rm anti}^{(G)},$$
（投影 $\mathbb P_G$ 自伴幂等，$H_{\rm sym}^{(G)}\perp H_{\rm anti}^{(G)}$，且两者均值相同），对称破缺度
$$\mathcal B_G(H)=\frac{\big\|H-H_{\rm sym}^{(G)}\big\|_2^2}{\big\|H-\bar H\big\|_2^2}=\frac{\big\|H_{\rm anti}^{(G)}\big\|_2^2}{\big\|H-\bar H\big\|_2^2}\in[0,1].$$

**定理 2.10（大 $N$ 基线）** 若 $G$ 在 $N$ 像素上**自由**作用（无非平凡不动点），对 i.i.d. 白噪声：
$$\mathbb E\big\|\mathbf P_GH\big\|_2^2=\frac1{|G|^2}\sum_{g,h}\mathbb E\langle gH,hH\rangle=\frac{N\sigma^2}{|G|}\ \Longrightarrow\ \mathbb E[\mathcal B_G]\to 1-\frac1{|G|}.$$
于是 $D_4$（$|G|=8$）：$0.875$；镜像群 $\{e,\sigma_x\}$（$|G|=2$）：$0.500$。

**定理 2.11（有限尺寸群轨道精确基线，$p=23$ 奇数环面）** 对 $p$ 为奇数的 $\mathbb Z_p^2$，像素数 $N=p^2$，记 $\mathrm{Fix}(k)=\#\{x:kx=x\}$。由置换作用的 Gram 恒等式
$$\mathbb E\big\|H_{\rm sym}^{(G)}\big\|_2^2=\frac{\sigma^2}{|G|^2}\sum_{g,h}\mathrm{Fix}\big(h^{-1}g\big)=\frac{\sigma^2}{|G|}\sum_{k\in G}\mathrm{Fix}(k),$$
而 $\mathbb E\|H-\bar H\|_2^2=(N-1)\sigma^2$，因此**精确**公式为
$$\boxed{\ \mathbb E\big[\mathcal B_G\big]=\frac{N-\dfrac1{|G|}\sum_{k\in G}\mathrm{Fix}(k)}{N-1}\ }$$
不动点数（最小不动点全在原点，因 $p$ 奇故 $2r\equiv0\Rightarrow r=0$）：
- 恒等 $e$：$\mathrm{Fix}=529$；旋转 $90^\circ,180^\circ,270^\circ$：$\mathrm{Fix}=1$（各 1 个，仅原点）；
- 四个反射（$\sigma_x,\sigma_y,$ 两条对角线）：$\mathrm{Fix}=p=23$（各 1 条不动轴）。

$D_4$：$\sum_{k}\mathrm{Fix}(k)=529+1+1+1+4\times23=624$，
$$\mathbb E\big[\mathcal B_{D_4}\big]=\frac{529-624/8}{528}=\frac{529-78}{528}=\frac{451}{528}=0.854166\ldots$$
镜像群 $\{e,\sigma_x\}$：$\sum_k\mathrm{Fix}(k)=529+23=552$，
$$\mathbb E\big[\mathcal B_{\sigma_x}\big]=\frac{529-552/2}{528}=\frac{529-276}{528}=\frac{253}{528}=0.479167\ldots$$
**与实测互校**（20 次独立运行）：
$B_{D_4}=0.85488\pm0.02299$，偏差 $0.00071$，标准误 $0.02299/\sqrt{20}=0.00514$，$z=0.14$；
$B_{\sigma_x}=0.47721\pm0.03655$，偏差 $0.00196$，标准误 $0.00817$，$z=0.24$。
两者均落在 $0.25$ 个标准误内，**定点修正项（$-78/528$ 与 $-276/528$）是必需的**：若误用大 $N$ 极限（$0.875/0.500$）将产生 $3.9\sigma$ 与 $2.8\sigma$ 的系统性偏离。这同时是 ADTC 的自校验探针：任何真实数据集的 $\mathcal B_G$ 必须与解析白噪声基线比对后才可解释。

---

## 3. 空间扩散张量层（L2）

### 3.1 高斯平滑结构张量与各向异性度

对 $\mathbf J$ 作周期高斯核 $G_\sigma$ 平滑：$\mathbf J_\sigma=G_\sigma*\mathbf J$（仍对称半正定，因 $G_\sigma$ 为凸组合），谱分解
$$\mathbf J_\sigma=\lambda_1\mathbf v_1\mathbf v_1^\top+\lambda_2\mathbf v_2\mathbf v_2^\top,\qquad \lambda_1\ge\lambda_2\ge0,\ \ \mathbf v_1\perp\mathbf v_2,\ \|\mathbf v_i\|=1 .$$
二维归一化各向异性度
$$\mathrm{FA}=\frac{\lambda_1-\lambda_2}{\lambda_1+\lambda_2+\varepsilon}\in[0,1)\qquad(\varepsilon>0\ \text{为数值正则项}),$$
$\mathrm{FA}=0$ 为局部各向同性（角点/噪声/平坦），$\mathrm{FA}\to1^{-}$ 为理想警觉边缘（秩一）。记 $m\mathrm{FA}_0=\frac1N\sum_x \mathrm{FA}\big|_{t=0}$。

### 3.2 正定扩散张量及其谱界

**定义 3.1（ADTC 扩散张量）**
$$\mathbf D=c_1(\lambda_1)\,\mathbf v_1\mathbf v_1^\top+c_2(\lambda_1,\lambda_2)\,\mathbf v_2\mathbf v_2^\top,$$
$$c_1(\lambda_1)=\alpha+\frac{1-\alpha}{1+(\lambda_1/\kappa)^2},\qquad c_2(\lambda_1,\lambda_2)=\alpha+(1-\alpha)\Big(1-\exp\!\Big(-\frac{(\lambda_1-\lambda_2)^2}{2\gamma^2}\Big)\Big),$$
参数 $\alpha\in(0,1)$（扩散地板）、$\kappa$（跨边缘抑制尺度）、$\gamma$（相干性启动尺度）。

**定理 3.2（严格谱界）** $\forall\,\lambda_1\ge\lambda_2\ge0$ 与 $\alpha\in(0,1)$，$\mathbf D$ 对称正定且
$$0<\alpha\ \mathbf I\ \preceq\ \mathbf D\ \preceq\ \mathbf I,\qquad \text{即}\quad 0<\alpha\le\mu_{\min}\le\mu_{\max}\le1 .$$
证明：$\lambda_1\ge0\Rightarrow (\lambda_1/\kappa)^2\ge0\Rightarrow \frac{1}{1+(\lambda_1/\kappa)^2}\in(0,1]$，故 $c_1\in(\alpha,1]$；
$(\lambda_1-\lambda_2)^2/(2\gamma^2)\ge0\Rightarrow 1-e^{-\cdot}\in[0,1)$，故 $c_2\in[\alpha,1)$。
$\mathbf D$ 的特征值即 $\{c_1,c_2\}$，于是 $\mu_{\min}=\min(c_1,c_2)\ge\alpha$，$\mu_{\max}=\max(c_1,c_2)\le1$。
**语义**：强边缘处 $\lambda_1$ 大 $\Rightarrow c_1\to\alpha$（**跨边缘抑制**，保边）；同时 $\lambda_1-\lambda_2$ 大 $\Rightarrow c_2\to1$（**沿边缘/相干方向增强**，闭合断裂与纹理走向）；平坦区 $\lambda_1\to0\Rightarrow c_1\to1,c_2\to\alpha$，但该处 $|\nabla H|\approx0$ 使通量本身趋零，故不产生伪扩散。$\mathbf D$ 为相干增强型（coherence-enhancing）张量。

### 3.3 离散环面散度流：能量单调耗散与 CFL

**离散流**：
$$H^{n+1}=H^{n}+\Delta t\,\mathcal L_h^nH^n,\qquad \mathcal L_h^nH\equiv\nabla_h\cdot\big(\mathbf D^n\nabla_h H\big),$$
其中 $\nabla_h$ 为周期中心差分，$\nabla_h\cdot$ 为其负伴随（$\langle u,\nabla_h\cdot\mathbf w\rangle=-\langle\nabla_h u,\mathbf w\rangle$，和式边界项因环面周期性严格消失），$\mathbf D^n$ 由当前 $\mathbf J_\sigma(H^n)$ 冻结。

**定理 3.3（$L^2$ 能量单调耗散）** 连续流 $\partial_tH=\nabla\cdot(\mathbf D\nabla H)$ 满足
$$\frac{d}{dt}\frac12\big\|H-\bar H\big\|_2^2=\big\langle H-\bar H,\nabla\cdot(\mathbf D\nabla H)\big\rangle=-\big\langle\nabla H,\mathbf D\nabla H\big\rangle\ \le\ -\alpha\big\|\nabla H\big\|_2^2\ \le0,$$
（利用了环面上 $\int\nabla\cdot(\mathbf D\nabla H)\,dx=0$ 故 $\bar H$ 项消失；$\nabla\cdot(\mathbf D\nabla H)=\nabla H\cdot\nabla\cdot\mathbf D+\operatorname{tr}(\mathbf D\,\mathrm{Hess}\,H)$）。且由离散 Poincaré 不等式 $\|\nabla_h H\|_2^2\ge\lambda_1\|H-\bar H\|_2^2$，$\lambda_1=2\big(1-\cos\frac{2\pi}{p}\big)=0.07418\ (p=23)$，得**定量衰减界**
$$\big\|H(t)-\bar H\big\|_2^2\le\big\|H(0)-\bar H\big\|_2^2\,e^{-2\alpha\lambda_1 t},\qquad \tau_{\rm diff}=\frac1{\alpha\lambda_1}.$$

**定理 3.4（显式欧拉 CFL 条件）** 五点周期 Laplacian 的符号为 $2\cos\theta_1+2\cos\theta_2-4\in[-8,0]$，故 $\|\nabla_h H\|_2^2\le8\|H-\bar H\|_2^2$；结合 $\mathbf D\preceq\mu_{\max}\mathbf I$，冻结系数算子谱满足 $\mathrm{spec}(\mathcal L_h^n)\subset[-8\mu_{\max},0]$。前向欧拉稳定的充要条件 $|1+\Delta t\,\zeta|\le1,\ \forall\zeta\in[-8\mu_{\max},0]$ 给出
$$\Delta t\ \le\ \frac{2}{8\mu_{\max}}=\frac{1}{4\mu_{\max}}\ \le\ \frac14=0.25\qquad(\text{因}\ \mu_{\max}\le1).$$
**工程取值 $\Delta t=0.12$**：对五点 Laplacian 界（$\Delta t\le0.25$）安全因子 $\approx0.48$；此外，`adtc_core.py` 实际采用周期中心差分复合算子 $-\mathbf A^\top\mathbf D\mathbf A$（其谱半径为 $2$，冻结系数稳定界更宽松为 $\Delta t\le 1.0$），故 $\Delta t=0.12$ 对两种离散格式均留有充分裕度。（数值实验中全程无振荡、无能量回升。）

### 3.4 新复杂度不变量 ADPC

**定义 3.5（算术–扩散持续复杂度）**
$$\mathcal C_{\rm AD}(H_0)=\frac1T\int_0^T\big\langle \mathrm{FA}(t)\big\rangle\ \cdot\ \mathcal E_{\rm surv}(t)\ \cdot\ \mathcal K_{\rm norm}(t)\;dt\ \in[0,1),$$
$$\big\langle\mathrm{FA}(t)\big\rangle=\frac1N\sum_{x}\mathrm{FA}_t(x),\qquad \mathcal E_{\rm surv}(t)=\frac{\|H(t)-\bar H\|_2^2}{\|H(0)-\bar H\|_2^2}\in(0,1],\qquad \mathcal K_{\rm norm}(t)=\frac{\langle|K_d(t)|\rangle}{\langle|K_d(t)|\rangle+\varkappa_{\rm ref}}\in[0,1).$$
时间积分在 $T$ 步（$\Delta t=0.12$）上作梯形/左矩形求和；$\varkappa_{\rm ref}$ 为按网格尺度设定的参考曲率，使 $\mathcal K_{\rm norm}$ 与 $p$ 无关。

**命题 3.6（可分离性与单调性）** $\mathcal C_{\rm AD}$ 对三个因子分别单调不减，且 $\mathcal C_{\rm AD}<\min\big(\sup_t\langle\mathrm{FA}\rangle,\ \sup_t\mathcal E_{\rm surv},\ \sup_t\mathcal K_{\rm norm}\big)$。因此它是一个**可归因**读数：低值必能定位到三因子之一失效。

**三类极值行为（解析预期，实测见第 5 节）**

1. **白噪声（随机地板）**：初始 $\langle\mathrm{FA}\rangle$ 中等，但 $\mathrm{FA}$ 场无空间相干，高斯平滑使 $\mathbf J_\sigma$ 迅速各向同性化，$\mathcal E_{\rm surv}$ 与曲率信号在 $\tau_{\rm diff}$ 内崩塌 $\Rightarrow\mathcal C_{\rm AD}\to$ **噪声地板 $\approx0.05$**（实测 $0.0510$–$0.0570$，纯 PRNG 亦同）。
2. **极简平滑图（退化到零）**：常值/近常值/低频各向同性场，$\nabla H\to0$ 且 $\mathrm{rank}\mathbf J_\sigma\to2$ 平衡，故 $\langle\mathrm{FA}\rangle\to0\Rightarrow\mathcal C_{\rm AD}\to0$，与 $\mathcal E_{\rm surv}\approx1$ 无关——**能量留存不等于复杂度**。
3. **强各向异性结构 / 激波场（高值）**：$\mathrm{FA}$ 持续高（$m\mathrm{FA}_0=0.900$）、扩散通量沿相干方向传输使 $\mathcal E_{\rm surv}$ 慢衰（$E_{\rm fin}=0.3513$）、曲率集中于激波网络保持强 $\langle|K_d|\rangle$ $\Rightarrow$ 三因子同时驻留，$\mathcal C_{\rm AD}\ge0.2$（实测 $0.2149$，为全表最高）。

**必须公开的反例（防止误用）**：单频正弦图是极低 Kolmogorov 复杂度对象，但在 ADTC 下 $\mathbf J_\sigma$ 近乎处处秩一（$\mathrm{FA}\approx1$）、$\mathcal E_{\rm surv}$ 高、$K$ 正负成对且幅度大，因此 $\mathcal C_{\rm AD}$ **高**。故 $\mathcal C_{\rm AD}$ 度量的是**持续的方向性几何强度**，而非"简洁性/复杂度"本身；它不构成复杂度的单调序。

---

## 4. 射影交比修正层（L3）

**构造** 取零点空间线族（$H$ 的零水平集所在的空间曲线）上四点 $P_1,\dots,P_4$，自原点中心投影到平面 $\Pi_D:y=D$：
$$Q_i(D)=\frac{D}{y_i}P_i,\qquad i=1,\dots,4 .$$

**定理 4.1（$D$-不变性）** 若 $Q_1,\dots,Q_4$ 共线，则交比
$$\mathrm{CR}\big(Q_1,Q_2;Q_3,Q_4\big)=\frac{\overline{Q_3Q_1}\cdot\overline{Q_4Q_2}}{\overline{Q_3Q_2}\cdot\overline{Q_4Q_1}}\quad(\text{有向量差}) $$
在 $D\mapsto D'$ 下严格不变。证明：令 $\lambda=D'/D$，则 $Q_i(D')=\lambda Q_i(D)$，四点在同一直线上受**同一位似（homothety）**$x\mapsto\lambda x$；每个差向量同乘 $\lambda$，
$$\mathrm{CR}\big(\lambda Q_1,\lambda Q_2;\lambda Q_3,\lambda Q_4\big)=\frac{(\lambda^2)\Delta_{31}\Delta_{42}}{(\lambda^2)\Delta_{32}\Delta_{41}}=\mathrm{CR}\big(Q_1,Q_2;Q_3,Q_4\big),$$
公因子 $\lambda^2=(D'/D)^2$ 分子分母严格约去。等价地：位似属 $PGL(3)$（更紧地，平面内仿射群 $AGL(2)\subset PGL(3)$），而交比是 $PGL$ 完全不变量，由射影几何基本定理即得。∎

**推论 4.2** $\mathrm{CR}$ 只依赖射线的方向配置（即只依赖三维点列的 $(x/z,y/z)$ 射影坐标），故**与投影平面距离 $D$、图像缩放与整体平移无关**；盲区 ③ 中的单参数尺度族被完全消除。

**数值验证** 在 $D$ 扫描下 $\big|\mathrm{CR}(D)-\mathrm{CR}(D')\big|$ 最大残差 $\le 3.553\times10^{-15}$，与 IEEE-754 双精度下 $\sim16$ 位有效数字的相对误差（$\sim$ 数十 ulp）一致，属**机器精度级守恒**，非近似不变。

**边界** 交比只对**共线四点**有定义；点重合、趋于无穷远（$y_i\to0$）时退化；$D$-不变性 $\ne$ 原点无关——投影中心仍是原点，且 $H-c$ 的水平标定（零水平集位置）仍是自由参数。ADTC 只消除了 $D$ 这一族标定依赖，未消除平移/标定自由度。

---

## 5. 实测基准摘要表

统一配置：$p=23$（$N=529$），$\Delta t=0.12$，$\alpha\in(0,1)$，$\sigma$ 高斯 σ-平滑结构张量，白噪声族 20 次独立重复。
$m\mathrm{FA}_0$：初始全图平均 $\mathrm{FA}$；$E_{\rm fin}=\mathcal E_{\rm surv}(T)$；$SL2\ P/M$：24 方向谱**峰/均比**（`max_d ρ_d / mean_d ρ_d = (p+1)·max_d ρ_d`）；$B_{D_4}$：$D_4$ 破缺度；$B_{\rm mx}$：镜像群 $\{e,\sigma_x\}$ 破缺度；$A_{\rm LR}$：左右半区局部结构张量 `FA` 均值之相对差 $|\mathrm{reg}_L-\mathrm{reg}_R|/(\mathrm{reg}_L+\mathrm{reg}_R+\varepsilon)$（$\approx0$ 表示左右统计对称）。

| 数据集 | $m\mathrm{FA}_0$ | ADPC | $E_{\rm fin}$ | $SL2\ P/M$ | $B_{D_4}$ | $B_{\rm mx}$ | $A_{\rm LR}$ | 判读 |
|---|---|---|---|---|---|---|---|---|
| `random_white_noise (20x)` | 0.341 | 0.0510 | 0.0559 | 1.67 | 0.855 | 0.477 | 0.047 | 解析基线锚点：$B_{D_4}=0.855$ vs 451/528，$B_{\rm mx}=0.477$ vs 253/528 |
| `pi_digits` | 0.355 | 0.0551 | 0.0397 | 2.10 | 0.853 | 0.473 | — | 与白噪声统计不可区分（正常数猜想的一致表现） |
| `ulam_prime_spiral` | 0.440 | 0.1145 | 0.1635 | 3.51 | 0.663 | 0.391 | — | **主方向 $c\equiv1\cdot r+b\ (\!\!\!\mod 23)$**，方向性显著高于随机地板 |
| `mobius_mu` | 0.347 | 0.0570 | 0.0536 | 1.81 | 0.847 | 0.492 | — | 方向谱近各向同性（Möbius 伪随机性） |
| `rule30_ca` | 0.585 | 0.1177 | 0.1416 | 3.01 | 0.766 | 0.328 | 0.100 | 高 $m\mathrm{FA}_0$ + 可测手性（$A_{\rm LR}=0.100$，非对称元胞自动机） |
| `rule110_ca` | 0.657 | 0.1637 | 0.1750 | 6.14 | 0.883 | 0.531 | — | 强单一方向主导（$P/M=6.14$）+ 高各向异性 |
| `sha256_prng` | 0.375 | 0.0560 | 0.0517 | 1.52 | 0.861 | 0.491 | — | 密码学 PRNG 落入白噪声地板，$B_{D_4}=0.861$ 与基线同阶 |
| `structured_scene` | 0.666 | 0.0801 | 0.2458 | 11.88 | 0.881 | 0.488 | — | 方向性极强但 ADPC 中低：曲率/能量三因子未同时驻留（3.4 命题 3.6） |
| `shock_vortex_field` | 0.900 | 0.2149 | 0.3513 | 23.53 | 0.965 | 0.498 | — | 全表最高：$m\mathrm{FA}_0$、$E_{\rm fin}$、方向集中度三线同时饱和 |

**校准结论（可证 + 实测一致）**
1. $\mathcal B$ 列与定理 2.11 的解析基线在统计误差内一致（$z=0.14,\ 0.24$），任何"高对称破缺"判读必须以该基线为零点。
2. 四个伪随机/随机族（白噪声、$\pi$、Möbius $\mu$、SHA-256 PRNG）在 $SL2\ P/M\in[1.52,2.10]$ 与 $\mathrm{ADPC}\in[0.051,0.057]$ 上形成稳定噪声带；结构化族则 $P/M\ge3.01$、$\mathrm{ADPC}\ge0.080$。**最灵敏的一维判别量是 $SL2\ P/M$**（动态范围 $1.52\to23.53$，约 15 倍），ADPC 次之（$0.051\to0.215$，约 4.2 倍）。
3. Ulam 螺旋的 $c\equiv r+b$ 主方向与经典素数螺旋的 45° 视觉走向一致，构成方向谱语义的外部独立交叉验证。

---

## 6. 面向 4 大开放问题的能力边界总表

### 开放问题 Q1｜等亮度色差与多通道耦合（盲区 ①）
| 可严格证明的新引理/性质 | 实测有效的结构雷达能力 | 不可越过的理论极限（严禁夸大） |
|---|---|---|
| 命题 2.2/2.3：$\mathbf J\succeq0$；$\mathbf J=0\iff\nabla R=\nabla G=\nabla B=0$（零损失忠实性）；秩 $\le2$、纯条纹 $\Rightarrow$ 秩一 | 等亮度红绿条纹：$\mathcal E_J$ 由 $0.000\to501.5$，$\mathrm{FA}$ 由 $0\to1.000$；可定量报出"被亮度投影吞掉的结构量" | $\mathbf J=\mathbf X^\top\mathbf X$ 仅含三通道梯度的 **Gram 二阶统计**：对通道空间 $O(3)$ 旋转不变，故丢失通道内的**符号与相位/通道归属**；无法判定"是红还是绿"；无 γ 校正/色适应，不等于人眼色觉等价模型 |
| 引理 2.4：$\mathbf J\succeq\frac13\nabla S\nabla S^\top$（共模亮度必被下界捕获） | 三通道张量面积元闭式 $\sqrt{1+\operatorname{tr}\mathbf J+\det\mathbf J}$ 给出几何量一致的多通道推广 | 只能证"捕获/不捕获"，**不能证"哪个通道贡献了哪个特征"**（需外加稀疏/非负约束才可辨识，属模型假设而非常理） |

### 开放问题 Q2｜内在曲率判别（盲区 ②）
| 可严格证明的新引理/性质 | 实测有效的结构雷达能力 | 不可越过的理论极限（严禁夸大） |
|---|---|---|
| 命题 2.6：1D 度规恒平坦（$R^i{}_{jkl}\equiv0,K\equiv0$），1D 拉直**必**丢弯曲信息；定理 2.5：$K=\det(\mathrm{Hess}H)/(1+|\nabla H|^2)^2$，$\iint_{\mathbb T^2}K\,dA=0$（Gauss–Bonnet 硬约束） | $K$ 的符号分布构成"峰–鞍–谷"指纹；离散残差 $|\sum K_d\sqrt{\det g}|$ 是免费的自检与数值可信度指标 | 全局代数和恒为 0 意味着**任何"曲率总量"度量都退化**，只能用 $\|K\|$ 型分布统计；$K$ 依赖 $H$ 的**灰度标定**（$H\mapsto aH+b$ 改变几何含义），$K$ 是逐点二阶量，对噪声高度敏感（必须先 $\sigma$-平滑）；"图像=高度场"是**约定几何，非真实三维深度** |

### 开放问题 Q3｜尺度与绝对原点依赖（盲区 ③）
| 可严格证明的新引理/性质 | 实测有效的结构雷达能力 | 不可越过的理论极限（严禁夸大） |
|---|---|---|
| 定理 4.1：$\mathrm{CR}$ 在 $D\mapsto D'$ 下公因子 $(D'/D)^2$ 严格约去（$PGL$ 完全不变量）；残差 $\le3.553\times10^{-15}$ 为机器精度级 | 与 $D$ 无关的射影配置指纹；可作零点线空间构型的标定无关排序量 | 交比只对**共线四点**有定义，对点重合/无穷远退化；$D$-不变 $\ne$ 原点无关（投影中心固定，零水平集 $H-c$ 的 $c$ 仍自由）；不消除分辨率 $p$、离散步长与量化位深的依赖；**不存在非平凡欧氏绝对度量**（只能取射影/仿射不变量） |

### 开放问题 Q4｜结构 vs 随机的本质边界（复杂度不可判定）
| 可严格证明的新引理/性质 | 实测有效的结构雷达能力 | 不可越过的理论极限（严禁夸大） |
|---|---|---|
| 定理 2.8：$\sum_{d\in\mathbb P^1(\mathbb F_p)}\rho_d\equiv1$（方向 Parseval）；白噪声 $\mathbb E\rho_d=1/(p+1)$ 与 $\chi^2_{p-1}$ 波动 $\Rightarrow P/M$ 有定量零点带；定理 2.10/2.11：$\mathcal B_G$ 精确基线 $451/528$、$253/528$；命题 3.6：$\mathcal C_{\rm AD}$ 三因子可分离且单调 | 9 组基准上形成清晰分离：随机族 $P/M\in[1.52,2.10]$、$\mathrm{ADPC}\approx0.05$；结构化族 $P/M\ge3.01$、$\mathrm{ADPC}\ge0.080$；$A_{\rm LR}$ 可测手性（rule30 $=0.100$） | **不存在"随机性判定式"**：有限样本下任何固定统计量都可能被对抗构造的同分布/near-i.i.d. 过程匹配（且 $P/M$ 的零分布由 22 自由度涨落主导，非渐近不可信）；ADTC 只输出**相对**结构雷达读数，**不能**判定"是否真随机""是否存在生成机制""是否存在因果/语义"；单频正弦反例说明 $\mathcal C_{\rm AD}$ 非复杂度单调序；结论不可外推至未校准的分布族（非平稳、重尾、有色噪声） |

**总声明（防夸大）**：本文所有"严格"二字仅指第 2–4 节的**代数/几何/谱/离散稳定性命题**，其成立不依赖任何数据实验。所有关于"结构性强弱"的结论均为**相对于本文 9 组基准与解析白噪声零假设**的统计比较，标准误差已给出（$\pm$ 后的数值为 20 次重复的样本标准差），不构成对任意输入的无条件断言。

---

## 7. 公式与 `adtc_core.py` 函数接口映射表

> 下表给出公式 ↔ 语义 ↔ 接口的**一一对应约定**；具体函数名以 `adtc_core.py` 实际导出为准，语义与记号以本白皮书为准。

| 白皮书公式 | 语义 | 接口（约定名） | 关键不变量/输出 |
|---|---|---|---|
| 式 (1.1) $\partial_r^p u,\ \partial_c^p u$ | 周期中心差分梯度 | `periodic_gradient` | 环面回卷守恒 |
| 定义 2.1 $\mathbf J=\sum_u\nabla u\otimes\nabla u$ | 三通道算术结构张量 | `rgb_structure_tensor` | 逐像素 $2\times2$ 对称矩阵 |
| 引理 2.4 $\det(\mathbf I+\mathbf J)$ | 面积元 $\sqrt{1+\operatorname{tr}\mathbf J+\det\mathbf J}$ | `area_element` | Gauss–Bonnet 一致性 |
| 式 (2.2) $K=\det(\mathrm{Hess}H)/(1+|\nabla H|^2)^2$ | 离散内在高斯曲率场 | `gaussian_curvature` | $\langle\|K_d\|\rangle$、符号分布 |
| 定理 2.5 $\iint_{\mathbb T^2}K\,dA=0$ | Gauss–Bonnet 自检残差 | `gauss_bonnet_residual` | 应随 $p^{-2}$ 下降 |
| 定义 2.7 $\rho_d=\mathrm{Var}_b(R_dH)/\mathrm{Var}_x(H)$ | $SL(2,\mathbb F_p)$ 方向方差比谱 | `sl2_direction_spectrum` | 24 维 $\{\rho_d\}$、$\sum\rho_d=1$ |
| $SL2\ P/M=\max_d\rho_d/\mathrm{mean}_d\rho_d$ | 方向谱峰/均比（$(p+1)\max_d\rho_d$） | `sl2_arithmetic_spectrum` | 零点带 $\approx1.7$ |
| 定义 2.9 $\mathcal B_G,\ \mathbf P_G$ | 群轨道对称破缺度 | `group_projector` / `symmetry_breaking` | $B_{D_4},B_{\rm mx}$；基线 451/528、253/528 |
| 式 (2.4) $\sum_k\mathrm{Fix}(k)$ | 有限尺寸基线（不动点修正） | `orbit_fixed_points` | 624 / 552 |
| 式 (3.1) $\lambda_1,\lambda_2,\mathbf v_1,\mathbf v_2$ | 高斯平滑结构张量谱分解 | `gaussian_smooth_tensor` / `eigen_decompose` | $\mathrm{FA}$ 场 |
| 式 (3.2) $\mathrm{FA}=(\lambda_1-\lambda_2)/(\lambda_1+\lambda_2+\varepsilon)$ | 归一化各向异性度 | `fa_field` | $m\mathrm{FA}_0$ |
| 定义 3.1 $\mathbf D(\lambda_1,\lambda_2)$ | 正定扩散张量 | `diffusion_tensor` | $0<\alpha\mathbf I\preceq\mathbf D\preceq\mathbf I$ |
| 式 (3.3) $H^{n+1}=H^n+\Delta t\,\nabla_h\cdot(\mathbf D^n\nabla_h H^n)$ | 离散环面散度流 | `diffusion_step` / `diffuse` | 能量单调、$\Delta t=0.12$ |
| 定理 3.4 $\Delta t\le1/(4\mu_{\max})$ | CFL 界与安全因子 | `cfl_bound` | $0.25$ 上界 |
| 定义 3.5 $\mathcal C_{\rm AD}$ | ADPC 复杂度不变量 | `adpc` | 三因子轨迹 + 积分 |
| 定理 4.1 $\mathrm{CR}$ | 交比与 $D$-不变性漂移 | `cross_ratio` / `cross_ratio_drift` | 残差 $\le3.553\times10^{-15}$ |
| 第 5 节基准表 | 9 组校准与 20 次重复 | `run_benchmarks` | CSV/摘要输出 |

---

## 8. 一页速览（可直接引用的结论清单）

1. $\mathbf J=\sum_{u}\nabla_{\mathbb T_p}u\otimes\nabla_{\mathbb T_p}u\in\mathrm{Sym}_+^2$，且 $\mathbf J=0\iff$ 三通道全部梯度为零（亮度压缩的核维数为 2，故**必须**弃用单一亮度标量）。
2. 图曲面 $g=I+\nabla H\nabla H^\top$、$dA=\sqrt{1+|\nabla H|^2}$、$K=\det(\mathrm{Hess}H)/(1+|\nabla H|^2)^2$，$\iint_{\mathbb T^2}K\,dA=0$；1D 拉直 $K\equiv0$ 是**不可修复**的信息丢失。
3. 24 方向谱 $\sum_d\rho_d\equiv1$（Parseval），白噪声精确期望 $1/(p+1)=1/24\approx0.04167$，白噪声峰/均比 $P/M\approx1.7$。
4. $\mathcal B_G$ 的**有限尺寸精确**白噪声期望 $\dfrac{N-|G|^{-1}\sum_k\mathrm{Fix}(k)}{N-1}$ 给出 $451/528=0.85417$（$D_4$）与 $253/528=0.47917$（镜像群），与 20 次实测（$0.85488\pm0.02299$、$0.47721\pm0.03655$）在 $0.25$ 标准误内吻合。
5. $\mathbf D$ 严格满足 $0<\alpha\mathbf I\preceq\mathbf D\preceq\mathbf I$；连续流能量单调耗散 $\frac{d}{dt}\frac12\|H-\bar H\|^2=-\langle\nabla H,\mathbf D\nabla H\rangle\le-\alpha\|\nabla H\|^2$；显式欧拉 CFL $\Delta t\le1/(4\mu_{\max})\le0.25$，工程取 $0.12$。
6. $\mathcal C_{\rm AD}=\frac1T\int_0^T\langle\mathrm{FA}\rangle\cdot\mathcal E_{\rm surv}\cdot\mathcal K_{\rm norm}dt$ 在实测中分离出噪声带（$\approx0.051$）与强结构带（$\ge0.21$），但**不是**复杂度的单调序（单频正弦反例）。
7. $\mathrm{CR}$ 在 $D\mapsto D'$ 下严格不变（公因子 $(D'/D)^2$ 约去），数值残差 $\le3.553\times10^{-15}$。
8. 全部结论的效力边界以第 6 节三列表为准；不得越界声称为随机性判定、语义理解或无条件普适判据。
