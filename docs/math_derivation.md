# Mathematical Formulation & Derivation (`TinyBMS-SIL`)

本文档完整推导 `TinyBMS-SIL` 中实现的 **2-RC 等效电路建模、标准 EKF（Joseph 稳定形式）、新息自适应 AEKF（带异常毛刺门控）、以及 NASA 电池 IC 增量容量分析与 GPR 概率预测**，对应源码可直接对照 `core_c/src/bms_*.c` 与 `src/tinybms/soh_rul/`。

---

## 1. 二阶 RC 等效电路模型（2-RC ECM）离散化

采用行业标准符号约定：**放电电流 $I_k > 0$，充电/回馈电流 $I_k < 0$**。

### 1.1 状态向量与连续时间方程

选取三维状态向量：

$$
x(t) = \begin{bmatrix} z(t) \\ V_1(t) \\ V_2(t) \end{bmatrix}
$$

其中 $z(t) \in [0, 1]$ 为荷电状态（SOC），$V_1(t)$ 与 $V_2(t)$ 分别为快极化支路 $(R_1, C_1)$ 和慢极化支路 $(R_2, C_2)$ 的端电压：

$$
\dot{z}(t) = -\frac{\eta}{3600 \, Q_{\text{nom}}} I(t), \quad
\dot{V}_1(t) = -\frac{1}{R_1 C_1} V_1(t) + \frac{1}{C_1} I(t), \quad
\dot{V}_2(t) = -\frac{1}{R_2 C_2} V_2(t) + \frac{1}{C_2} I(t)
$$

### 1.2 零阶保持精确离散化

对于采样周期 $\Delta t_k$，令时间常数 $\tau_1 = R_1 C_1$、$\tau_2 = R_2 C_2$，衰减因子 $\alpha_1 = e^{-\Delta t_k / \tau_1}$、$\alpha_2 = e^{-\Delta t_k / \tau_2}$，则离散状态方程为：

$$
\begin{bmatrix} z_k \\ V_{1,k} \\ V_{2,k} \end{bmatrix}
=
\underbrace{\begin{bmatrix} 1 & 0 & 0 \\ 0 & \alpha_1 & 0 \\ 0 & 0 & \alpha_2 \end{bmatrix}}_{A_k}
\begin{bmatrix} z_{k-1} \\ V_{1,k-1} \\ V_{2,k-1} \end{bmatrix}
+
\underbrace{\begin{bmatrix} -\dfrac{\eta \Delta t_k}{3600 \, Q_{\text{nom}}} \\ R_1 (1 - \alpha_1) \\ R_2 (1 - \alpha_2) \end{bmatrix}}_{B_k} I_{k-1}
+ w_{k-1}
$$

### 1.3 非线性观测方程与观测雅可比矩阵

端电压输出方程：

$$
V_{t,k} = h(x_k, I_k) = \text{OCV}(z_k) - V_{1,k} - V_{2,k} - R_0 I_k + v_k
$$

在嵌入式 C99 核心库中，$\text{OCV}(z)$ 采用 **101 点严格单调分段线性查找表（LUT，步长 1% SOC）** 实现：
- 查找复杂度 $O(\log N)$（二分查找，最多 7 次比较），零多项式震荡风险；
- 区间斜率解析精确，观测雅可比矩阵为：

$$
H_k = \left.\frac{\partial h}{\partial x}\right|_{\hat{x}_k^-}
= \begin{bmatrix} \dfrac{d\,\text{OCV}}{dz}(\hat{z}_k^-) & -1 & -1 \end{bmatrix}
$$

---

## 2. 标准 EKF（Joseph 数值稳定形式）

由于状态转移矩阵 $A_k$ 为对角阵、观测量 $V_{t,k}$ 为标量，每步迭代**无需任何矩阵求逆**，非常适合 Cortex-M4F 单精度浮点部署：

1. **时间更新（先验预测）**：
   $$
   \hat{x}_k^- = A_k \hat{x}_{k-1} + B_k I_{k-1}, \qquad
   P_k^- = A_k P_{k-1} A_k^T + Q_k
   $$
2. **新息（Innovation）与卡尔曼增益**：
   $$
   e_k = V_{t,\text{meas},k} - h(\hat{x}_k^-, I_k), \qquad
   S_k = H_k P_k^- H_k^T + R_k, \qquad
   K_k = \frac{P_k^- H_k^T}{S_k}
   $$
3. **状态后验校正**：
   $$
   \hat{x}_k = \hat{x}_k^- + K_k e_k
   $$
4. **Joseph 稳定形式协方差更新与强制对称化**：
   $$
   P_k = (I - K_k H_k) P_k^- (I - K_k H_k)^T + K_k R_k K_k^T, \qquad
   P_k \leftarrow \frac{1}{2}(P_k + P_k^T)
   $$
   相较常规简化公式 $(I - K_k H_k) P_k^-$，Joseph 形式是两个对称半正定项之和，可彻底消除 `float32` 舍入误差导致的协方差负定发散问题。

---

## 3. 新息自适应扩展卡尔曼滤波（AEKF）与毛刺门控

面对实际工业测控前端的**电压噪声突发增大、电磁干扰（EMI）瞬态尖峰、以及电流传感器零偏漂移**，固定 $Q/R$ 的经典 EKF 往往会出现过拟合噪声或跟踪滞后。

### 3.1 归一化新息毛刺门控（Outlier Gating）

计算先验归一化新息统计量：

$$
\gamma_k = \frac{|e_k|}{\sqrt{H_k P_k^- H_k^T + R_{k-1}}}
$$

当 $\gamma_k > \gamma_{\text{gate}}$（默认 $\gamma_{\text{gate}} = 3.2$）时，认为当步出现极端电压毛刺，临时放大当步有效量测方差以压制坏点对状态拉偏，并截断进入滑动窗口的统计贡献：

$$
R_{\text{step},k} = \operatorname{clip}\!\left(R_{k-1} \cdot \frac{\gamma_k^2}{\gamma_{\text{gate}}^2}, \; R_{\min}, \; R_{\max}\right), \qquad
\tilde{e}_k^2 = \gamma_{\text{gate}}^2 \left(H_k P_k^- H_k^T + R_{k-1}\right)
$$

### 3.2 静态环形缓冲区（零 `malloc`）滑动窗口自适应

在长度为 $M$ 的固定静态环形数组内以 $O(1)$ 复杂度维护经验新息方差：

$$
\hat{C}_{e,k} = \frac{1}{M} \sum_{j=k-M+1}^{k} \tilde{e}_j^2
$$

窗口预热完成后，采用带物理安全上下界钳位的指数滑动更新 $R_k$ 与 SOC 过程噪声 $Q_{00,k}$：

$$
\hat{R}_k = \operatorname{clip}\!\left(\hat{C}_{e,k} - H_k P_k^- H_k^T, \; R_{\min}, \; R_{\max}\right), \qquad
R_k = (1 - \alpha_R) R_{k-1} + \alpha_R \hat{R}_k
$$

$$
\hat{Q}_{00,k} = \operatorname{clip}\!\left(K_{0,k}^2 \hat{C}_{e,k}, \; Q_{\min}, \; Q_{\max}\right), \qquad
Q_{00,k} = (1 - \alpha_Q) Q_{00,k-1} + \alpha_Q \hat{Q}_{00,k}
$$

---

## 4. 增量容量分析（IC）与高斯过程回归（GPR）健康诊断

### 4.1 物理健康因子（Health Indicators）
对 NASA PCoE 恒流充电阶段数据按单调等距电压网格重采样，利用 Savitzky-Golay 三阶多项式微分滤波器计算抗噪增量容量曲线：

$$
\text{IC}(V) = \frac{dQ}{dV}
$$

提取 6 个强物理可解释指标：**恒流充电时长 $t_{\text{CC}}$、等压升区间充电时长 $t_{3.8\to 4.1\text{V}}$、IC 主峰高度、IC 主峰电压位置、3.8~4.1 V 局部充入容量积分、以及恒流段平均电压**。

### 4.2 跨电芯 SOH 评估与 95% 置信区间 RUL 外推
- **SOH 估计**：采用严格**留一电池交叉验证（Leave-One-Battery-Out）**，以组合核函数 $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 k_{\text{Matérn-}3/2}(\mathbf{x}, \mathbf{x}') + \sigma_n^2 \delta$ 训练 GPR，同时输出后验均值 $\mu_*$ 与标准差 $\sigma_*$，给出 95% 置信区间 $[\mu_* - 1.96\sigma_*, \; \mu_* + 1.96\sigma_*]$。
- **在线 RUL 预测**：在预测起点循环 $k_0$ 处，基于前期在线估得的 SOH 退化轨迹，采用趋势+平滑核 $k(t, t') = \sigma_1^2 k_{\text{Dot}}(t, t') + \sigma_2^2 k_{\text{RBF}}(t, t') + \sigma_n^2 \delta$ 向前外推直至穿越报废阈值 $\text{SOH}_{\text{EOL}}$，计算预测剩余循环数 $\widehat{\text{RUL}} = \hat{k}_{\text{EOL}} - k_0$。
