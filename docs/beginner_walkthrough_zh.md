# 零基础代码导读与保研面试问答手册

这份指南专门为刚接触 BMS 状态估计与嵌入式软件在环（SIL）开发的同学编写，帮助你 **30 分钟摸清整个仓库的代码脉络**，并在保研面试中对导师的深度追问游刃有余。

---

## 1. 读代码的最佳顺序（从易到难）

不要一上来就啃全部代码，按下面 5 步顺序阅读，每一步都有直观反馈：

1. **先看“白话公式与架构”**：打开 [`docs/math_derivation.md`](./math_derivation.md)，搞懂 3 个状态变量（SOC、快极化电压 $V_1$、慢极化电压 $V_2$）和 EKF 的“预测 → 算新息 → 校正”三步循环。
2. **看 Python 黄金参考版**：打开 [`src/tinybms/reference/ekf_ref.py`](../src/tinybms/reference/ekf_ref.py)，这里把 2-RC 模型、安时积分、EKF、AEKF 写得像教科书一样直白，一共不到 260 行。
3. **对照看 C99 嵌入式核心**：打开 [`core_c/src/bms_ekf.c`](../core_c/src/bms_ekf.c) 和 [`core_c/src/bms_aekf.c`](../core_c/src/bms_aekf.c)，你会发现每一行数学公式都和 Python 版一一对应，只是换成了“零 `malloc` 静态数组 + C99 结构体”，方便直接烧进 STM32。
4. **看“虚拟考场”怎么跑起来**：打开 [`src/tinybms/sil_bridge/c_bridge.py`](../src/tinybms/sil_bridge/c_bridge.py) 和 [`experiments/run_all_experiments.py`](../experiments/run_all_experiments.py)，了解 Python 如何通过 `ctypes` 调用编译好的 `.dll`/`.so`，以及怎么故意注入噪声/初值误差去拷打算法。
5. **看 NASA 老化诊断与上位机**：打开 [`src/tinybms/soh_rul/features.py`](../src/tinybms/soh_rul/features.py)、[`prognostics.py`](../src/tinybms/soh_rul/prognostics.py) 和 [`src/tinybms/viz/sil_replay_app.py`](../src/tinybms/viz/sil_replay_app.py)。

---

## 2. 怎么在自己电脑上运行与体验？

> 以下命令假设你使用带有 `numpy / scipy / scikit-learn / matplotlib / pyqtgraph / PySide6 / pytest` 的 Python 环境（如本机 `D:\Anaconda\python.exe`）。

```powershell
# 1. 编译 C99 嵌入式双精度 (f64) 与单精度 (f32) 共享库
python core_c/build_c.py

# 2. 运行自动化 SIL 回归测试（验证 C99 vs Python 精度误差 < 1e-10 等）
pytest -v

# 3. 一键运行全部 5 组对比实验并重新生成全部高清科研图表
python experiments/run_all_experiments.py

# 4. 启动桌面实时示波器上位机（可交互勾选噪声、毛刺、初值偏差实时看波形！）
python src/tinybms/viz/sil_replay_app.py --profile udds_25c
```

---

## 3. 保研面试高频 6 问（直接可用的答题思路）

### Q1：为什么选二阶 RC（2-RC）等效电路，而不是一阶 RC 或电化学 P2D 模型？
- **答法**：这是一个典型的**测控模型精度与嵌入式算力的帕累托权衡**。
  - 电化学 P2D 模型由耦合偏微分方程组成，虽物理机理最细，但计算量极大，无法在几十 MHz 的低成本 MCU 上实时运行；
  - 一阶 RC 只能刻画单一时间尺度的极化，无法同时拟合欧姆恢复后的快电化学极化（数秒级）和慢浓差扩散极化（数十至数百秒级）；
  - **2-RC 模型**状态维度仅 3 维（$[\text{SOC}, V_1, V_2]^T$），在 LG 18650HG2 25°C UDDS 实测工况下端电压开环拟合 RMSE 已达到 **5.66 mV**，同时单步滤波耗时在微秒级、零矩阵求逆，是车规与工业 BMS 的主流折中方案。

### Q2：你在 EKF 里用了 OCV-SOC 查找表（LUT）和 Joseph 协方差形式，为什么这么设计？
- **答法**：两点都是为了**面向真实单片机部署的数值鲁棒性**：
  1. **分段线性 LUT 替代高阶多项式**：高阶多项式拟合 OCV 容易在边界出现龙格震荡甚至局部斜率为负，导致雅可比 $H_0 = d\text{OCV}/dz$ 反向发散；101 点单调 LUT 用二分查找最多 7 次比较即可给出解析精确斜率。
  2. **Joseph 稳定协方差形式** $P = (I-KH)P^-(I-KH)^T + KRK^T$：在单片机启用 `float32` 单精度 FPU 时，传统简化公式 $(I-KH)P^-$ 容易因舍入误差丢失对称正定性；Joseph 形式天然是两个半正定项之和，配合强制对称化，我们在 `float32` 实测中相对 `float64` 最大 SOC 漂移仅 **0.0145%**。

### Q3：你做的自适应 AEKF 相对标准 EKF 到底改了什么？为什么在传感器故障下提升那么大？
- **答法**：我针对测控前端常见的两类异常做了双层防护：
  1. **归一化新息毛刺门控（Outlier Gating）**：实时监测 $\gamma_k = |e_k|/\sqrt{S_k}$，遇到瞬态 EMI 电压尖峰（超过 $3.2\sigma$）时动态抬高当步有效量测方差 $R_{\text{step}}$，同时截断其进入窗口的统计权重，避免单点坏数据把 SOC 拉飞；
  2. **静态环形缓冲区新息匹配（零 `malloc`）**：在固定 30 步窗口内以 $O(1)$ 维护经验新息方差 $\hat{C}_{e,k}$，通过带安全上下界的指数滑动在线更新 $R_k$ 与 $Q_{00,k}$。因此在突发 85 mV 电压噪声 + 450 mV 尖峰 + 80 mA 电流漂移工况下，AEKF 将 SOC RMSE 相对标准 EKF 降低了 **61.7%**（相对开环安时积分降低了 **90.3%**）。

### Q4：没有买 STM32 开发板，怎么证明你的 C99 代码真的能跑在单片机上？
- **答法**：采用了汽车电子与测控行业标准的 **SIL（软件在环）验证流程**：
  1. 严格遵守 ISO C99、`-Wall -Wextra -Wpedantic` 零警告、**零 `malloc`/堆分配**；
  2. 编译为 `float32` 模式精确统计结构体静态 RAM 占用（EKF 仅 936 字节、AEKF 仅 1,236 字节，远小于 STM32F4 的 2 KB 预算），且单步无矩阵求逆；
  3. 用 `pytest` 验证 C99 `float64` 与 Python 参考实现最大误差 `< 1e-15`，并在 `core_c/ports/stm32_hal_example/` 中给出了完整的定时中断 + ADC/INA226 硬件解耦模板。

### Q5：NASA 电池 SOH 预测为什么要用“留一电池交叉验证（LOBO）”而不是随机切分 80%/20%？
- **答法**：电池老化数据是强自相关的时间序列。如果把同一块电池的 168 个循环随机切 80% 训练、20% 测试，测试样本夹在相邻训练循环之间，模型只是在做“插值背题”，会产生严重的数据泄漏和虚高分数。**留一电池交叉验证（3 块电芯训练、1 块从未见过的电芯盲测）**才能真实检验模型和物理健康因子（如 IC 增量容量峰、等压升时长）在跨电芯个体差异下的泛化能力。

### Q6：为什么选 GPR（高斯过程回归）而不是深度学习 LSTM 来做 SOH/RUL？
- **答法**：
  1. NASA 仅有 4 块电池数百个循环，属于典型**小样本工业检测场景**，轻量非参数贝叶斯模型 GPR 不容易过拟合且纯 CPU 秒级训练；
  2. 从仪器计量视角看，单纯给出一个点预测不够安全，**GPR 天然能解析输出预测方差与 95% 置信区间**，让运维系统不仅知道“预计还剩多少圈”，还知道“当前预测有多可靠”。
