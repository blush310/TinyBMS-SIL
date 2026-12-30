# TinyBMS-SIL

**Zero-Malloc ISO C99 Embedded Battery State Estimator (EKF / AEKF) & Uncertainty-Aware SOH/RUL Prognostics Software-in-the-Loop (SIL) Platform**

面向嵌入式智能测控的锂电池状态估计（C99 零动态内存 EKF / 自适应 AEKF）与健康诊断（SOH / RUL）软件在环（SIL）验证平台。

[![CI](https://github.com/blush310/TinyBMS-SIL/actions/workflows/ci.yml/badge.svg)](https://github.com/blush310/TinyBMS-SIL/actions/workflows/ci.yml)
![Language](https://img.shields.io/badge/Core-ISO%20C99%20(Zero%20Malloc)-0F766E)
![Python](https://img.shields.io/badge/SIL%20%26%20Prognostics-Python%203.10%2B-1D4ED8)
![Tests](https://img.shields.io/badge/SIL%20Parity-%3C%201e--15%20(pytest)-10B981)
![License](https://img.shields.io/badge/License-MIT-6B7280)

> 📘 **零基础中文代码导读 & 原理速通**：[`docs/beginner_walkthrough_zh.md`](docs/beginner_walkthrough_zh.md) ｜ 📐 **完整数学推导**：[`docs/math_derivation.md`](docs/math_derivation.md)

<p align="center">
  <img src="docs/assets/sil_replay_demo.gif" alt="TinyBMS-SIL Real-Time Replay Demo" width="880"/>
</p>

---

## Highlights 核心亮点

- **Production-Grade Embedded C99 Core (`core_c/`)**：严格 ISO C99、`-Wall -Wextra -Wpedantic` 零警告、**零 `malloc`/堆分配**、零矩阵求逆、采用 **Joseph 稳定协方差形式** 与 **101 点单调分段线性 OCV-SOC 查找表**；编译为 `float32`（面向 Cortex-M4F 单精度 FPU）静态 RAM 仅 **`1,236 Bytes`**，单步执行耗时仅 **`0.05 µs`**（相对 Python 参考实现提速 **`598×`**），附带 STM32 HAL/INA226 硬件适配模板。
- **Innovation-Based Adaptive EKF (`bms_aekf.c`)**：内置静态环形缓冲区（$O(1)$）滑动新息协方差匹配与归一化 $3.2\sigma$ 异常毛刺门控。在突发 85 mV 电压噪声 + 450 mV EMI 尖峰 + 80 mA 电流零偏漂移的极端测控前端退化工况下，将 SOC 估计 RMSE 从标准 EKF 的 **`1.77%`** 降至 **`0.68%`**（误差降低 **`61.7%`**，相对开环安时积分降低 **`90.3%`**）。
- **Dual Public Laboratory Benchmarks**：
  - **McMaster University LG 18650HG2**（25°C UDDS 1 Hz、25°C US06 10 Hz、10°C US06 1 Hz）用于 2-RC ECM 参数辨识（开环端电压拟合 RMSE **`5.66 mV`**）与跨工况/强扰动 SOC 跟踪验证；
  - **NASA PCoE Aging Dataset**（`B0005 / B0006 / B0007 / B0018`）用于增量容量（IC, $dQ/dV$）物理健康因子提取、严格**留一电池交叉验证（LOBO）** SOH 评估与带 **95% 置信区间** 的在线 GPR 剩余寿命（RUL）预测。
- **Automated SIL Regression & Interactive Replay**：`ctypes` 自动校验 C/Python 结构体字节级 ABI 对齐，`pytest` 验证 C99 `float64` 与 Python 参考实现最大偏差 **`9.99e-16`**；配套极简 PyQtGraph 桌面实时示波器上位机与一键 300 DPI 科研出图脚本。

---

## System Architecture 系统架构

```mermaid
flowchart LR
    subgraph Data["1. Dual Public Lab Datasets"]
        D1["McMaster LG 18650HG2<br/>(UDDS 25°C / US06 25°C & 10°C)"]
        D2["NASA PCoE Aging Fleet<br/>(B0005 / B0006 / B0007 / B0018)"]
    end

    subgraph CoreC["2. Zero-Malloc ISO C99 Core"]
        C1["2-RC ECM + 101-pt OCV LUT"]
        C2["Joseph EKF & Ring-Buffer AEKF<br/>(float64 & float32 MCU mode)"]
        C3["CMake / build_c.py -> DLL/SO<br/>+ STM32 HAL Port Template"]
    end

    subgraph SIL["3. Python SIL Verification & Prognostics"]
        S1["Nonlinear LS 2-RC Identification"]
        S2["ctypes SIL Bridge + Sensor Fault Injector"]
        S3["IC (dQ/dV) Physical HI + LOBO GPR/SVR/Ridge"]
        S4["pytest ABI & Parity Gate (< 1e-10)"]
    end

    subgraph Viz["4. Visualization & Oscilloscope"]
        V1["300 DPI Paper Figures (Matplotlib)"]
        V2["Real-Time SIL Oscilloscope (PyQtGraph)"]
    end

    D1 --> S1 --> C1 --> C2 --> C3
    C3 -->|"ctypes"| S2
    D1 --> S2 --> S4
    D2 --> S3
    S2 --> V1
    S2 --> V2
    S3 --> V1
```

---

## Quantitative Benchmark Results 实测实验结果

> 以下全部数据由 `python experiments/run_all_experiments.py` 在本地纯 CPU 环境实测生成，原始 JSON 归档于 [`results/experiment_summary.json`](results/experiment_summary.json)。

### Exp 1 & 2: 2-RC Identification & Dynamic SOC Tracking (McMaster LG 18650HG2)

- **2-RC ECM Identification (`25°C UDDS`, 15,965 samples)**: $R_0 = 19.93\text{ m}\Omega$, $R_1 = 6.60\text{ m}\Omega$ ($\tau_1 = 7.3\text{ s}$), $R_2 = 19.80\text{ m}\Omega$ ($\tau_2 = 66.5\text{ s}$) — Open-loop terminal voltage fit **RMSE = `5.66 mV`**, **MAE = `3.74 mV`**.

| Drive Cycle & Test Condition | Coulomb Counting RMSE | C99 EKF RMSE | C99 AEKF RMSE | C99 AEKF Max Err |
| :--- | :---: | :---: | :---: | :---: |
| **25°C UDDS (1 Hz)** — Nominal Init | 0.03% | 0.46% | **0.16%** | 0.95% |
| **25°C UDDS (1 Hz)** — **-20% Initial Offset** | 19.10% | 0.46% | **0.16%** | 0.92% |
| **25°C US06 (10 Hz)** — Cross-Cycle Nominal | 0.79% | 2.82% | **0.59%** | 1.49% |
| **25°C US06 (10 Hz)** — **-20% Initial Offset** | 20.59% | 2.81% | **0.51%** | 1.92% |
| **10°C US06 (1 Hz)** — Cold Mismatch (-20% Init) | 17.85% | **3.77%** | 3.80% | **9.63%** |

<p align="center">
  <img src="docs/assets/fig1_ecm_identification.png" alt="2-RC Identification" width="900"/>
  <img src="docs/assets/fig2_dynamic_soc_tracking.png" alt="Dynamic SOC Tracking" width="900"/>
</p>

### Exp 3: Instrumentation Fault Robustness (Noise Burst + EMI Spikes + Current Bias)

在 25°C UDDS 全程注入 **85 mV 突发电压噪声（30%~72% 时段）+ 450 mV 随机 EMI 尖峰（1.5% 概率）+ 80 mA 电流传感器零偏**：

| Estimator | SOC RMSE | SOC MAE | Max Abs Error | RMSE Reduction vs EKF |
| :--- | :---: | :---: | :---: | :---: |
| Open-Loop Coulomb Counting | 6.97% | 6.09% | 11.85% | — |
| Standard C99 EKF (Fixed $Q, R$) | 1.77% | 1.32% | 9.59% | Baseline |
| **Adaptive C99 AEKF (Ring-Buffer + Gate)** | **0.68%** | **0.51%** | **2.13%** | **-61.7%** |

<p align="center">
  <img src="docs/assets/fig3_fault_robustness_aekf.png" alt="Fault Robustness EKF vs AEKF" width="880"/>
</p>

### Exp 4: Embedded C99 SIL Parity, Latency & Static RAM Footprint

| Implementation | Precision | Static RAM (`sizeof`) | Mean Latency (`µs/step`) | Speedup vs Python | Max Diff vs Golden Ref |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Python Reference AEKF | `float64` | Dynamic (heap) | 27.74 µs | 1.0× | Golden Reference |
| **C99 EKF** (`tinybms_f64`) | `float64` | 1,872 B (zero malloc) | 0.045 µs | 614× | `< 1e-15` |
| **C99 AEKF** (`tinybms_f64`) | `float64` | 2,464 B (zero malloc) | 0.055 µs | 507× | **`9.99e-16`** |
| **C99 EKF MCU** (`tinybms_f32`) | `float32` | **936 B** (zero malloc) | — | — | — |
| **C99 AEKF MCU** (`tinybms_f32`) | `float32` | **1,236 B** (zero malloc) | **0.046 µs** | **598×** | **`0.0145%` SOC** |

<p align="center">
  <img src="docs/assets/fig4_embedded_c99_benchmark.png" alt="Embedded C99 Benchmark" width="900"/>
</p>

### Exp 5: NASA PCoE IC Physical Features & Leave-One-Battery-Out SOH / RUL

在 `B0005 / B0006 / B0007 / B0018` 上执行严格 **留一电池交叉验证（3 块电芯训练、1 块未见电芯盲测）**：

| Model | Mean LOBO SOH RMSE | Mean LOBO SOH MAE | Mean $R^2$ | B0005 Held-Out RMSE | 95% Uncertainty Band |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | **2.47%** | 2.17% | **0.9287** | 1.52% | — |
| SVR (RBF Kernel) | 3.72% | 2.70% | 0.8349 | 2.39% | — |
| **GPR (Matérn-3/2 + White)** | 2.59% | **1.90%** | 0.8976 | **1.34%** | **Yes (91.6% on B0005)** |

- **Online RUL Forecasting (EOL = 72% rated capacity, detrended WLS + GPR)**: `B0006` true RUL `40` vs pred **`40` cycles** (`|err| = 0`), `B0005` true `41` vs pred `58` cycles (`|err| = 17`), `B0018` true `33` vs pred `52` cycles (`|err| = 19`), with full 95% forecast uncertainty cones.

<p align="center">
  <img src="docs/assets/fig5_nasa_ic_soh_rul.png" alt="NASA IC Evolution, SOH LOBO & RUL Forecast" width="920"/>
</p>

---

## Quick Start 快速上手

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/blush310/TinyBMS-SIL.git
cd TinyBMS-SIL
pip install -e ".[gui,dev]"
```
*(For headless server/CI environments without Qt GUI, `pip install -e ".[dev]"` installs the core SIL & plotting stack only. On Windows without GCC/Clang, `pip install ziglang` provides a zero-setup C99 compiler automatically detected by `core_c/build_c.py`.)*

### 2. Compile C99 Core Libraries (`float64` + `float32`)
```bash
python core_c/build_c.py
```

### 3. Run Automated SIL Parity & Prognostics Regression Tests
```bash
pytest -v
```

### 4. Reproduce All 5 Experiments & 300 DPI Figures
```bash
python experiments/run_all_experiments.py
```
*(Public datasets from McMaster LG 18650HG2 and NASA PCoE are downloaded automatically on first run into `data/raw/`.)*

### 5. Launch the Interactive PyQtGraph Real-Time SIL Oscilloscope
```bash
python src/tinybms/viz/sil_replay_app.py --profile udds_25c
```

---

## Repository Structure 仓库目录结构

```text
TinyBMS-SIL/
├── core_c/                         # Zero-malloc ISO C99 core (CMake + build_c.py + STM32 port)
│   ├── include/                    # bms_types.h, bms_ecm.h, bms_ekf.h
│   ├── src/                        # bms_ecm.c, bms_ekf.c, bms_aekf.c
│   └── ports/stm32_hal_example/    # Reference Cortex-M4F STM32 HAL/INA226 adapter
├── src/tinybms/
│   ├── datasets/                   # McMaster LG 18650HG2 & NASA PCoE standardized loaders
│   ├── identification/             # Joint 2-RC ECM + strictly monotonic OCV-SOC LUT fitter
│   ├── reference/                  # Step-for-step Python golden reference EKF / AEKF
│   ├── sil_bridge/                 # ABI-checked ctypes bridge & sensor fault injector
│   ├── soh_rul/                    # Savitzky-Golay IC (dQ/dV) HI extractor & LOBO GPR/SVR/Ridge
│   └── viz/                        # 300 DPI Matplotlib paper plots & PyQtGraph SIL oscilloscope
├── experiments/                    # One-click reproducible 5-experiment benchmark suite
├── tests/                          # Automated pytest parity, RAM budget & prognostics regression
├── docs/                           # Math derivation, Chinese beginner walkthrough & figures
└── .github/workflows/ci.yml        # GitHub Actions CI (CMake + GCC C99 + pytest)
```

---

## Acknowledgements & Reference Inspiration 开源致谢

- Inspired by the embedded C99 EKF paradigm in [aqjole/EKF_SoC_Estimator](https://github.com/aqjole/EKF_SoC_Estimator), full-stack BMS benchmarks in [sarthakgit123/Battery-State-Estimation-SoC-SoH-RUL](https://github.com/sarthakgit123/Battery-State-Estimation-SoC-SoH-RUL), and real-time scientific visualization via [pyqtgraph/pyqtgraph](https://github.com/pyqtgraph/pyqtgraph).
- Public datasets courtesy of **NASA Prognostics Center of Excellence (PCoE)** and **McMaster University (LG 18650HG2 Drive-Cycle Dataset)** via open community mirrors.

## License

Released under the [MIT License](LICENSE).
