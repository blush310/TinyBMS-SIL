# `core_c` — Zero-Malloc ISO C99 Embedded BMS Estimation Core

Pure ISO C99 implementation of a **2-RC Equivalent Circuit Model**, **Standard EKF (Joseph stabilized form)**, and **Innovation-based Adaptive EKF (AEKF)** with static ring-buffer noise adaptation and outlier gating.

## Key Embedded Properties

- **Zero Dynamic Allocation**: No `malloc`, `calloc`, `realloc`, or `free` anywhere in `core_c/src/`.
- **Strict ISO C99**: Compiles cleanly under `-std=c99 -O2 -Wall -Wextra -Wpedantic` with zero warnings.
- **No Matrix Inversion**: Exploits diagonal $A_k$ and scalar terminal-voltage measurement $V_{t,k}$ for microsecond-level per-step execution.
- **Dual Precision Support**:
  - Default (`float64`): SIL golden-reference verification (`< 1e-15` parity vs Python).
  - `-DBMS_USE_FLOAT32=1`: Cortex-M4F single-precision FPU mode (`936 B` EKF / `1,236 B` AEKF static RAM).

## Build Instructions

### Option A: One-command Python Builder (Windows / Linux / macOS)
```bash
python core_c/build_c.py
```

### Option B: Standard CMake
```bash
# float64 shared library
cmake -S core_c -B core_c/build_cmake -DBMS_BUILD_SHARED=ON
cmake --build core_c/build_cmake

# float32 static library for MCU targets
cmake -S core_c -B core_c/build_mcu -DBMS_BUILD_SHARED=OFF -DBMS_USE_FLOAT32=ON
cmake --build core_c/build_mcu
```

## STM32 Porting Reference

See [`ports/stm32_hal_example/stm32_bms_port.c`](./ports/stm32_hal_example/stm32_bms_port.c) for a ready-to-adapt hardware abstraction adapter showing how to connect an ADC/INA226 front-end and periodic timer interrupt to `bms_aekf_step()`.
