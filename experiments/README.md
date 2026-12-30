# Reproducible Benchmark Experiments (`TinyBMS-SIL`)

Run the complete 5-experiment suite end-to-end on CPU in ~30 seconds:

```bash
python experiments/run_all_experiments.py
```

## Included Benchmarks

1. **2-RC ECM & Monotonic OCV-SOC Identification** (`McMaster LG 18650HG2 25°C UDDS`)
2. **Dynamic Tracking & -20% Initial SOC Recovery** (`25°C UDDS 1 Hz`, `25°C US06 10 Hz`, `10°C US06 1 Hz`)
3. **Instrumentation Sensor Fault Robustness** (85 mV burst voltage noise + 450 mV EMI spikes + 80 mA Hall current bias)
4. **Embedded C99 SIL Feasibility** (C99 `f64` vs Python parity, `f32` quantization drift, static RAM footprint, per-step latency)
5. **NASA PCoE Aging Prognostics** (IC $dQ/dV$ health indicators, Leave-One-Battery-Out SOH CV across `B0005/B0006/B0007/B0018`, online GPR RUL with 95% CI)

All figures are saved at 300 DPI to `docs/assets/` and structured metrics are written to `results/experiment_summary.json`.
