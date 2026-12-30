"""Realistic instrumentation sensor fault injector for SIL robustness benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class SensorFaultProfile:
    """Configurable front-end ADC/shunt sensor fault scenario."""

    v_noise_std_v: float = 0.0             # Baseline white Gaussian voltage noise [V]
    v_burst_start_frac: float = 0.35       # Fractional start of noise burst
    v_burst_end_frac: float = 0.75         # Fractional end of noise burst
    v_burst_std_v: float = 0.0             # Elevated voltage noise std during burst [V]
    v_spike_prob: float = 0.0              # Probability of transient EMI spike per step
    v_spike_amp_v: float = 0.0             # Magnitude of EMI voltage spike [V]
    i_bias_a: float = 0.0                  # Constant Hall/shunt current sensor zero-offset [A]
    i_noise_std_a: float = 0.0             # Gaussian current sensor noise [A]
    seed: int = 42


def inject_sensor_faults(
    currents_a: np.ndarray,
    voltages_v: np.ndarray,
    profile: SensorFaultProfile,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return corrupted (currents_a, voltages_v) arrays without mutating inputs."""
    rng = np.random.default_rng(profile.seed)
    n = len(voltages_v)
    i_corr = np.array(currents_a, dtype=np.float64, copy=True)
    v_corr = np.array(voltages_v, dtype=np.float64, copy=True)

    if profile.v_noise_std_v > 0.0:
        v_corr += rng.normal(0.0, profile.v_noise_std_v, size=n)

    if profile.v_burst_std_v > 0.0:
        s0 = int(np.clip(profile.v_burst_start_frac * n, 0, n))
        s1 = int(np.clip(profile.v_burst_end_frac * n, s0, n))
        v_corr[s0:s1] += rng.normal(0.0, profile.v_burst_std_v, size=(s1 - s0))

    if profile.v_spike_prob > 0.0 and profile.v_spike_amp_v > 0.0:
        mask = rng.random(n) < profile.v_spike_prob
        signs = rng.choice([-1.0, 1.0], size=int(np.sum(mask)))
        v_corr[mask] += signs * profile.v_spike_amp_v

    if profile.i_bias_a != 0.0:
        i_corr += profile.i_bias_a

    if profile.i_noise_std_a > 0.0:
        i_corr += rng.normal(0.0, profile.i_noise_std_a, size=n)

    return i_corr, v_corr
