"""Lightweight PyQtGraph real-time Software-in-the-Loop (SIL) replay oscilloscope.

Features:
  - Streams real McMaster LG 18650HG2 drive-cycle frames through the compiled C99 EKF & AEKF DLL
  - Interactive toggles for -20% initial SOC error, sensor noise burst + EMI spikes, and current bias
  - 4 synchronized oscilloscope channels (Voltage/Current, SOC tracking, SOC error, AEKF R_eff)
  - Optional `--record-gif <path>` flag to capture a clean headless demonstration GIF for README/slides
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from tinybms.datasets.loaders import load_lg_hg2_profile
from tinybms.identification.ecm_id import identify_2rc_ecm, load_ecm_json, save_ecm_json
from tinybms.reference.ekf_ref import AEKFConfig, coulomb_counting
from tinybms.sil_bridge.c_bridge import load_native_core
from tinybms.sil_bridge.fault_injector import SensorFaultProfile, inject_sensor_faults

REPO_ROOT = Path(__file__).resolve().parents[3]
PARAMS_CACHE = REPO_ROOT / "results" / "ecm_params_lg_hg2.json"


class SILReplayWindow(QtWidgets.QMainWindow):
    """Minimal real-time oscilloscope window driving the C99 TinyBMS SIL core."""

    def __init__(self, profile: str = "udds_25c") -> None:
        super().__init__()
        self.setWindowTitle("TinyBMS-SIL | Real-Time C99 EKF / AEKF Oscilloscope")
        self.resize(1160, 740)

        self.cycle = load_lg_hg2_profile(profile)
        if PARAMS_CACHE.exists():
            self.params = load_ecm_json(PARAMS_CACHE)
        else:
            id_res = identify_2rc_ecm(load_lg_hg2_profile("udds_25c"))
            save_ecm_json(id_res.params, PARAMS_CACHE)
            self.params = id_res.params
        self.params.q_nom_ah = self.cycle.q_nom_ah

        self.native = load_native_core("f64")
        self.cursor = 0
        self.playing = False
        self.sim: Dict[str, np.ndarray] = {}

        self._build_ui()
        self._recompute_simulation()

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._advance_frame)

    def _build_ui(self) -> None:
        pg.setConfigOptions(antialias=True, background="#0F172A", foreground="#E2E8F0")

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        central.setStyleSheet(
            "QWidget { background-color: #0B1120; color: #E2E8F0; font-family: 'Segoe UI'; }"
            "QPushButton { background-color: #1E293B; border: 1px solid #334155; padding: 5px 12px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #334155; }"
            "QCheckBox { spacing: 6px; padding: 0 6px; }"
        )
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        # Control bar
        bar = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset = QtWidgets.QPushButton("Reset")
        self.btn_reset.clicked.connect(self._reset_cursor)

        self.chk_init_err = QtWidgets.QCheckBox("-20% Init SOC Offset")
        self.chk_init_err.setChecked(True)
        self.chk_init_err.stateChanged.connect(self._recompute_simulation)

        self.chk_noise = QtWidgets.QCheckBox("Voltage Burst + EMI Spikes")
        self.chk_noise.setChecked(True)
        self.chk_noise.stateChanged.connect(self._recompute_simulation)

        self.chk_bias = QtWidgets.QCheckBox("+80 mA Current Bias")
        self.chk_bias.setChecked(True)
        self.chk_bias.stateChanged.connect(self._recompute_simulation)

        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.speed_slider.setRange(5, 120)
        self.speed_slider.setValue(45)
        self.speed_slider.setFixedWidth(120)
        self.lbl_speed = QtWidgets.QLabel("Speed: 45x")
        self.speed_slider.valueChanged.connect(lambda v: self.lbl_speed.setText(f"Speed: {v}x"))

        for w in (
            self.btn_play,
            self.btn_reset,
            self.chk_init_err,
            self.chk_noise,
            self.chk_bias,
            self.lbl_speed,
            self.speed_slider,
        ):
            bar.addWidget(w)
        bar.addStretch()
        layout.addLayout(bar)

        # 2x2 PyQtGraph grid
        grid = pg.GraphicsLayoutWidget()
        layout.addWidget(grid, stretch=1)

        self.p_vi = grid.addPlot(row=0, col=0, title="Measured Terminal Voltage (Corrupted vs Clean)")
        self.p_vi.setLabel("left", "Voltage", units="V")
        self.p_vi.setLabel("bottom", "Time", units="min")
        self.p_vi.showGrid(x=True, y=True, alpha=0.25)
        self.p_vi.addLegend(offset=(10, 10))
        self.c_v_bad = self.p_vi.plot(pen=pg.mkPen("#64748B", width=1.1), name="Sensor V_meas")
        self.c_v_clean = self.p_vi.plot(pen=pg.mkPen("#38BDF8", width=1.6), name="Clean V")

        self.p_soc = grid.addPlot(row=0, col=1, title="SOC Tracking (C99 DLL via ctypes SIL)")
        self.p_soc.setLabel("left", "SOC", units="%")
        self.p_soc.setLabel("bottom", "Time", units="min")
        self.p_soc.showGrid(x=True, y=True, alpha=0.25)
        self.p_soc.addLegend(offset=(10, 10))
        self.c_ref = self.p_soc.plot(pen=pg.mkPen("#F8FAFC", width=2.0), name="True Ref")
        self.c_cc = self.p_soc.plot(pen=pg.mkPen("#94A3B8", width=1.4, style=QtCore.Qt.PenStyle.DotLine), name="Coulomb Count")
        self.c_ekf = self.p_soc.plot(pen=pg.mkPen("#FB923C", width=1.6, style=QtCore.Qt.PenStyle.DashLine), name="C99 EKF")
        self.c_aekf = self.p_soc.plot(pen=pg.mkPen("#2DD4BF", width=2.0), name="C99 AEKF")

        self.p_err = grid.addPlot(row=1, col=0, title="Instantaneous SOC Estimation Error")
        self.p_err.setLabel("left", "SOC Error", units="%")
        self.p_err.setLabel("bottom", "Time", units="min")
        self.p_err.showGrid(x=True, y=True, alpha=0.25)
        self.p_err.addLegend(offset=(10, 10))
        self.c_err_ekf = self.p_err.plot(pen=pg.mkPen("#FB923C", width=1.5), name="EKF Error")
        self.c_err_aekf = self.p_err.plot(pen=pg.mkPen("#2DD4BF", width=1.8), name="AEKF Error")

        self.p_r = grid.addPlot(row=1, col=1, title="AEKF Adaptive Noise Variance R_eff (log10)")
        self.p_r.setLabel("left", "log10(R_eff [V²])")
        self.p_r.setLabel("bottom", "Time", units="min")
        self.p_r.showGrid(x=True, y=True, alpha=0.25)
        self.p_r.addLegend(offset=(10, 10))
        self.c_r_eff = self.p_r.plot(pen=pg.mkPen("#C084FC", width=1.8), name="log10(R_eff)")

        self.status_label = QtWidgets.QLabel("Ready")
        self.status_label.setStyleSheet("color: #94A3B8; font-size: 12px; padding: 2px 4px;")
        layout.addWidget(self.status_label)

    def _recompute_simulation(self) -> None:
        cyc = self.cycle
        fault = SensorFaultProfile(
            v_noise_std_v=0.005 if self.chk_noise.isChecked() else 0.0,
            v_burst_start_frac=0.30,
            v_burst_end_frac=0.72,
            v_burst_std_v=0.080 if self.chk_noise.isChecked() else 0.0,
            v_spike_prob=0.015 if self.chk_noise.isChecked() else 0.0,
            v_spike_amp_v=0.40 if self.chk_noise.isChecked() else 0.0,
            i_bias_a=0.080 if self.chk_bias.isChecked() else 0.0,
            seed=42,
        )
        i_in, v_in = inject_sensor_faults(cyc.current_a, cyc.voltage_v, fault)
        init_soc = max(0.05, float(cyc.soc_ref[0]) - (0.20 if self.chk_init_err.isChecked() else 0.0))

        p0 = (4e-2 if self.chk_init_err.isChecked() else 5e-3, 1e-4, 1e-4)
        q0 = (2e-6, 1e-6, 1e-6)
        r0 = 4e-4
        cfg = AEKFConfig(window_size=30, alpha_r=0.12, alpha_q=0.015, outlier_gate=3.2)

        soc_cc = coulomb_counting(i_in, cyc.dt_s, self.params.q_nom_ah, init_soc)
        res_ekf = self.native.run_ekf(self.params, i_in, v_in, cyc.dt_s, init_soc, p0, q0, r0)
        res_aekf = self.native.run_aekf(self.params, i_in, v_in, cyc.dt_s, init_soc, p0, q0, r0, cfg)

        self.sim = {
            "t_min": cyc.time_s / 60.0,
            "v_clean": cyc.voltage_v,
            "v_bad": v_in,
            "ref": cyc.soc_ref * 100.0,
            "cc": soc_cc * 100.0,
            "ekf": res_ekf["soc"] * 100.0,
            "aekf": res_aekf["soc"] * 100.0,
            "r_eff": np.log10(np.maximum(res_aekf["r_eff"], 1e-9)),
            "us_ekf": float(res_ekf["us_per_step"]),
            "us_aekf": float(res_aekf["us_per_step"]),
        }
        self._reset_cursor()

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        self.btn_play.setText("Pause" if self.playing else "Play")
        if self.playing:
            self.timer.start()
        else:
            self.timer.stop()

    def _reset_cursor(self) -> None:
        self.cursor = min(60, len(self.sim["t_min"]))
        self._render_up_to(self.cursor)

    def _advance_frame(self) -> None:
        step = int(self.speed_slider.value())
        n = len(self.sim["t_min"])
        self.cursor = min(self.cursor + step, n)
        self._render_up_to(self.cursor)
        if self.cursor >= n:
            self._toggle_play()

    def _render_up_to(self, k: int) -> None:
        t = self.sim["t_min"][:k]
        ref = self.sim["ref"][:k]
        ekf = self.sim["ekf"][:k]
        aekf = self.sim["aekf"][:k]

        self.c_v_bad.setData(t, self.sim["v_bad"][:k])
        self.c_v_clean.setData(t, self.sim["v_clean"][:k])
        self.c_ref.setData(t, ref)
        self.c_cc.setData(t, self.sim["cc"][:k])
        self.c_ekf.setData(t, ekf)
        self.c_aekf.setData(t, aekf)
        self.c_err_ekf.setData(t, ekf - ref)
        self.c_err_aekf.setData(t, aekf - ref)
        self.c_r_eff.setData(t, self.sim["r_eff"][:k])

        rmse_ekf = float(np.sqrt(np.mean((ekf - ref) ** 2)))
        rmse_aekf = float(np.sqrt(np.mean((aekf - ref) ** 2)))
        self.status_label.setText(
            f"Profile: {self.cycle.name} | Step: {k}/{len(self.sim['t_min'])} ({t[-1]:.1f} min) | "
            f"RMSE -> EKF: {rmse_ekf:.2f}% , AEKF: {rmse_aekf:.2f}% | "
            f"C99 Core Speed -> EKF: {self.sim['us_ekf']:.2f} µs/step , AEKF: {self.sim['us_aekf']:.2f} µs/step"
        )

    def record_demo_gif(self, out_gif: Path, n_frames: int = 36, duration_ms: int = 120) -> None:
        """Render clean screenshots of progressive SIL playback and export an animated GIF."""
        from PIL import Image

        self.show()
        QtWidgets.QApplication.processEvents()
        total = len(self.sim["t_min"])
        checkpoints = np.linspace(150, total, n_frames, dtype=int)
        frames = []
        for idx in checkpoints:
            self._render_up_to(int(idx))
            QtWidgets.QApplication.processEvents()
            pix = self.grab()
            qimg = pix.toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
            w, h = qimg.width(), qimg.height()
            ptr = qimg.constBits()
            arr = np.frombuffer(ptr, np.uint8).reshape((h, w, 4)).copy()
            img = Image.fromarray(arr, mode="RGBA").convert("RGB")
            img = img.resize((880, int(880 * h / w)), Image.Resampling.BILINEAR)
            img = img.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
            frames.append(img)

        out_gif.parent.mkdir(parents=True, exist_ok=True)
        durations = [duration_ms] * (len(frames) - 1) + [1800]
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
        )
        self.close()


def render_headless_demo_gif(
    profile: str, out_gif: Path, n_frames: int = 38, duration_ms: int = 120
) -> None:
    """Headless dark-theme 4-channel oscilloscope GIF renderer (no GUI display required)."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cyc = load_lg_hg2_profile(profile)
    if PARAMS_CACHE.exists():
        params = load_ecm_json(PARAMS_CACHE)
    else:
        id_res = identify_2rc_ecm(load_lg_hg2_profile("udds_25c"))
        save_ecm_json(id_res.params, PARAMS_CACHE)
        params = id_res.params
    params.q_nom_ah = cyc.q_nom_ah

    native = load_native_core("f64")
    fault = SensorFaultProfile(
        v_noise_std_v=0.005,
        v_burst_start_frac=0.30,
        v_burst_end_frac=0.72,
        v_burst_std_v=0.085,
        v_spike_prob=0.015,
        v_spike_amp_v=0.45,
        i_bias_a=0.080,
        seed=42,
    )
    i_in, v_in = inject_sensor_faults(cyc.current_a, cyc.voltage_v, fault)
    init_soc = max(0.05, float(cyc.soc_ref[0]) - 0.20)
    p0 = (5e-2, 1e-4, 1e-4)
    q0 = (2e-6, 1e-6, 1e-6)
    r0 = 4e-4
    cfg = AEKFConfig(window_size=30, alpha_r=0.10, alpha_q=0.015, outlier_gate=3.2)

    soc_cc = coulomb_counting(i_in, cyc.dt_s, params.q_nom_ah, init_soc) * 100.0
    res_ekf = native.run_ekf(params, i_in, v_in, cyc.dt_s, init_soc, p0, q0, r0)
    res_aekf = native.run_aekf(params, i_in, v_in, cyc.dt_s, init_soc, p0, q0, r0, cfg)

    t_min = cyc.time_s / 60.0
    ref = cyc.soc_ref * 100.0
    ekf = res_ekf["soc"] * 100.0
    aekf = res_aekf["soc"] * 100.0
    r_log = np.log10(np.maximum(res_aekf["r_eff"], 1e-9))
    b0, b1 = float(t_min[int(0.30 * len(t_min))]), float(t_min[int(0.72 * len(t_min))])

    checkpoints = np.linspace(300, len(t_min), n_frames, dtype=int)
    frames = []

    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1120",
            "axes.facecolor": "#0F172A",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#CBD5E1",
            "axes.titlecolor": "#F8FAFC",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "grid.color": "#1E293B",
            "text.color": "#E2E8F0",
            "font.size": 8.5,
        }
    )

    for k in checkpoints:
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), dpi=100)
        fig.suptitle(
            f"TinyBMS-SIL Real-Time Replay ({cyc.name}) | -20% Init Offset + Burst Noise/Spikes + 80 mA Bias",
            fontsize=10.5,
            fontweight="bold",
            color="#38BDF8",
            y=0.98,
        )
        tk = t_min[:k]

        ax = axes[0, 0]
        ax.axvspan(b0, b1, color="#7F1D1D", alpha=0.35)
        ax.plot(tk, v_in[:k], color="#64748B", lw=0.6, alpha=0.85, label="Sensor V_meas")
        ax.plot(tk, cyc.voltage_v[:k], color="#38BDF8", lw=1.1, label="Clean V")
        ax.set_xlim(0, t_min[-1])
        ax.set_ylim(2.6, 4.65)
        ax.set_title("Terminal Voltage (Fault Injected)", fontsize=9.2)
        ax.set_ylabel("Voltage [V]")
        ax.grid(True, alpha=0.5)
        ax.legend(loc="lower left", facecolor="#0F172A", edgecolor="#334155", fontsize=7.5)

        ax = axes[0, 1]
        ax.axvspan(b0, b1, color="#7F1D1D", alpha=0.28)
        ax.plot(tk, ref[:k], color="#F8FAFC", lw=1.6, label="True Ref")
        ax.plot(tk, soc_cc[:k], color="#94A3B8", lw=1.0, ls=":", label="Coulomb Count")
        ax.plot(tk, ekf[:k], color="#FB923C", lw=1.1, ls="--", label="C99 EKF")
        ax.plot(tk, aekf[:k], color="#2DD4BF", lw=1.5, label="C99 AEKF")
        ax.set_xlim(0, t_min[-1])
        ax.set_ylim(0, 105)
        ax.set_title("SOC Tracking (C99 DLL via ctypes SIL)", fontsize=9.2)
        ax.set_ylabel("SOC [%]")
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper right", facecolor="#0F172A", edgecolor="#334155", fontsize=7.5)

        ax = axes[1, 0]
        ax.axvspan(b0, b1, color="#7F1D1D", alpha=0.28)
        ax.plot(tk, ekf[:k] - ref[:k], color="#FB923C", lw=1.0, alpha=0.88, label="EKF Error")
        ax.plot(tk, aekf[:k] - ref[:k], color="#2DD4BF", lw=1.4, label="AEKF Error")
        ax.axhline(0.0, color="#475569", lw=0.8)
        ax.set_xlim(0, t_min[-1])
        ax.set_ylim(-10, 10)
        ax.set_title("Instantaneous SOC Error [%]", fontsize=9.2)
        ax.set_xlabel("Time [min]")
        ax.set_ylabel("Error [%]")
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper right", facecolor="#0F172A", edgecolor="#334155", fontsize=7.5)

        ax = axes[1, 1]
        ax.axvspan(b0, b1, color="#7F1D1D", alpha=0.28)
        ax.plot(tk, r_log[:k], color="#C084FC", lw=1.0, label="log10(R_eff)")
        ax.axhline(np.log10(r0), color="#FB923C", lw=1.0, ls="--", label="Fixed EKF R0")
        ax.set_xlim(0, t_min[-1])
        ax.set_ylim(-5.2, -0.8)
        ax.set_title("AEKF Adaptive Measurement Noise log10(R_eff)", fontsize=9.2)
        ax.set_xlabel("Time [min]")
        ax.set_ylabel("log10(V²)")
        ax.grid(True, alpha=0.5)
        ax.legend(loc="upper right", facecolor="#0F172A", edgecolor="#334155", fontsize=7.5)

        rmse_ekf = float(np.sqrt(np.mean((ekf[:k] - ref[:k]) ** 2)))
        rmse_aekf = float(np.sqrt(np.mean((aekf[:k] - ref[:k]) ** 2)))
        fig.text(
            0.5,
            0.012,
            f"t = {tk[-1]:5.1f} / {t_min[-1]:.1f} min  |  Running RMSE -> EKF: {rmse_ekf:.2f}%  vs  AEKF: {rmse_aekf:.2f}%  |  "
            f"C99 Speed: {res_aekf['us_per_step']:.2f} us/step  (Zero-Malloc)",
            ha="center",
            fontsize=8.6,
            color="#94A3B8",
        )
        fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.94])

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.FASTOCTREE)
        frames.append(img)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    durations = [duration_ms] * (len(frames) - 1) + [2000]
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyBMS-SIL Real-Time Replay App")
    parser.add_argument("--profile", default="udds_25c", choices=["udds_25c", "us06_10c", "us06_25c"])
    parser.add_argument("--record-gif", type=Path, default=None, help="Export demo GIF and exit")
    args = parser.parse_args()

    if args.record_gif is not None:
        render_headless_demo_gif(args.profile, args.record_gif)
        print(f"[sil_replay_app] Saved demo GIF to {args.record_gif}")
        return

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = SILReplayWindow(profile=args.profile)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
