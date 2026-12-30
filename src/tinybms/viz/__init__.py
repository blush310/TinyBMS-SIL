"""Publication-grade Matplotlib plotting and lightweight PyQtGraph SIL replay app."""

from .paper_plots import (
    plot_aekf_fault_robustness,
    plot_dynamic_soc_comparison,
    plot_ecm_identification,
    plot_embedded_benchmark,
    plot_nasa_ic_and_soh_rul,
)

__all__ = [
    "plot_aekf_fault_robustness",
    "plot_dynamic_soc_comparison",
    "plot_ecm_identification",
    "plot_embedded_benchmark",
    "plot_nasa_ic_and_soh_rul",
]
