"""Shared figure style and where figures are written (FIGURES_DIR, default results/figures)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.paths import RESULTS_DIR

OUT_DIR = os.environ.get("FIGURES_DIR", os.path.join(RESULTS_DIR, "figures"))
COLUMN_W = 3.5              # one column, inches
WIDTH = 7.16                # two columns, inches
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3de"
PLOT_DASH = (0, (3.0, 1.6))
MAP_ASPHALT, MAP_PAVEMENT, MAP_GRASS = "#a3a4a7", "#dededc", "#a9c290"
MAP_CURB, MAP_MARKING = "#4a4a48", "#ffffff"
# data sets: label -> (splits, color)
GROUPS = {"calibration (35 runs)": (("calibration",), "#0072b2"),
          "validation, vehicles (10 runs)": (("validation_vehicles",), "#f2c200"),
          "validation, VRUs (27 runs)": (("validation_vrus",), "#e0282e")}


def save(fig, name: str, dpi: int = 300) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=dpi)


plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.8,
                     "pdf.fonttype": 42})
