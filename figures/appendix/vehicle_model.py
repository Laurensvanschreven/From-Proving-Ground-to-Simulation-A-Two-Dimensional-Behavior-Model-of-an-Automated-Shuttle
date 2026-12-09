"""Appendix figure: the vehicle model (a) and the fit of its point without side slip (b).

    python -m figures.appendix.vehicle_model
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.appendix import no_slip_fit as fit_plot
from figures.appendix import bicycle_model as model_schematic
from figures.style import OUT_DIR

FIT = "#e0282e"          # the red of the paper's figures


def main() -> None:
    # one column, the schematic above its fit
    w, h_top, h_bottom = 3.45, 2.3, 2.5
    fig = plt.figure(figsize=(w, h_top + h_bottom))
    H = h_top + h_bottom
    top = fig.add_axes([0.0, h_bottom / H, 1.0, h_top / H * 0.97])
    bottom = fig.add_axes([0.16, 0.42 / H, 0.80, (h_bottom - 0.6) / H])
    model_schematic.draw(top, fit_color=FIT)
    fit_plot.draw(bottom, fit_color=FIT)
    fig.text(0.01, 0.995, "(a)", fontweight="bold", va="top")
    fig.text(0.01, (h_bottom - 0.02) / H, "(b)", fontweight="bold", va="top")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"vehicle_model.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
