"""The fit of the point without side slip: slip angle against curvature."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.params import load_params
from fitting.vehicle.fit import fit, samples

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})


def draw(ax, fit_color: str = "black") -> dict:
    """The samples and the fit on `ax`, the fitted line in `fit_color`."""
    runs = samples()
    result = fit()
    kappa = np.concatenate([k for k, _ in runs.values()])
    sin_beta = np.concatenate([s for _, s in runs.values()])
    e, c = result["e"], np.sin(np.radians(result["offset_deg"]))

    # samples, and the fit with its heading bias c
    ax.scatter(kappa, sin_beta, s=1.5, color="0.6", linewidths=0, label="recorded samples")
    x = np.linspace(0.0, kappa.max() * 1.03, 2)
    ax.plot(x, e * x + c, color=fit_color, linewidth=1.2,
            label=f"fit $e\\,\\dot\\psi/v + c$: $e$ = {e:.3f} m, "
                  f"$c$ = {result['offset_deg']:+.2f}°")
    # what the line would be with the no-slip point elsewhere
    half = load_params("vehicle")["wheelbase_m"] / 2
    ax.plot(x, half * x, color="black", linewidth=0.7, linestyle=(0, (4, 2)),
            label=f"rear axle, $e$ = {half:.2f} m")
    ax.plot(x, 0 * x, color="black", linewidth=0.7, linestyle=(0, (1, 1.5)),
            label="$G$, $e$ = 0")
    ax.set_xlim(0.0, x[-1])
    ax.set_ylim(-0.012, half * x[-1] * 1.02)          # just below 0: the e = 0 line shows
    ax.margins(0)
    ax.set_xlabel(r"curvature, $\dot\psi / v = 1/R$ [1/m]")
    ax.set_ylabel(r"sine of slip angle, $\sin\beta$ [-]")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=2.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return result
