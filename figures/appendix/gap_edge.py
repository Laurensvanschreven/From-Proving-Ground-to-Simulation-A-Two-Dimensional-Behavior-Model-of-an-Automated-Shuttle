"""Appendix figure: lower edge of the recorded gap against speed, with the gap laws of standard
car-following models fitted to it.

    python -m figures.appendix.gap_edge
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.params import load_params
from figures.style import OUT_DIR
from figures.style import GROUPS
from fitting.following.__main__ import EDGE_Q, V_FIT, quantile_fit
from fitting.following.samples import moments

BIN_MPS, MIN_BIN = 0.25, 20


def main() -> None:
    from figures.style import COLUMN_W, GRID, INK
    blue = next(c for k, (s, c) in GROUPS.items() if k.startswith("calibration"))
    v0 = load_params("speed_profile")["cruise_kmh"] / 3.6
    allv, allg, _ = moments()

    def edge_bins(x, y, width, start=0.0):
        mids, edge = [], []
        for lo in np.arange(start, x.max(), width):
            m = (x >= lo) & (x < lo + width)
            if m.sum() < MIN_BIN:
                break
            mids.append(lo + width / 2)
            edge.append(np.quantile(y[m], EDGE_Q))
        return np.array(mids), np.array(edge)

    STYLE = {"square root (Wiedemann)": ("#cc79a7", ":"),
             "constant time gap (Newell)": ("#e69f00", "-."),
             "IDM equilibrium": ("#56b4e9", (0, (1, 1))),
             "stopping distance (Gipps)": (INK, "-")}
    fig, pa = plt.subplots(figsize=(COLUMN_W, 3.0), layout="constrained")

    # each law fitted to the lower edge, up to V_FIT
    fit = allv <= V_FIT
    v, g = allv[fit], allg[fit]
    laws = {
        "square root (Wiedemann)": (lambda q, x: q[0] + q[1] * np.sqrt(x), [2, 5]),
        "constant time gap (Newell)": (lambda q, x: q[0] + q[1] * x, [2, 3]),
        "IDM equilibrium": (lambda q, x: (q[0] + q[1] * x) / np.sqrt(np.maximum(1 - (x / v0) ** 4, 1e-3)),
                            [2, 3]),
        "stopping distance (Gipps)": (lambda q, x: q[0] + x ** 2 / (2 * q[1]), [2, 0.3]),
    }
    pa.scatter(allv, allg, s=1.0, color="#a9a8a2", linewidths=0, rasterized=True, zorder=1)
    mids, edge = edge_bins(v, g, BIN_MPS)
    xs = np.linspace(0, V_FIT, 100)
    for name, (f, x0) in laws.items():
        q = quantile_fit(lambda q_: f(q_, v), x0, g)
        col, ls = STYLE[name]
        pa.plot(xs, f(q, xs), color=col, linestyle=ls, linewidth=1.4 if "Gipps" in name else 1.0,
                zorder=3)
        err = np.sqrt(np.mean((f(q, mids) - edge) ** 2))
        print(f"  (a) {name:30s} edge error per bin {err:.2f} m, params {np.round(q, 3)}")
    pa.scatter(mids, edge, s=14, color=blue, zorder=5)
    pa.set_xlim(0, V_FIT + 0.2)
    pa.set_ylim(0, 20)
    pa.set_xlabel("shuttle speed $v$ (m/s)")
    pa.set_ylabel("gap $g$ (m)")

    pa.grid(color=GRID, linewidth=0.5)
    pa.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        pa.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", linestyle="none", color="#a9a8a2", markersize=3,
                          label="every moment with a leader"),
               plt.Line2D([], [], marker="o", linestyle="none", color=blue, markersize=3,
                          label=f"lowest {EDGE_Q:.0%} of the gap per bin")]
    handles += [plt.Line2D([], [], color=c, linestyle=l, linewidth=1.4 if "Gipps" in n else 1.0,
                           label=n) for n, (c, l) in STYLE.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=5.4,
               handlelength=2.4, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"gap_edge.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
