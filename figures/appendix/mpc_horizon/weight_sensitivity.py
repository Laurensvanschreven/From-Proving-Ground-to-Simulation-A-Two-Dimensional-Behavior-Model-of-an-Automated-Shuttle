"""Appendix figure: sensitivity of the MPC to each cost weight, scaled x0.25 to x4, on the
calibration runs.

    python -m figures.appendix.mpc_horizon.weight_sensitivity
"""
import json
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.appendix.mpc_horizon.study import WORKERS
from figures.style import OUT_DIR
from common.params import load_params
from fitting.mpc import fit as F
from fitting.mpc.cases import cases, simulate
from shuttle_sim.config import SimConfig
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.map import load_map

FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)          # on the weight
LABELS = {"lateral_scale_m": "lateral position", "heading_scale_rad": "heading",
          "speed_scale_mps": "speed", "accel_scale_mps2": "acceleration",
          "steer_scale_rad": "steering", "accel_change_scale_mps2": "change of acceleration"}
JSON_PATH = os.path.join(OUT_DIR, "weight_sensitivity.json")
_CASES = []


def run(job):
    weight, factor, i = job
    if not _CASES:
        _CASES.extend(cases(build_lane_graph(load_map()), "calibration"))
    p = dict(load_params("mpc"))
    p[weight] = p[weight] / np.sqrt(factor)       # weight x factor = scale / sqrt(factor)
    case = _CASES[i]
    sim = simulate(case, p, noise=False)
    period = 1.0 / SimConfig().rates.control_hz
    e = F.errors(case, sim, period)
    jerk = np.diff(sim["accel"]) / period
    return dict(weight=weight, factor=factor, run=case.name, lateral_cm=100 * e["lateral_max"],
                speed_rms=e["speed_rms"], jerk=float(np.sqrt(np.mean(jerk ** 2))))


def main() -> None:
    n = len(cases(build_lane_graph(load_map()), "calibration"))
    jobs = [(w, f, i) for w in F.WEIGHTS for f in FACTORS for i in range(n)]
    with Pool(WORKERS) as pool:
        out = pool.map(run, jobs)
    with open(JSON_PATH, "w") as fh:
        json.dump(out, fh, indent=1)
    plot(out)


def plot(out=None) -> None:
    from figures.style import COLUMN_W, GRID, INK
    if out is None:
        with open(JSON_PATH) as fh:
            out = json.load(fh)
    cols = ("#0072b2", "#56b4e9", "#009e73", "#e69f00", "#d55e00", "#cc79a7")
    metrics = (("lateral_cm", "off the path (cm)"), ("speed_rms", "speed error (m/s)"),
               ("jerk", "RMS jerk (m/s³)"))
    fig, axes = plt.subplots(3, 1, figsize=(COLUMN_W, 5.0), layout="constrained", sharex=True)
    for w, col in zip(F.WEIGHTS, cols):
        for ax, (k, _) in zip(axes, metrics):
            ys = [np.mean([o[k] for o in out if o["weight"] == w and o["factor"] == f]) for f in FACTORS]
            ax.plot(FACTORS, ys, color=col, marker="o", markersize=2.5, linewidth=1.0,
                    label=LABELS[w] if ax is axes[0] else None)
    for ax, (k, label), letter in zip(axes, metrics, "abc"):
        ax.set_xscale("log")
        ax.set_xticks(FACTORS, [f"{f:g}" for f in FACTORS])
        ax.minorticks_off()
        ax.axvline(1.0, color=INK, linewidth=0.6)
        ax.set_ylim(0, None)
        ax.set_ylabel(label)
        ax.grid(color=GRID, linewidth=0.5)
        ax.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(-0.2, 1.0, f"({letter})", transform=ax.transAxes, fontweight="bold", va="top")
    axes[-1].set_xlabel("weight relative to the fitted value")
    fig.align_ylabels(axes)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, fontsize=6, handlelength=1.6, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"mpc_weights.{ext}"), dpi=300)
    runs = len({o["run"] for o in out})
    print(f"{runs} calibration drives")
    for w in F.WEIGHTS:
        for f in FACTORS:
            rs = [o for o in out if o["weight"] == w and o["factor"] == f]
            print(f"  {LABELS[w]:24s} x{f:<5g} off path {np.mean([o['lateral_cm'] for o in rs]):5.2f} cm  "
                  f"speed {np.mean([o['speed_rms'] for o in rs]):.3f} m/s  jerk {np.mean([o['jerk'] for o in rs]):.3f}")


if __name__ == "__main__":
    main()
