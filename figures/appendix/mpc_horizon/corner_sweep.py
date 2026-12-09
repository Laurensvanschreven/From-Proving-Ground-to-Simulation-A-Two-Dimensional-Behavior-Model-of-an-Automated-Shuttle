"""Largest distance off the path against corner radius, per horizon (cached as JSON)."""
import dataclasses
import json
import os
from multiprocessing import Pool

import numpy as np

from figures.appendix.mpc_horizon.study import uniform
from figures.appendix.mpc_horizon.study import WORKERS
from figures.style import OUT_DIR
from figures.appendix.mpc_horizon.study import corner_run
from shuttle_sim.config import MpcConfig, SimConfig

HORIZONS = {"0.2 s x 10": (10, 0.2), "0.2 s x 20": (20, 0.2), "0.2 s x 50 (chosen)": (50, 0.2),
            "0.5 s x 20": (20, 0.5)}
RADII_M = tuple(np.round(np.arange(2.0, 6.01, 0.25), 2))
JSON_PATH = os.path.join(OUT_DIR, "corner_sweep.json")


def run(job):
    name, radius = job
    n, step = HORIZONS[name]
    cfg = dataclasses.replace(SimConfig(), mpc=MpcConfig(steps_s=uniform(n, step)))
    r = corner_run(float(radius), slow=True, max_time_s=90.0, cfg=cfg)
    speed = np.array([s.speed for s in r.states])
    return dict(horizon=name, radius_m=float(radius), reached=bool(r.reached_end),
                max_lateral_m=float(np.abs(r.lateral_error_m).max()),
                min_speed_mps=float(speed[20:].min()), time_s=float(r.states[-1].t))


def main() -> None:
    jobs = [(h, r) for h in HORIZONS for r in RADII_M]
    with Pool(WORKERS) as pool:
        out = pool.map(run, jobs)
    with open(JSON_PATH, "w") as f:
        json.dump(out, f, indent=1)
    for o in out:
        print(o)


if __name__ == "__main__":
    main()


def plot(ax=None) -> None:
    """Largest distance off the path against the corner radius, one line per horizon, the
    shuttle's smallest turning radius marked; paper style, one column (or on `ax`)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common.params import load_params
    from figures.style import COLUMN_W, GRID, INK, PLOT_DASH
    with open(JSON_PATH) as f:
        out = json.load(f)
    v = load_params("vehicle")
    r_min = v["wheelbase_m"] / np.tan(np.radians(v["max_steer_deg"]))
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(COLUMN_W, 2.3), layout="constrained")
    colors = {"0.2 s x 10": "#9ec5ea", "0.2 s x 20": "#56b4e9", "0.2 s x 50 (chosen)": "#0072b2",
               "0.5 s x 20": "#e69f00"}
    for name in HORIZONS:
        pts = sorted((o["radius_m"], o["max_lateral_m"]) for o in out if o["horizon"] == name)
        n, step = HORIZONS[name]
        label = f"{n} steps of {step:g} s ({n * step:g} s)" + (", chosen" if "chosen" in name else "")
        ax.plot(*np.array(pts).T, color=colors[name], linewidth=1.6 if "chosen" in name else 1.0,
                marker="o", markersize=2.2, label=label, zorder=3 if "chosen" in name else 2)
    ax.plot([r_min, r_min], [0, 1.0], color=INK, linewidth=0.8, linestyle=PLOT_DASH)
    ax.text(r_min, 1.04, f"smallest turning\nradius {r_min:.2f} m", fontsize=6.5, va="bottom",
            ha="center")
    ax.set_xlim(2.0, 6.0)
    ax.set_ylim(0, 2.2)
    ax.set_xlabel("corner radius (m)")
    ax.set_ylabel("largest distance off the path (m)")
    ax.grid(color=GRID, linewidth=0.5)
    ax.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, handlelength=1.6, fontsize=6.5,
              title="MPC horizon", title_fontsize=7, bbox_to_anchor=(1.0, 1.02))
    if own:
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT_DIR, f"corner_sweep.{ext}"), dpi=300)
