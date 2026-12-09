"""Appendix figure: top, the braking and acceleration pieces (speed lost or gained over time); bottom,
histograms of every logged acceleration sample of the calibration runs,
positive and negative (as the per-sample histograms of the dataset paper), split by whether
another road user is in or beside the path at that moment.

    python -m figures.appendix.acceleration_samples
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.appendix.acceleration_levels import (AHEAD_M, BEHIND_M, COLOR, NEAR_COLOR, SIDE_M,
                                                  near_other, pieces as accel_pieces)
from fitting.outer_area.levels import pieces as brake_pieces
from figures.style import COLUMN_W, GRID, OUT_DIR
from fitting.replay import calibration_runs
from shuttle_sim.world.agents import ReplayedAgents
from shuttle_sim.world.scenario import load_scenario, split_of

MIN_MPS2 = 0.15         # samples closer to zero than this are left out (as in the dataset paper)
CHECK_EVERY = 5         # samples: how often the road users are checked (20 Hz -> 0.25 s)


def samples() -> tuple[np.ndarray, np.ndarray]:
    """Every finite logged acceleration sample and whether a road user is near at that time."""
    acc, near = [], []
    for name in calibration_runs(with_others=False):
        sc = load_scenario(name, split_of(name))
        e = sc.recorded_ego
        if e.accel is None:
            continue
        flag = np.zeros(len(e.t), bool)
        if sc.agents:
            agents = ReplayedAgents(sc.agents)
            for k in range(0, len(e.t), CHECK_EVERY):
                c, s_ = np.cos(e.yaw[k]), np.sin(e.yaw[k])
                for g in agents.at(float(e.t[k])):
                    dx, dy = g.pose.x - e.x[k], g.pose.y - e.y[k]
                    along, side = dx * c + dy * s_, -dx * s_ + dy * c
                    if -BEHIND_M < along < AHEAD_M and abs(side) < SIDE_M:
                        flag[k:k + CHECK_EVERY] = True
                        break
        ok = np.isfinite(e.accel)
        acc.append(e.accel[ok])
        near.append(flag[ok])
    return np.concatenate(acc), np.concatenate(near)


def main() -> None:
    a, near = samples()
    free = ~near
    names = calibration_runs(with_others=False)
    fig, ((bs, as_), (nx, px)) = plt.subplots(2, 2, figsize=(COLUMN_W, 4.4), layout="constrained")
    for ax, ps, sign in ((bs, brake_pieces(names), -1), (as_, accel_pieces(names), 1)):
        close = [near_other(p["name"], p["t0"], float(p["t"][-1])) for p in ps]
        key = "lost" if sign < 0 else "gained"
        for p, c in sorted(zip(ps, close), key=lambda x: not x[1]):   # free drawn on top
            ax.plot(p["t"], p[key], color=NEAR_COLOR if c else COLOR, linewidth=0.6, alpha=0.5)
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6)
        ax.set_xlabel("time (s)")
        print(f"{'braking' if sign < 0 else 'acceleration'} pieces: {len(ps)}, near {sum(close)}")
    bs.set_ylabel("speed lost (m/s)")
    as_.set_ylabel("speed gained (m/s)")
    for ax, sign, edges in ((nx, -1, np.arange(-6.0, -MIN_MPS2 + 1e-9, 0.1)),
                            (px, 1, np.arange(MIN_MPS2, 0.8 + 1e-9, 0.025))):
        m = sign * a >= MIN_MPS2
        ax.hist([a[m & near], a[m & free]], edges, stacked=True, color=[NEAR_COLOR, COLOR],
                label=[f"road user in or beside the path", f"no road user nearby"])
        ax.set_yscale("log")
        ax.set_xlabel("acceleration (m/s²)")
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        print(f"{'negative' if sign < 0 else 'positive'}: {m.sum()} samples, free "
              f"{(m & free).sum()} median {np.median(a[m & free]):.3f}, near {(m & near).sum()} "
              f"median {np.median(a[m & near]):.3f}")
    nx.set_ylabel("samples")
    for ax in (bs, as_):
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.legend(*px.get_legend_handles_labels(), loc="outside upper center", ncol=2,
               frameon=False, fontsize=6.5, columnspacing=1.0)
    for letter, ax in zip("abcd", (bs, as_, nx, px)):
        ax.text(0.03, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top",
                fontsize=8, fontweight="bold")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"acceleration_samples.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
