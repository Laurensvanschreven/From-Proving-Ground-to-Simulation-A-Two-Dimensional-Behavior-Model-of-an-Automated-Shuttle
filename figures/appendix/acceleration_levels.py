"""Appendix figure: acceleration pieces, the counterpart of the braking levels figure. Recorded
acceleration of the calibration runs cut into near-linear pieces (the same cut as
fitting/outer_area/levels.py, with the sign flipped), without grouping.

    python -m figures.appendix.acceleration_levels
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.style import COLUMN_W, GRID, INK, OUT_DIR
from fitting.outer_area import levels
from fitting.replay import calibration_runs
from shuttle_sim.world.scenario import load_scenario, split_of

COLOR, NEAR_COLOR = "#0072b2", "#b0afa8"
SIDE_M, BEHIND_M, AHEAD_M = 3.0, 5.0, 30.0   # a road user in or beside the path (held_speed.py)


def near_other(name: str, t0: float, duration: float) -> bool:
    """Whether another road user is in or beside the path at any time during the piece."""
    from shuttle_sim.world.agents import ReplayedAgents
    sc = load_scenario(name, split_of(name))
    if not sc.agents:
        return False
    e, agents = sc.recorded_ego, ReplayedAgents(sc.agents)
    for tt in np.arange(t0, t0 + duration + 1e-9, 0.25):
        k = int(np.argmin(np.abs(e.t - tt)))
        c, s_ = np.cos(e.yaw[k]), np.sin(e.yaw[k])
        for g in agents.at(float(tt)):
            dx, dy = g.pose.x - e.x[k], g.pose.y - e.y[k]
            along, side = dx * c + dy * s_, -dx * s_ + dy * c
            if -BEHIND_M < along < AHEAD_M and abs(side) < SIDE_M:
                return True
    return False


def pieces(names: list[str]) -> list[dict]:
    """Near-linear acceleration pieces: time from their start, speed gained, rate."""
    out = []
    for name in names:
        ego = load_scenario(name, split_of(name)).recorded_ego
        if ego.accel is None:
            continue
        ok = np.isfinite(ego.accel)
        t, v, a = ego.t[ok], ego.speed[ok], ego.accel[ok]
        n = max(int(round(levels.SMOOTH_S / np.median(np.diff(t)))), 1)
        d = np.convolve(a, np.ones(n) / n, mode="same")
        i = 0
        while i < len(t):
            if d[i] <= levels.BRAKING_MPS2:
                i += 1
                continue
            j, total = i + 1, d[i]
            while j < len(t) and d[j] > levels.BRAKING_MPS2:
                mean = total / (j - i)
                if abs(d[j] - mean) > max(levels.PIECE_TOL, levels.PIECE_REL * mean):
                    break
                total += d[j]
                j += 1
            if t[j - 1] - t[i] >= levels.PIECE_MIN_S:
                tt, gained = t[i:j] - t[i], v[i:j] - v[i]
                rate = float(np.polyfit(tt, gained, 1)[0])
                if rate > levels.MIN_RATE_MPS2:
                    out.append(dict(name=name, t0=float(t[i]), t=tt, gained=gained, rate=rate,
                                    duration=float(tt[-1])))
            i = j
    return out


def main() -> None:
    ps = pieces(calibration_runs(with_others=False))
    rates = np.array([p["rate"] for p in ps])
    dur = np.array([p["duration"] for p in ps])
    near = np.array([near_other(p["name"], p["t0"], p["duration"]) for p in ps])
    free = ~near
    print(f"free {free.sum()} median {np.median(rates[free]):.3f}; near {near.sum()} median "
          f"{np.median(rates[near]):.3f}")
    print(f"{len(ps)} pieces from {len({p['name'] for p in ps})} runs; rate median "
          f"{np.median(rates):.3f}; pieces >= 2 s: {(dur >= 2).sum()}, median "
          f"{np.median(rates[dur >= 2]):.3f}")

    fig, (ax, sx, hx) = plt.subplots(3, 1, figsize=(COLUMN_W, 6.0), layout="constrained",
                                     gridspec_kw=dict(height_ratios=(1.6, 1, 1)))
    for p, n_ in zip(ps, near):
        ax.plot(p["t"], p["gained"], color=NEAR_COLOR if n_ else COLOR, linewidth=0.6,
                alpha=0.5, zorder=1 if n_ else 2)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("time since start of piece (s)")
    ax.set_ylabel("speed gained (m/s)")
    for m, color, label in ((near, NEAR_COLOR, f"road user in or beside the path ({near.sum()})"),
                            (free, COLOR, f"no road user nearby ({free.sum()})")):
        sx.scatter(dur[m], rates[m], s=8, color=color, alpha=0.7, edgecolor="none", label=label)
    fig.legend(*sx.get_legend_handles_labels(), loc="outside upper center", ncol=2,
               frameon=False, fontsize=6.5, columnspacing=1.0, handletextpad=0.2)
    bins = np.arange(0.1, 0.625, 0.025)
    hx.hist([rates[near], rates[free]], bins, stacked=True, color=[NEAR_COLOR, COLOR])
    hx.set_xlim(0, 0.6)
    hx.set_xlabel("acceleration of the piece (m/s²)")
    hx.set_ylabel("pieces")
    sx.set_xscale("log")
    sx.set_xticks([0.5, 1, 2, 5, 10])
    sx.set_xticklabels(["0.5", "1", "2", "5", "10"])
    sx.set_ylim(0, 0.6)
    sx.set_xlabel("duration of the piece (s)")
    sx.set_ylabel("acceleration (m/s²)")
    for letter, a_ in zip("abc", (ax, sx, hx)):
        a_.text(0.02, 0.97, f"({letter})", transform=a_.transAxes, ha="left", va="top",
                fontsize=8, fontweight="bold", zorder=20,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    fig.align_ylabels((ax, sx, hx))
    for a in (ax, sx, hx):
        a.grid(color=GRID, linewidth=0.5)
        a.set_axisbelow(True)
        a.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"acceleration_levels.{ext}"), dpi=300)


if __name__ == "__main__":
    main()
