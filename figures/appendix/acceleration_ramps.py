"""Appendix figure: every recorded acceleration ramp and its slope, per set.

    python -m figures.appendix.acceleration_ramps
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.style import OUT_DIR
from figures.style import GROUPS
from figures.recorded import runs
from shuttle_sim.world.scenario import load_scenario

RAMP_MIN_ACCEL = 0.10       # m/s²: accelerating above this ...
RAMP_MIN_S = 2.0            # ... for at least this long is a ramp
TRIM_START_S, TRIM_END_S = 1.0, 0.5   # the ends left out of the line fit (onset, levelling off)


def ramps_of(split: str) -> list[dict]:
    used = [r["scenario"] for r in runs(split)]
    out = []
    for name in used:
        ego = load_scenario(name, split).recorded_ego
        if ego.accel is None:
            continue
        ok = np.isfinite(ego.accel)
        t, v, a = ego.t[ok], ego.speed[ok], ego.accel[ok]
        above, i = a > RAMP_MIN_ACCEL, 0
        while i < len(t):
            if not above[i]:
                i += 1
                continue
            j = i
            while j < len(t) and above[j]:
                j += 1
            if t[j - 1] - t[i] >= RAMP_MIN_S:
                keep = (t[i:j] >= t[i] + TRIM_START_S) & (t[i:j] <= t[j - 1] - TRIM_END_S)
                tt, vv = t[i:j], v[i:j]
                if keep.sum() >= 10:
                    tt, vv = tt[keep], vv[keep]
                else:
                    keep = np.ones(j - i, bool)
                slope, intercept = np.polyfit(tt, vv, 1)
                if slope > 0:
                    out.append(dict(name=name, t=t[i:j] + intercept / slope, v=v[i:j],
                                    t0=t[i:j] - t[i], dv=v[i:j] - v[i], core=keep,
                                    slope=float(slope)))
            i = j
    return out


def main() -> None:
    """One column wide, in the paper figures' style (evaluation/paper_figures: fonts, inward ticks,
    light grid, ink colors)."""
    from figures.style import PLOT_DASH
    from figures.style import COLUMN_W, GRID, INK
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.4), layout="constrained")
    stats = {}
    for label, (splits, color) in GROUPS.items():
        ramps = [r for s in splits for r in ramps_of(s)]
        stats[label] = ramps
        z = 3 if label.startswith("calibration") else 4
        for k, r in enumerate(ramps):
            # the whole ramp faint (onset and levelling off), the part the slope is fitted on solid
            ax.plot(r["t0"], r["dv"], color=color, linewidth=0.5, alpha=0.18, zorder=z)
            ax.plot(r["t0"][r["core"]], r["dv"][r["core"]], color=color, linewidth=0.6,
                    alpha=0.6, zorder=z + 0.5,
                    label=(label.split(" (")[0] + f" ({len(ramps)})") if k == 0 else None)
    cal = next(v for k, v in stats.items() if k.startswith("calibration"))
    slopes = np.array([r["slope"] for r in cal])
    rate = float(np.median(slopes))                  # the reference: the calibration ramps' own
    line = np.linspace(0, 12.5, 50)
    ax.plot(line, rate * line, color=INK, linewidth=1.1, linestyle=PLOT_DASH, zorder=6,
            label=f"median slope ({rate:.3f} m/s²)")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.set_xlabel("time since the start of acceleration (s)")
    ax.set_ylabel("speed gained (m/s)")
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    leg = ax.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2,
                    title="acceleration ramps", title_fontsize=7)
    leg._legend_box.align = "left"
    ax.text(0.98, 0.03, f"IQR [{np.percentile(slopes, 25):.3f}, "
            f"{np.percentile(slopes, 75):.3f}] m/s²",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"acceleration_ramps.{ext}"), dpi=300)
    for label, ramps in stats.items():
        s = np.array([r["slope"] for r in ramps])
        print(f"{label}: {len(ramps)} ramps from {len({r['name'] for r in ramps})} runs, median "
              f"slope {np.median(s):.3f} [{np.percentile(s, 25):.3f}, {np.percentile(s, 75):.3f}]")


if __name__ == "__main__":
    main()
