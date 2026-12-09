"""Appendix figure: the speed error of every run by scenario type (top), and the recorded and
simulated speed of every run with its emergency-brake onsets (below).

    python -m figures.appendix.speed_profiles
"""
import matplotlib.pyplot as plt
import numpy as np

from evaluation.__main__ import rows
from figures.recorded import KIND
from figures.style import INK, MUTED, PLOT_DASH, WIDTH, save

SETS = (("calibration", "Calibration"), ("validation_vehicles", "Validation (vehicles)"), ("validation_vrus", "Validation (VRUs)"))
SET_COLORS = ("#0072b2", "#009e73", "#cc79a7")
SIMULATED = "#0072b2"
SIM_BRAKE, REC_BRAKE = "#ff8c00", "#4a4a48"
COLS = 5
PANEL_H = 0.95              # inches per row of panels
HIGH_MPS = 0.6              # speed errors above this are marked


def panels() -> list[tuple[str, dict]]:
    """(set label, row) of every run, by set, then scenario type, then run."""
    out = []
    for split, label in SETS:
        rs = sorted(rows(split), key=lambda r: (KIND.get(r["category"], r["category"]), r["scenario"]))
        out += [(label, r) for r in rs]
    return out


def summary(ax, runs: list[tuple[str, dict]]) -> None:
    """Speed error of every run per scenario type, worst type on top."""
    kind = lambda r: KIND.get(r["category"], r["category"])
    by_type = {}
    for _, r in runs:
        by_type.setdefault(kind(r), []).append(r["speed_rmse_mps"])
    types = sorted(by_type, key=lambda k: np.median(by_type[k]))
    for i, (_, label) in enumerate(SETS):
        pts = [(r["speed_rmse_mps"], types.index(kind(r)) + (i - 1) * 0.18) for s, r in runs if s == label]
        ax.scatter(*zip(*pts), s=9, color=SET_COLORS[i], alpha=0.85, linewidths=0, label=label)
    for k in types:
        ax.plot(np.median(by_type[k]), types.index(k), "|", color=INK, markersize=9)
    ax.axvline(HIGH_MPS, color=MUTED, linewidth=0.6, linestyle=PLOT_DASH)
    ax.set_yticks(range(len(types)), [f"{k} ({len(by_type[k])})" for k in types], fontsize=6)
    ax.set_xlabel("speed error (m/s); bar: median of the type", fontsize=6)
    ax.set_xlim(0, None)
    ax.tick_params(labelsize=6, length=1.5)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="lower right")


def main() -> None:
    runs = panels()
    n_rows = int(np.ceil(len(runs) / COLS))
    top_h = 2.2
    fig = plt.figure(figsize=(WIDTH, top_h + PANEL_H * n_rows + 0.5), layout="constrained")
    top, grid = fig.subfigures(2, 1, height_ratios=(top_h, PANEL_H * n_rows + 0.5))
    summary(top.subplots(), runs)
    axes = grid.subplots(n_rows, COLS, sharey=True)
    vmax = max(max(r["_rec_v"].max(), r["_sim"][:, 3].max()) for _, r in runs)
    previous = None
    for ax, (label, r) in zip(axes.flat, runs):
        t, sim = r["_t"], r["_sim"]
        ax.plot(t, r["_rec_v"], color=INK, linewidth=0.8, linestyle=PLOT_DASH)
        ax.plot(sim[:, 0], sim[:, 3], color=SIMULATED, linewidth=0.9)
        for onset, color in ((r["rec_onset_s"], REC_BRAKE), (r["sim_onset_s"], SIM_BRAKE)):
            if onset is not None:
                ax.plot(onset, 0, "o", color=color, markersize=3, clip_on=False, zorder=5)
        err = r["speed_rmse_mps"]
        ax.set_title(f"{err:.2f}", fontsize=6, loc="right", pad=2,
                     color="#c0282e" if err > HIGH_MPS else MUTED,
                     fontweight="bold" if err > HIGH_MPS else None)
        name = r["scenario"].split("/")[1]
        title = f"{KIND.get(r['category'], r['category'])} {name.rsplit('_', 1)[-1]}"
        if label != previous:
            title = f"{label}\n{title}"
            previous = label
        ax.set_title(title, fontsize=6, loc="left", pad=2)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(0, vmax * 1.05)
        ax.tick_params(labelsize=5, length=1.5, pad=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("speed (m/s)", fontsize=6)
    handles = [plt.Line2D([], [], color=INK, linestyle=PLOT_DASH, linewidth=0.8, label="recorded"),
               plt.Line2D([], [], color=SIMULATED, linewidth=0.9, label="simulated"),
               plt.Line2D([], [], marker="o", linestyle="none", color=REC_BRAKE, markersize=3,
                          label="recorded emergency brake"),
               plt.Line2D([], [], marker="o", linestyle="none", color=SIM_BRAKE, markersize=3,
                          label="simulated emergency brake"),
               plt.Line2D([], [], linestyle="none",
                          label=f"x: time since launch (s); top right: speed error (m/s), red above {HIGH_MPS}")]
    grid.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=6, handlelength=1.6)
    save(fig, "speed_profiles")
    plt.close(fig)


if __name__ == "__main__":
    main()
