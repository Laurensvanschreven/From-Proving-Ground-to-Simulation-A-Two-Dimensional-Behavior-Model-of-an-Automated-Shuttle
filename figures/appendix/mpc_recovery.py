"""Appendix figure: the MPC's recovery from a disturbance, on the recovery cases of the MPC fit;
distance to the path over time and when each case settles.

    python -m figures.appendix.mpc_recovery
"""
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.params import load_params
from figures.style import OUT_DIR
from fitting.mpc import fit as F
from fitting.mpc.cases import RECOVERY_S, cases, recovery_cases, simulate
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.world.map import load_map

STYLES = {"0 m 15 deg": ((0, (4, 2)), "on the path, turned 15° away"),
          "0.5 m 0 deg": ("-", "0.5 m beside the path"),
          "0.5 m 15 deg": ((0, (1, 1.2)), "0.5 m beside, turned 15° further away")}
_CASES = []


def _job(i: int) -> dict:
    if not _CASES:
        _CASES.extend(recovery_cases(cases(build_lane_graph(load_map()), "calibration")))
    case = _CASES[i]
    sim = simulate(case, load_params("mpc"), seed=i, duration_s=RECOVERY_S)
    side, _, _ = F._lateral(case, sim)
    return dict(start=case.name.split(" recovery ")[1], t=sim["t"], side=side,
                settle=F.recovery_errors(case, sim)["settle"])


def main() -> None:
    from figures.style import COLUMN_W, GRID, INK
    n = len(recovery_cases(cases(build_lane_graph(load_map()), "calibration")))
    with Pool(8) as pool:
        runs = pool.map(_job, range(n))
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.3), layout="constrained")
    ax.axhspan(-F.SETTLED_M * 100, F.SETTLED_M * 100, color="#e4e3de", lw=0, zorder=0)
    for r in runs:
        ax.plot(r["t"], r["side"] * 100, color=INK, linewidth=0.6, alpha=0.7,
                linestyle=STYLES[r["start"]][0])
    for style, label in STYLES.values():
        ax.plot([], [], color=INK, linewidth=0.9, linestyle=style, label=label)
    settle = np.array([r["settle"] for r in runs])
    ax.set_xlim(0, RECOVERY_S)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("distance to the path (cm)")
    ax.grid(color=GRID, linewidth=0.5)
    ax.tick_params(which="both", top=False, right=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=2.2,
              title=f"{len(runs)} cases at cruise speed", title_fontsize=7, alignment="left")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"mpc_recovery.{ext}"), dpi=300)
    print(f"{len(runs)} cases; settled (within {F.SETTLED_M * 100:.0f} cm and {F.SETTLED_DEG:g} deg) "
          f"after median {np.median(settle):.1f} s, max {settle.max():.1f} s; "
          f"largest distance {max(np.abs(r['side']).max() for r in runs) * 100:.0f} cm")


if __name__ == "__main__":
    main()
