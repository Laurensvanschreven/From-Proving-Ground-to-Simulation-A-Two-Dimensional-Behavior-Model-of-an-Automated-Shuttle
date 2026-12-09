"""Tracking precision against step size and horizon length (cached as JSON)."""
import dataclasses
import json
import os
from multiprocessing import Pool

import numpy as np

from figures.appendix.mpc_horizon.study import END_MARGIN_M, _compute_ms, uniform
from figures.appendix.mpc_horizon.study import WORKERS, cells
from figures.style import OUT_DIR
from figures.appendix.mpc_horizon.study import drive
from shuttle_sim.planning.path.synthetic import PATHS
from shuttle_sim.config import MpcConfig, SimConfig

JSON_PATH = os.path.join(OUT_DIR, "precision_sweep.json")


def run(cell):
    step, horizon, n = cell
    cfg = dataclasses.replace(SimConfig(), mpc=MpcConfig(steps_s=uniform(n, step)))
    runs = [drive(make(), cfg) for make in PATHS.values()]
    lateral = max(np.abs(r.lateral_error_m[r.progress_m < r.progress_m.max() - END_MARGIN_M]).max()
                  for r in runs)
    return dict(step_s=step, horizon_s=horizon, n=n, max_lateral_cm=100 * float(lateral),
                compute_ms=float(np.median(_compute_ms(runs))))


def main() -> None:
    with Pool(WORKERS) as pool:
        out = pool.map(run, cells())
    with open(JSON_PATH, "w") as f:
        json.dump(out, f, indent=1)
    for o in sorted(out, key=lambda o: (o["step_s"], o["horizon_s"])):
        print(o)


if __name__ == "__main__":
    main()
