"""Fit the speed profile: python -m fitting.speed_profile"""
import numpy as np

from fitting.speed_profile.fit import drive, fit
from fitting.write import write_params
from shuttle_sim.world.scenario import load_scenario, split_of, usable

ROUND = dict(cruise_kmh=2, plateau_kmh=2, launch_mps2=4, brake_mps2=4, stop_decel_mps2=4,
             start_lead=4, end_lead=4)


def main() -> None:
    names = usable("calibration")
    result = fit([drive(load_scenario(n, split_of(n))) for n in names])
    theta = result["theta"]
    for key, xs in result["groups"].items():
        x = np.array([value for value, _ in xs])
        print(f"{key:16s} median {np.median(x):7.3f}  IQR {np.percentile(x, 25):.3f}-"
              f"{np.percentile(x, 75):.3f}  n {len(x)}")
    write_params("speed_profile",
                 {k: round(theta[k], n) for k, n in ROUND.items()}
                 | {"jerk_mps3": round(theta["launch_onset"], 3)},
                 {"cruise_kmh, plateau_kmh, turn_line": f"held speeds on free stretches, "
                                                         f"{len(names)} calibration runs",
                  "jerk_mps3": "median jerk of the launches from standstill, used for every "
                               "transition"})


if __name__ == "__main__":
    main()
