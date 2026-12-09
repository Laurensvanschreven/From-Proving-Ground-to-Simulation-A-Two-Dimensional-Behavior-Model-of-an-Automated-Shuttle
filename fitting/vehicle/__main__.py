"""Fit the vehicle: python -m fitting.vehicle"""
from common.params import load_params
from fitting.vehicle.fit import fit, steering_limit
from fitting.write import write_params


def main() -> None:
    r = fit()
    steer = steering_limit(load_params("vehicle")["wheelbase_m"])
    print(f"no-slip point {r['e']:.3f} m behind the GPS point (95% {r['ci95'][0]:.3f}-"
          f"{r['ci95'][1]:.3f}, {r['n_runs']} runs); steering limit {steer:.1f} deg")
    write_params("vehicle", dict(no_slip_behind_gps_m=round(r["e"], 3),
                                 max_steer_deg=round(steer, 2)),
                 {"no_slip_behind_gps_m": f"slip angle against curvature on {r['n_runs']} runs, "
                                          f"R2 {r['r2']:.2f}",
                  "max_steer_deg": "99.9th percentile of the recorded steering angle"})


if __name__ == "__main__":
    main()
