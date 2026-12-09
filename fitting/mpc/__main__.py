"""Fit the MPC: python -m fitting.mpc

From the data: the acceleration limits. Closed loop: the cost weights."""
from fitting.mpc.fit import REQUIREMENTS, WEIGHTS, fit, requirements_met
from fitting.write import write_params


def main() -> None:
    result = fit()
    p, per_case = result["params"], result["per_case"]
    met = sum(requirements_met(e) for e in per_case)
    worst = {k: max(e[k] for e in per_case if k in e) for k in REQUIREMENTS}
    print(f"loss {result['loss']:.3f}, requirements met in {met} of {len(per_case)} cases; worst "
          + ", ".join(f"{k} {v:.3f}" for k, v in worst.items()))
    bounds = ("max_accel_mps2", "min_accel_mps2", "max_steer_rate_dps")
    write_params("mpc", {k: round(float(p[k]), 4) for k in WEIGHTS + bounds},
                 {"scales": f"closed loop from zero: differential evolution, then Nelder-Mead, "
                            f"on {len(per_case)} cases, {result['evaluations']} evaluations, "
                            f"loss {result['loss']:.3f}",
                  "max_accel_mps2, min_accel_mps2": "0.1 and 99.9th percentile of the recorded "
                                                    "acceleration",
                  "max_steer_rate_dps": "largest recorded steering-angle rate"})


if __name__ == "__main__":
    main()
