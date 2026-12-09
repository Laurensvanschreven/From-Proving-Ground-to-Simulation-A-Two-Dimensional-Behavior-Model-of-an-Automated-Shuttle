"""Table II: characteristic values, trajectory errors and responses to other road users, per set.

    python -m figures.paper.results_table
"""
import math
import os

import numpy as np

from evaluation.__main__ import rows
from figures.style import OUT_DIR

SETS = (("Calibration (vehicles)", "calibration"), ("Validation (vehicles)", "validation_vehicles"),
        ("Validation (VRUs)", "validation_vrus"))


def fmt(x: float, digits: int, signed: bool) -> str:
    x = round(x, digits) + 0.0           # no negative zero
    s = f"{x:+.{digits}f}" if signed and x != 0 else f"{x:.{digits}f}"
    return s.replace("-", "$-$")


def summary(values: list[float], digits: int, signed: bool = True) -> str:
    """Median [Q1, Q3]; the value alone for one run; a dash for none."""
    v = [x for x in values if x is not None and math.isfinite(x)]
    if not v:
        return "--"
    if len(v) == 1:
        return fmt(v[0], digits, signed)
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return f"{fmt(q2, digits, signed)} [{fmt(q1, digits, signed)}, {fmt(q3, digits, signed)}]"


def column(rs: list[dict]) -> tuple[dict, dict]:
    """Cells and footnote counts of one set."""
    junction = [r for r in rs if r["category"].startswith("intersection")]
    both = [r for r in rs if r["rec_emergency"] and r["sim_emergency"]]
    held = [r["held_speed_diff_mps"] for r in rs if math.isfinite(r["held_speed_diff_mps"])]
    gaps = [r["gap_diff_m"] for r in rs if "gap_diff_m" in r]
    stops = [d for r in rs for d in r["stop_diffs_m"]]
    ttc = [r["sim_ttc_s"] - r["rec_ttc_s"] for r in rs
           if math.isfinite(r["sim_ttc_s"]) and math.isfinite(r["rec_ttc_s"])
           and not (r["sim_collided"] or r["rec_collided"])]
    cells = {
        "runs": str(len(rs)),
        "launch": summary([r.get("launch_diff_mps2") for r in rs], 2),
        "held": summary(held, 2),
        "peak_accel": summary([r.get("peak_accel_diff_mps2") for r in rs], 2),
        "peak_decel": summary([r.get("peak_decel_diff_mps2") for r in rs], 2),
        "ade": summary([r["ade_m"] for r in rs], 2, signed=False),
        "speed": summary([r["speed_rmse_mps"] for r in rs], 2, signed=False),
        "emergency": f"{sum(r['rec_emergency'] == r['sim_emergency'] for r in rs)}/{len(rs)}",
        "onset": summary([r["sim_onset_s"] - r["rec_onset_s"] for r in both], 1),
        "yield": (f"{sum(r['stops_rec'] == r['stops_sim'] for r in junction)}/{len(junction)}"
                  if junction else "--"),
        "gap": summary(gaps, 1),
        "stop": summary(stops, 1),
        "ttc": summary(ttc, 1),
        "collisions": (f"{sum(r['sim_collided'] for r in rs)}/{sum(r['rec_collided'] for r in rs)} "
                       f"({sum(r['sim_collided'] and r['rec_collided'] for r in rs)})"),
    }
    counts = dict(held=len(held), onset=len(both), junction=len(junction), gap=len(gaps),
                  stop=len(stops), ttc=len(ttc))
    return cells, counts


ROWS = (("Number of runs", "runs"),
        (None, "Characteristic values and trajectory errors"),
        (r"$\Delta$launch acceleration [m/s$^2$]", "launch"),
        (r"$\Delta$held speed$^a$ [m/s]", "held"),
        (r"$\Delta$peak acceleration [m/s$^2$]", "peak_accel"),
        (r"$\Delta$peak deceleration [m/s$^2$]", "peak_decel"),
        ("ADE [m]", "ade"),
        ("Speed RMSE [m/s]", "speed"),
        (None, "Responses to other road users"),
        ("Emergency-braking agreement", "emergency"),
        (r"$\Delta$emergency-brake onset$^b$ [s]", "onset"),
        ("Yielding-decision agreement$^c$", "yield"),
        (r"$\Delta$following gap$^d$ [m]", "gap"),
        (r"$\Delta$stop position$^e$ [m]", "stop"),
        (r"$\Delta$2D-TTC$_\mathrm{min}$ [s]", "ttc"),
        ("Collisions, model/recorded (both)", "collisions"))


def main() -> None:
    cols = [column(rows(split)) for _, split in SETS]
    n = lambda key: "/".join(str(c[1][key]) for c in cols)
    lines = [r"\begin{tabular}{@{}l" + "c" * len(SETS) + "@{}}", r"\toprule",
             " & " + " & ".join(name for name, _ in SETS) + r" \\", r"\midrule"]
    for label, key in ROWS:
        if label is None:
            lines += [r"\midrule", rf"\multicolumn{{{len(SETS) + 1}}}{{@{{}}l}}{{\textit{{{key}}}}} \\"]
        else:
            lines.append(f"{label} & " + " & ".join(c[0][key] for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "",
              rf"% a: {n('held')} runs; b: {n('onset')} runs; c: {n('junction')} junction runs; "
              rf"d: {n('gap')} runs; e: {n('stop')} stops; TTC: {n('ttc')} runs"]
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "results_table.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
