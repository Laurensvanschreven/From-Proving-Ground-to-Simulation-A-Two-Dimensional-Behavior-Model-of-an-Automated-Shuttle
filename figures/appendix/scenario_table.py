"""Appendix table: recorded runs per scenario type and set.

    python -m figures.appendix.scenario_table
"""
import os
from collections import defaultdict

import numpy as np

from figures.recorded import KIND, runs
from figures.style import OUT_DIR

SETS = (("Calibration (vehicles)", ("calibration",)), ("Validation (vehicles)", ("validation_vehicles",)),
        ("Validation (VRUs)", ("validation_vrus",)))


def main() -> None:
    md = ["| set | scenario type | runs | total [min] | median per run [s] | distance [km] | "
          "emergency brakes | collisions |", "|---|---|---|---|---|---|---|---|"]
    tex = []
    for set_name, splits in SETS:
        groups = defaultdict(list)
        for split in splits:
            for r in runs(split):
                groups[KIND[r["category"]]].append(dict(dur=r["duration_s"], dist=r["distance_m"],
                                                        eb=r["emergency"], coll=r["collided"]))
        tex.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{set_name}}}}} \\\\")
        tot = []
        for kind, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            d = np.array([x["dur"] for x in rs])
            row = (len(rs), d.sum() / 60, np.median(d), sum(x["dist"] for x in rs) / 1000,
                   sum(x["eb"] for x in rs), sum(x["coll"] for x in rs))
            tot.append(row)
            md.append(f"| {set_name} | {kind} | {row[0]} | {row[1]:.1f} | {row[2]:.0f} | {row[3]:.2f} | "
                      f"{row[4]} | {row[5]} |")
            tex.append(f"\\quad {kind} & {row[0]} & {row[1]:.1f} & {row[2]:.0f} & {row[3]:.2f} & "
                       f"{row[4]} & {row[5]} \\\\")
        t = np.array(tot)
        md.append(f"| {set_name} | total | {int(t[:, 0].sum())} | {t[:, 1].sum():.1f} | | "
                  f"{t[:, 3].sum():.2f} | {int(t[:, 4].sum())} | {int(t[:, 5].sum())} |")
        tex.append(f"\\quad total & {int(t[:, 0].sum())} & {t[:, 1].sum():.1f} & & {t[:, 3].sum():.2f} & "
                   f"{int(t[:, 4].sum())} & {int(t[:, 5].sum())} \\\\ \\midrule")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "scenario_table.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
