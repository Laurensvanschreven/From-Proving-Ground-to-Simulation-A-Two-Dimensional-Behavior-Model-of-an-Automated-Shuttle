"""Appendix table: route repeatability, the width of the band all runs on the same place form.

    python -m figures.appendix.repeatability
"""
import os
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from common.geometry import resample
from figures.recorded import KIND, runs
from figures.style import OUT_DIR

SETS = {"calibration": ("calibration",), "validation": ("validation",)}
STEP_M = 1.0
SAME_ROAD_M = 1.5
DENSE_M = 0.02


def main() -> None:
    lines = ["| set | scenario type | runs | pairs | median [cm] | p90 [cm] | p99 [cm] |",
             "|---|---|---|---|---|---|---|"]
    tex = []
    for set_name, splits in SETS.items():
        groups = defaultdict(list)
        for split in splits:
            for r in runs(split):
                # coarse points to measure from, a dense copy to measure to (sideways distance)
                groups[KIND[r["category"]]].append((resample(r["xy"], STEP_M),
                                                    resample(r["xy"], DENSE_M)))
        everything = []
        for kind in sorted(groups):
            paths = groups[kind]
            d_all, pairs = [], 0
            for i in range(len(paths)):
                for j in range(len(paths)):
                    if i == j:
                        continue
                    d, _ = cKDTree(paths[j][1]).query(paths[i][0])
                    d = d[d < SAME_ROAD_M]
                    if len(d):
                        d_all.append(d)
                        pairs += 1
            if not d_all:
                continue
            d = np.concatenate(d_all) * 100
            everything.append(d)
            row = (set_name, kind, len(paths), pairs // 2, np.median(d), np.percentile(d, 90), np.percentile(d, 99))
            lines.append("| %s | %s | %d | %d | %.1f | %.1f | %.1f |" % row)
            tex.append("%s & %d & %d & %.1f & %.1f & %.1f \\\\" % (kind, len(paths), pairs // 2, *row[4:]))
        d = np.concatenate(everything)
        lines.append(f"| {set_name} | **all** | | | {np.median(d):.1f} | {np.percentile(d, 90):.1f} "
                     f"| {np.percentile(d, 99):.1f} |")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "repeatability.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
