"""Recorded speed of a run along the planned path."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.geometry import project

WINDOW_M = 10.0
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})


def along(path, xy: np.ndarray) -> np.ndarray:
    """Distance along the path of each point, searched near the previous one."""
    line = np.column_stack([path.x, path.y])
    out, s_prev = [], 0.0
    for p in xy:
        _, s, _ = project(line, p, s_prev - WINDOW_M, s_prev + WINDOW_M)
        out.append(s)
        s_prev = s
    return np.array(out)


