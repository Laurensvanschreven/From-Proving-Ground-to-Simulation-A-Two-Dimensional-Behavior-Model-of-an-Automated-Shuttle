"""Position along the path, searched only within a window so it never jumps."""
import numpy as np

from shuttle_sim.config import PathConfig
from shuttle_sim.messages import Path


def nearest_index(path: Path, x: float, y: float, lo: int, hi: int) -> int:
    """Index of the path point nearest to (x, y) among indices lo..hi (inclusive)."""
    lo = max(lo, 0)
    hi = min(hi, len(path.s) - 1)
    d2 = (path.x[lo:hi + 1] - x) ** 2 + (path.y[lo:hi + 1] - y) ** 2
    return lo + int(np.argmin(d2))


def index_at_distance(path: Path, index: int, distance_m: float) -> int:
    """Index of the last path point at most `distance_m` beyond (or before) point `index`."""
    return int(np.searchsorted(path.s, path.s[index] + distance_m, side="right")) - 1


class PathProgress:
    """The shuttle's own progress along the path, updated once per control update."""

    def __init__(self, path: Path, cfg: PathConfig) -> None:
        self._path = path
        self._back_m = cfg.projection_back_m
        self._margin_m = cfg.projection_margin_m
        self.index = 0

    @property
    def s(self) -> float:
        return float(self._path.s[self.index])

    def place(self, x: float, y: float, yaw: float) -> int:
        """Put the index at the nearest point whose heading is within 90 degrees of `yaw`, so a
        path that passes itself the other way (a turnaround) is not confused."""
        p = self._path
        same_way = np.cos(p.yaw - yaw) > 0.0
        d2 = np.where(same_way, (p.x - x) ** 2 + (p.y - y) ** 2, np.inf)
        self.index = int(np.argmin(d2))
        return self.index

    def update(self, x: float, y: float, max_travel_m: float) -> int:
        """Move the index to the nearest point within [s - back, s + max_travel + margin]."""
        lo = max(index_at_distance(self._path, self.index, -self._back_m), 0)
        hi = index_at_distance(self._path, self.index, max_travel_m + self._margin_m)
        self.index = nearest_index(self._path, x, y, lo, hi)
        return self.index
