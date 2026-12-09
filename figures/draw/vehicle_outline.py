"""The shuttle as line art traced from a top view (shuttle_top.png), for drawing."""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

IMAGE = os.path.join(os.path.dirname(__file__), "shuttle_top.png")
BODY_PX = (20, 465)        # columns of shuttle_top.png where the body (no mirrors) is
PAD_PX = 10                # empty border, so the outline closes at the crop


def _masks() -> tuple[np.ndarray, np.ndarray]:
    """(body, windows) of the padded image, front up."""
    top = np.pad(plt.imread(IMAGE), ((PAD_PX, PAD_PX), (PAD_PX, PAD_PX), (0, 0)))
    body = ndimage.binary_fill_holes(top[..., 3] > 0.5)
    dark = ndimage.binary_opening((top[..., :3].mean(axis=2) < 0.35) & body, iterations=4)
    labels, n = ndimage.label(dark)
    sizes = ndimage.sum(dark, labels, range(1, n + 1))
    windows = np.isin(labels, 1 + np.flatnonzero(sizes > 0.01 * body.sum()))
    return body, windows


def draw_outline(ax, center: tuple[float, float], length: float, width: float,
                 heading: str = "up", lw: float = 0.6, zorder: float = -1,
                 fill: str | None = None, color: str = "black", linestyle: str = "solid",
                 transform=None, windows_on: bool = True) -> None:
    """Draw the vehicle centered at center, heading up or right; optional fill, line style,
    transform and windows."""
    body, windows = _masks()
    rows, cols = body.shape
    px_w = width / (BODY_PX[1] - BODY_PX[0])
    px_l = length / (rows - 2 * PAD_PX)
    left = width / 2 + (BODY_PX[0] + PAD_PX) * px_w            # to the vehicle's left side
    right = width / 2 + (cols - 2 * PAD_PX - BODY_PX[1] + PAD_PX) * px_w
    half_l = length / 2 + PAD_PX * px_l
    cx, cy = center
    if heading == "up":
        extent = (cx - left, cx + right, cy - half_l, cy + half_l)
    elif heading == "right":            # turned clockwise: the front to +x, the left side to +y
        body, windows = np.rot90(body, k=-1), np.rot90(windows, k=-1)
        extent = (cx - half_l, cx + half_l, cy - right, cy + left)
    else:
        raise ValueError(heading)
    grid = dict(extent=extent, origin="upper")
    if transform is not None:
        grid["transform"] = transform
    smooth_body = ndimage.gaussian_filter(body.astype(float), 3)
    if fill is not None:
        ax.contourf(smooth_body, levels=[0.5, 2.0], colors=[fill], zorder=zorder - 0.01, **grid)
    if lw > 0:
        ax.contour(smooth_body, levels=[0.5], colors=color, linewidths=lw, zorder=zorder,
                   linestyles=linestyle, **grid)
    if not windows_on:
        return
    ax.contour(ndimage.gaussian_filter(windows.astype(float), 3), levels=[0.5], colors="0.5",
               linewidths=lw * 0.6, zorder=zorder, **grid)
