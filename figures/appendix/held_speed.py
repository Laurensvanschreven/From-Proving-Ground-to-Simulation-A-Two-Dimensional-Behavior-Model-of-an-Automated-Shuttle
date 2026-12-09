"""Appendix figure: held-speed stretches over time, and on the map, per set.

    python -m figures.appendix.held_speed
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.recorded import runs
from figures.style import OUT_DIR
from figures.style import GROUPS
from shuttle_sim.world.agents import ReplayedAgents
from shuttle_sim.world.scenario import load_scenario

SMOOTH_S, HELD_MPS2, MIN_S, MOVING_MPS, SPEED_BIN = 0.5, 0.1, 3.0, 0.5, 0.1
MAP_MARGIN_M = 8.0
# the held speed: viridis without its yellow end (yellow is the validation set's color)
SPEED_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "held", plt.get_cmap("viridis")(np.linspace(0.0, 0.8, 64)))
SPEED_RANGE = (1.0, 5.5)
CRUISE_MPS, PLACE_M, PLACE_MPS = 5.2, 25.0, 0.4
# place-number positions, set by eye: on the map and in (b)
MAP_TAG_OFFSET = {"C": (0, 10), "1": (-6, 11), "2": (0, -12), "3": (0, -12), "4": (12, 6),
                  "5": (0, 11)}
PANEL_TAG_DY = {"3": -0.45}
SIDE_M, BEHIND_M, AHEAD_M = 3.0, 5.0, 30.0   # panel (b): no road user in or beside the path


def stretches(split: str) -> list[dict]:
    names = [r["scenario"] for r in runs(split)]
    out = []
    for name in names:
        sc = load_scenario(name, split)
        e = sc.recorded_ego
        agents = ReplayedAgents(sc.agents)
        t, v = e.t, e.speed
        # acceleration from the speed (the logged one has gaps)
        n = max(int(round(SMOOTH_S / np.median(np.diff(t)))), 1)
        a = np.gradient(np.convolve(v, np.ones(n) / n, mode="same"), t)
        a[:n] = a[-n:] = np.inf                        # the smoothing's edges
        held = (np.abs(a) < HELD_MPS2) & (v > MOVING_MPS)
        i = 0
        while i < len(v):
            if not held[i]:
                i += 1
                continue
            j = i
            while j < len(v) and held[j]:
                j += 1
            if t[j - 1] - t[i] >= MIN_S:
                # interacting: a road user in or beside the path (SIDE_M, BEHIND_M, AHEAD_M)
                near = False
                for k in range(i, j, max(n, 1)):
                    c, s_ = np.cos(e.yaw[k]), np.sin(e.yaw[k])
                    for g in agents.at(float(t[k])):
                        dx, dy = g.pose.x - e.x[k], g.pose.y - e.y[k]
                        along_, side = dx * c + dy * s_, -dx * s_ + dy * c
                        near |= (-BEHIND_M < along_ < AHEAD_M) and abs(side) < SIDE_M
                out.append(dict(name=name, speed=float(np.mean(v[i:j])), dur=float(t[j - 1] - t[i]),
                                t=t[i:j] - t[i], v=v[i:j], near=near,
                                x=np.asarray(e.x[i:j]), y=np.asarray(e.y[i:j])))
            i = j
    return out


def main() -> None:
    """Every held stretch as speed against the time since its start, colored by set: (a) all,
    (b) those with no other road user in or beside its path throughout."""
    from figures.style import COLUMN_W, GRID, INK
    sets = [(label, color, [s for sp in splits for s in stretches(sp)])
            for label, (splits, color) in GROUPS.items()]
    free = [s for label, _, ss in sets if label.startswith("calibration") for s in ss if not s["near"]]
    lo, hi = map_extent(free)
    map_h = COLUMN_W * 0.92 * (hi[1] - lo[1]) / (hi[0] - lo[0])
    fig = plt.figure(figsize=(COLUMN_W, 4.0 + map_h + 0.5), layout="constrained")
    # one grid, so the map's frame lines up with the speed panels' axes
    ax_a, ax_b, mx = fig.subplots(3, 1, height_ratios=[2.0, 2.0, map_h])
    ax_a.sharex(ax_b)
    axes = (ax_a, ax_b)
    places = number_places(free)
    norm = plt.Normalize(*SPEED_RANGE)
    for ax, alone in zip(axes, (False, True)):
        if alone:            # (b): the calibration stretches, colored by held speed as on the map
            for s in free:
                ax.plot(s["t"], s["v"], color=SPEED_CMAP(norm(s["speed"])), linewidth=1.0, zorder=3)
            for tag, members in places:
                ax.text(max(s["t"][-1] for s in members) + 0.3,
                        float(np.median([s["speed"] for s in members])) + PANEL_TAG_DY.get(tag, 0.0), tag, fontsize=6.5,
                        fontweight="bold", va="center", ha="left", color=INK, zorder=6,
                        bbox=dict(boxstyle="circle,pad=0.15", facecolor="white",
                                  edgecolor=INK, linewidth=0.5))
            ax.text(0.98, 0.98, f"calibration, no road user in or beside the path ({len(free)})",
                    transform=ax.transAxes, ha="right", va="top")
        for label, color, ss in ([] if alone else sets):
            ss = [s for s in ss if not s["near"]] if alone else ss
            cal = label.startswith("calibration")
            for k, s in enumerate(ss):
                ax.plot(s["t"], s["v"], color=color, linewidth=0.8 if cal else 0.6,
                        alpha=0.8 if cal else 0.5, zorder=3 if cal else 2,
                        label=label.split(" (")[0] + f" ({len(ss)})" if k == 0 else None)
        ax.set_ylim(0, 6.6 if alone else 6)
        ax.set_ylabel("speed (m/s)")
        ax.grid(color=GRID, linewidth=0.5)
        ax.tick_params(which="both", top=False, right=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if not alone:
            ax.legend(loc="upper right", frameon=False, handlelength=1.4, borderaxespad=0.2,
                      alignment="left", title="all held stretches")
        ax.text(0.01, 0.97, "(b)" if alone else "(a)", transform=ax.transAxes, va="top",
                fontweight="bold")
    axes[1].set_xlim(0, None)
    axes[1].set_xlabel("time since the start of the held stretch (s)")
    ax_a.tick_params(labelbottom=False)
    fig.align_ylabels(axes)
    draw_map(fig, mx, free, lo, hi, places)
    mx.annotate("", xy=(0.92, 0.12), xytext=(0.98, 0.12), xycoords="axes fraction", zorder=9,
                arrowprops=dict(arrowstyle="-|>", color="#2b2b2b", lw=0.9))   # north is left
    mx.text(0.915, 0.12, "N", transform=mx.transAxes, ha="right", va="center", fontsize=7,
            fontweight="bold", zorder=9)
    mx.text(0.01, 0.97, "(c)", transform=mx.transAxes, va="top", fontweight="bold", zorder=9)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"held_speed.{ext}"), dpi=300)


def _turn(x, y):
    """The map turned a quarter anticlockwise, (x, y) -> (-y, x): the long north-south road
    lies across the column."""
    return np.column_stack([-np.asarray(y), np.asarray(x)])


def map_extent(free: list[dict]):
    every = np.vstack([_turn(s["x"], s["y"]) for s in free])
    return every.min(0) - MAP_MARGIN_M, every.max(0) + MAP_MARGIN_M


def number_places(free: list[dict]) -> list[tuple[str, list[dict]]]:
    """The held stretches below cruise, grouped by place (centroids within PLACE_M and speeds
    within PLACE_MPS of a stretch already in the group) and numbered from the fastest; the
    cruise stretches (above CRUISE_MPS) together as "C"."""
    slow = sorted((s for s in free if s["speed"] <= CRUISE_MPS), key=lambda s: -s["speed"])
    groups: list[list[dict]] = []
    for s in slow:
        c = np.array([np.mean(s["x"]), np.mean(s["y"])])
        home = next((g for g in groups if any(
            np.hypot(*(c - [np.mean(m["x"]), np.mean(m["y"])])) < PLACE_M
            and abs(s["speed"] - m["speed"]) < PLACE_MPS for m in g)), None)
        (home.append(s) if home is not None else groups.append([s]))
    cruise = [s for s in free if s["speed"] > CRUISE_MPS]
    return [("C", cruise)] + [(str(k + 1), g) for k, g in enumerate(groups)]


def draw_map(fig, ax, free: list[dict], lo, hi, places=()) -> None:
    """(c): where the calibration runs hold their speed without a road user in or beside the
    path, the stretches on the site map colored by the held speed."""
    from matplotlib.collections import LineCollection
    from matplotlib.transforms import Affine2D
    from figures.style import COLUMN_W
    from figures.appendix.site_overview import draw_site
    from shuttle_sim.world.map import load_map
    draw_site(ax, load_map(), 72 * COLUMN_W / (hi[0] - lo[0]), light=True)
    quarter = Affine2D().rotate_deg(90)
    for artist in ax.patches + ax.lines + ax.collections:
        artist.set_transform(quarter + ax.transData)
    from figures.style import INK
    norm = plt.Normalize(*SPEED_RANGE)
    for tag, members in places:      # the number of each place, beside its stretches
        for s in (members if tag == "C" else members[:1]):
            q = _turn(s["x"], s["y"])
            mid = q[len(q) // 2]
            ax.annotate(tag, mid, xytext=MAP_TAG_OFFSET.get(tag, (0, 10)),
                        textcoords="offset points", fontsize=6.5, fontweight="bold",
                        ha="center", va="center", color=INK, zorder=8,
                        bbox=dict(boxstyle="circle,pad=0.15", facecolor="white", edgecolor=INK,
                                  linewidth=0.5),
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=0, shrinkB=1))
            if tag == "C":
                break                # cruise: one tag is enough
    for s in sorted(free, key=lambda s: -s["speed"]):          # the slow ones on top
        q = _turn(s["x"], s["y"])
        lc = LineCollection([q], colors=[SPEED_CMAP(norm(s["speed"]))],
                            linewidths=3.0, capstyle="butt", zorder=5)
        ax.add_collection(lc)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SPEED_CMAP)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", location="bottom", fraction=0.08,
                      pad=0.02, aspect=40)
    cb.set_label("held speed (m/s)")
    cb.outline.set_visible(False)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="datalim")   # the frame keeps the panels' width
    ax.set_xticks([])
    ax.set_yticks([])


if __name__ == "__main__":
    main()
