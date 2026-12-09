"""Live view of a run: the map with the shuttle, the other road users and the safety areas, and
speed, acceleration and gap along the path next to the recorded run. Draws only."""
import math
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon
from scipy.spatial import cKDTree

from common.geometry import project
from common.params import load_params
from common.scenario import center_ahead_of_reference_m
from shuttle_sim.control.controller import (FOLLOWING, JUNCTION, PROFILE, SLOWDOWN,
                                            ControlOutput)
from shuttle_sim.messages import AgentState, JunctionApproach, Path, Result, VehicleState
from shuttle_sim.world.world import World

DRIVABLE = ("Driving", "Parking", "Biking")
PAD_M = 15.0
VIEW_M = 50.0                   # the view takes in other road users this close to the path
OTHER_WHEELBASE_M = 3.15        # Nissan Navara
TRAIL_S = 5.0
WHEEL = np.array([[-0.3, -0.12], [0.3, -0.12], [0.3, 0.12], [-0.3, 0.12]])
PARTS = (PROFILE, FOLLOWING, SLOWDOWN, JUNCTION)
PART_COLORS = ("gray", "blue", "orange", "green")   # matplotlib named colors
DISTANCE_ERROR_M = 20.0     # y range of the distance error plot, +- this
REC_SPACING_M = 0.1         # the recorded line for the distance plot: points this far apart
PLOTS = (("speed [km/h]", (0, 25)), ("acceleration [m/s²]", (-5, 2)),
         ("gap to the other vehicle [m]", (0, 40)))


def to_world(x, y, yaw, pts):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c])


def rect(cx, cy, yaw, length, width):
    return to_world(cx, cy, yaw, np.array([[-length / 2, -width / 2], [length / 2, -width / 2],
                                           [length / 2, width / 2], [-length / 2, width / 2]]))


def gap(a: np.ndarray, b: np.ndarray) -> float:
    """Smallest distance between two rectangles' outlines (corners and edge midpoints)."""
    pa, pb = (np.vstack([r, (r + np.roll(r, -1, axis=0)) / 2]) for r in (a, b))
    return float(np.hypot(*(pa[:, None] - pb[None]).transpose(2, 0, 1)).min())


def arc_area(rx, ry, yaw, kappa, front, back, ahead, half):
    """World outline of an area from `back` to `ahead` along the arc from the front bumper."""
    u = np.linspace(back, ahead, 24) + front
    sides = []
    for y in (half, -half):
        if abs(kappa) < 1e-4:
            bx, by = u, np.full_like(u, y)
        else:
            r = 1 / kappa
            bx, by = (r - y) * np.sin(u / r), r - (r - y) * np.cos(u / r)
        sides.append(np.column_stack([bx, by]))
    return to_world(rx, ry, yaw, np.vstack([sides[0], sides[1][::-1]]))


class Car:
    """Outline and wheels of a vehicle; the pose is its reference point."""

    def __init__(self, ax, length, width, wheelbase, color, alpha=1.0, behind=None,
                 wheels=True):
        """`wheels`: False for a pedestrian or cyclist, drawn as its box alone."""
        m = wheelbase / 2 if behind is None else behind
        self._body = np.array([[m - length / 2, -width / 2], [m + length / 2, -width / 2],
                               [m + length / 2, width / 2], [m - length / 2, width / 2]])
        self._wb, self._track = wheelbase, width / 2 - 0.3
        self._axles = (m - wheelbase / 2, m + wheelbase / 2)       # rear, front
        kw = dict(animated=True, alpha=alpha, zorder=7)
        self.outline = ax.add_patch(Polygon(self._body, fill=False, edgecolor=color, lw=1.6, **kw))
        self.wheels = ([ax.add_patch(Polygon(WHEEL, color=color, **kw)) for _ in range(4)]
                       if wheels else [])
        self.star, = ax.plot([], [], "*", color=color, **kw)
        self.artists = [self.outline, *self.wheels, self.star]

    def update(self, rx, ry, yaw, steer):
        self.outline.set_xy(to_world(rx, ry, yaw, self._body))
        k = 0
        kappa = math.tan(steer) / self._wb if self.wheels else 0.0
        for ax_x in self._axles if self.wheels else ():
            ang = math.atan(ax_x * kappa)
            c, s = math.cos(ang), math.sin(ang)
            for side in (-1, 1):
                w = WHEEL @ np.array([[c, s], [-s, c]]) + [ax_x, side * self._track]
                self.wheels[k].set_xy(to_world(rx, ry, yaw, w))
                k += 1
        self.star.set_data([rx], [ry])


class LiveView:
    def __init__(self, world: World, path: Path, junctions: tuple[JunctionApproach, ...] = (),
                 speed: float = 1.0, params: dict | None = None,
                 off: tuple[str, ...] = ()) -> None:
        """`speed`: playback speed, times real time (0: as fast as it draws)."""
        self._world, self._path, self._speed = world, path, speed
        self._junctions = junctions
        veh = load_params("vehicle")
        params = params or {p: load_params(p) for p in ("safety_corridor", "outer_area")}
        self._corridor_p, self._outer_p = params["safety_corridor"], params["outer_area"]
        self._wb, self._len, self._wid = veh["wheelbase_m"], veh["length_m"], veh["width_m"]
        self._behind = center_ahead_of_reference_m(veh)     # body center ahead of the reference
        self._gps_behind = veh["no_slip_behind_gps_m"]      # reference behind the GPS point
        self._front = self._behind + self._len / 2
        self._tree = cKDTree(np.column_stack([path.x, path.y]))
        sc = world.scenario
        self._ego = sc.recorded_ego
        self._ego_yaw = np.unwrap(self._ego.yaw)

        # the recorded run along the planned path, from the start time on
        ego, t0 = self._ego, world.start_t
        keep = ego.t >= t0
        rx = ego.x[keep] - self._gps_behind * np.cos(ego.yaw[keep])
        ry = ego.y[keep] - self._gps_behind * np.sin(ego.yaw[keep])
        rec_s = self._along(rx, ry)
        accel = ego.accel if ego.accel is not None else np.gradient(ego.speed, ego.t)
        rec_gap = [self._nearest_gap(ego.x[k], ego.y[k], self._ego_yaw[k], ego.t[k] - t0)
                   for k in np.flatnonzero(keep)]
        recorded = (ego.speed[keep] * 3.6, accel[keep], np.array(rec_gap))
        # both shuttles along the recorded line
        points = np.column_stack([rx, ry])
        kept = [points[0]]
        for q in points[1:]:
            if math.hypot(*(q - kept[-1])) >= REC_SPACING_M:
                kept.append(q)
        self._rec_line = np.array(kept) if len(kept) > 1 else points[:2]
        self._rec_t = ego.t[keep] - t0
        self._rec_s = self._project_all(points)
        self._sim_on_rec = 0.0

        self._fig = plt.figure(figsize=(16, 9))
        g = self._fig.add_gridspec(5, 2, width_ratios=[1.5, 1], height_ratios=[1, 1, 1, 0.8, 1])
        ax = self._ax = self._fig.add_subplot(g[:, 0])
        self._draw_map(ax)
        self._lines, self._now = [], []
        for i, ((label, lim), rec) in enumerate(zip(PLOTS, recorded)):
            a = self._fig.add_subplot(g[i, 1])
            a.set_xlim(0, path.s[-1])
            a.set_ylim(*lim)
            a.set_ylabel(label, fontsize=9)
            a.grid(alpha=0.3)
            a.plot(rec_s, rec, color="gray", lw=1.5, ls="--", label="recorded")
            line, = a.plot([], [], color="black", lw=1.5, animated=True, label="simulated")
            self._lines.append(line)
            self._now.append(a.axvline(0, color="red", lw=0.8, animated=True))
            if i == 0:
                self._limit, = a.plot([], [], color="purple", lw=1, alpha=0.6, animated=True,
                                      label="speed limit")
                self._reference, = a.plot([], [], color="green", lw=1.5, animated=True,
                                          label="MPC reference")
                self._reference_ahead, = a.plot([], [], color="green", lw=1.5, ls=":",
                                                animated=True, label="MPC reference (horizon)")
                a.legend(fontsize=8, loc="upper right")
        a = self._fig.add_subplot(g[3, 1], sharex=self._lines[0].axes)
        a.set_ylim(0, 25)
        a.set_ylabel("speed limit per\nmodule [km/h]", fontsize=9)
        a.grid(alpha=0.3)
        a.set_xlabel("distance along the path [m]")
        self._asks = [a.plot([], [], color=c, lw=2, animated=True, label=name)[0]
                      for name, c in zip(PARTS, PART_COLORS)]
        self._asks.append(a.plot([], [], color="red", lw=6, solid_capstyle="butt",
                                 animated=True, label="emergency brake")[0])
        a.legend(fontsize=7, loc="upper right", ncol=2)
        self._now.append(a.axvline(0, color="red", lw=0.8, animated=True))
        # simulated minus recorded distance along the recorded drive
        a = self._fig.add_subplot(g[4, 1])
        a.set_xlim(0, max(self._rec_t[-1], 1.0) * 1.05)
        a.set_ylim(-DISTANCE_ERROR_M, DISTANCE_ERROR_M)
        a.axhline(0, color="gray", lw=1.0)
        a.set_xlabel("time [s]")
        a.set_ylabel("distance to\nrecording [m]", fontsize=9)
        a.grid(alpha=0.3)
        self._distance, = a.plot([], [], color="black", lw=1.5, animated=True)
        self._now_t = a.axvline(0, color="red", lw=0.8, animated=True)
        self._fig.tight_layout()

        self._outer = ax.add_patch(Polygon(np.zeros((3, 2)), animated=True, alpha=0.3, zorder=3))
        self._envelope = ax.add_patch(Polygon(np.zeros((3, 2)), animated=True, alpha=0.3, zorder=4))
        self._outer.set_visible("slowdown" not in off)
        self._envelope.set_visible("emergency" not in off)
        self._driven, = ax.plot([], [], "-", color="red", lw=1.5, animated=True, zorder=5)
        self._plan, = ax.plot([], [], "+", color="red", ms=5, animated=True, zorder=6)
        self._ghost = Car(ax, self._len, self._wid, self._wb, "gray", alpha=0.5,
                          behind=self._behind)
        self._shuttle = Car(ax, self._len, self._wid, self._wb, "black", behind=self._behind)
        self._crash, = ax.plot([], [], "X", color="red", markersize=26, markeredgecolor="white",
                               animated=True, zorder=11)
        self._crash_text = ax.text(0, 0, "", color="red", fontsize=14, fontweight="bold",
                                   animated=True, zorder=11, ha="center", va="bottom")
        self._others = {a.agent_id: (Car(ax, a.length_m, a.width_m,
                                         OTHER_WHEELBASE_M if a.kind == "vehicle" else 0.0,
                                         "blue", wheels=a.kind == "vehicle"),
                                     ax.plot([], [], color="blue", lw=1, animated=True, zorder=5)[0])
                        for a in sc.agents}
        self._status = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top", fontsize=10,
                               animated=True, zorder=10,
                               bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
        self._moving = [self._crash, self._crash_text, self._outer, self._envelope, self._driven, self._plan, *self._ghost.artists,
                        *self._shuttle.artists, self._status, *self._lines, *self._now, self._limit,
                        self._reference, self._reference_ahead,
                        *self._asks, self._distance, self._now_t]
        for car, trail in self._others.values():
            self._moving += [*car.artists, trail]

        self._hist = {"s": [], "v": [], "a": [], "gap": [], "limit": [], "x": [], "y": [],
                      "asks": [], "emergency": [], "ref_s": [], "ref": [], "t": []}
        self._frames, self._wall0, self._ms = 0, None, []
        plt.show(block=False)
        self._fig.canvas.draw()
        self._recache()
        self._fig.canvas.mpl_connect("draw_event", self._recache)

    @property
    def open(self) -> bool:
        return plt.fignum_exists(self._fig.number)

    def _recache(self, _=None) -> None:
        self._bg = self._fig.canvas.copy_from_bbox(self._fig.bbox)

    def _project_all(self, points: np.ndarray) -> np.ndarray:
        """Distance along the recorded line of each point, searched near the previous one."""
        out, s = [], 0.0
        for q in points:
            _, s, _ = project(self._rec_line, q, s - 10.0, s + 10.0)
            out.append(s)
        return np.array(out)

    def _along(self, x, y) -> np.ndarray:
        _, i = self._tree.query(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]))
        return self._path.s[i]

    def _nearest_gap(self, cx, cy, yaw, t) -> float:
        own = rect(cx, cy, yaw, self._len, self._wid)
        return min((gap(own, rect(a.pose.x, a.pose.y, a.pose.yaw, a.length_m, a.width_m))
                    for a in self._world.agents.at(t)), default=np.nan)

    def _draw_map(self, ax) -> None:
        city, path, ego = self._world.city_map, self._path, self._ego
        polys, edges = [], []
        for lane in city.lanes.values():
            left, right = np.asarray(lane.left, float), np.asarray(lane.right, float)
            if lane.lane_type in DRIVABLE and len(left) > 1 and len(right) > 1:
                polys.append(np.vstack([left, right[::-1]]))
            edges += [e for e in (left, right) if len(e) > 1]
        polys += [np.asarray(o, float) for j in city.junctions.values() for o in j.outlines]
        ax.set_facecolor("blue")
        ax.add_collection(PolyCollection(polys, facecolor="white", edgecolor="white",
                                         linewidths=0.8))
        ax.add_collection(LineCollection(edges, colors="lightgray", linewidths=0.5))
        ax.plot(path.x, path.y, color="blue", lw=1, zorder=2)
        check = load_params("junction_check")
        up = check["up_m"]
        ax.add_collection(LineCollection([g.line for g in city.gates.values()], colors="dimgray",
                                         linewidths=2, zorder=2))
        for junction in self._junctions:
            front_s = path.s + self._front
            window = ((front_s >= junction.stop_line_s_m - check["check_from_m"])
                      & (front_s <= junction.stop_line_s_m - check["commit_m"]))
            ax.plot(path.x[window] + self._front * np.cos(path.yaw[window]),
                    path.y[window] + self._front * np.sin(path.yaw[window]),
                    color="olive", lw=7, alpha=0.8, solid_capstyle="butt", zorder=2.5)
            for lane in junction.lanes:
                c = lane.centerline
                along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
                zone = ((along >= lane.s_conflict_m - up)
                        & (along <= lane.s_conflict_m + check["down_m"]))
                ax.plot(c[zone, 0], c[zone, 1], color="red", lw=8, alpha=0.15,
                        solid_capstyle="butt", zorder=2)
            if junction.stop_line is not None:
                stripe = junction.stop_line
            else:
                i = min(int(np.searchsorted(path.s, junction.stop_line_s_m)), len(path.s) - 1)
                n = np.array([-math.sin(path.yaw[i]), math.cos(path.yaw[i])])
                stripe = np.array([[path.x[i], path.y[i]]] * 2) + np.outer([-2.2, 2.2], n)
            ax.plot(stripe[:, 0], stripe[:, 1], color="green", lw=3, zorder=3)
        xs, ys = [path.x, ego.x], [path.y, ego.y]
        for agent in self._world.scenario.agents:       # the other road users near the path
            near = self._tree.query(np.column_stack([agent.track.x, agent.track.y]))[0] < VIEW_M
            xs.append(agent.track.x[near])
            ys.append(agent.track.y[near])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        ax.set_xlim(xs.min() - PAD_M, xs.max() + PAD_M)
        ax.set_ylim(ys.min() - PAD_M, ys.max() + PAD_M)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        sc = self._world.scenario
        ax.set_title(sc.name + (f"\nNOTE: {sc.note}" if sc.note else ""), loc="left", fontsize=10,
                     color="red" if sc.note else "black", wrap=True)

    def draw(self, t: float, state: VehicleState, agents: list[AgentState],
             output: ControlOutput, result: Result) -> None:
        """One frame at simulation time t."""
        check, limit, accel = output.check, output.speed_limit, output.command.accel
        asks, emergency, reference = output.asks, output.emergency, output.reference
        flags = ", ".join(name for name, on in (
            ("collision", result.collision_time is not None),
            ("stopped", output.stopped),
            ("emergency brake", output.emergency and not output.stopped),
            ("slowing down", check.outer and not output.emergency), ("yielding", output.yielding),
            ("following", output.leader is not None)) if on)
        plan = output.plan
        self._plan.set_data(plan[:, 0], plan[:, 1])
        if self._wall0 is None:
            self._wall0 = time.perf_counter()
        f0 = time.perf_counter()
        back = self._behind
        cx, cy = state.x + back * math.cos(state.yaw), state.y + back * math.sin(state.yaw)
        _, i = self._tree.query([state.x, state.y])
        kappa, s_now = float(self._path.curvature[i]), float(self._path.s[i])
        v = state.speed
        c, o = self._corridor_p, self._outer_p
        corridor = c["reach_m"] + c["headway_s"] * v + v ** 2 / (2 * c["stopping_decel_mps2"])
        self._envelope.set_xy(arc_area(state.x, state.y, state.yaw, kappa, self._front,
                                       -self._len, corridor, self._wid / 2 + c["beside_m"]))
        self._envelope.set_facecolor("red" if check.corridor else "gray")
        self._outer.set_xy(arc_area(state.x, state.y, state.yaw, kappa, self._front,
                                    -o["behind_m"], o["reach_m"] + o["headway_s"] * v,
                                    self._wid / 2 + o["beside_m"]))
        self._outer.set_facecolor("orange" if check.outer else "gray")
        self._shuttle.update(state.x, state.y, state.yaw, state.steer)
        if result.collision_time is not None and len(self._crash.get_xdata()) == 0:
            cx = state.x + self._behind * math.cos(state.yaw)
            cy = state.y + self._behind * math.sin(state.yaw)
            self._crash.set_data([cx], [cy])
            self._crash_text.set_position((cx, cy + 2.5))
            self._crash_text.set_text("COLLISION")
            self._status.set_color("red")

        tr = t + self._world.start_t
        ego = self._ego
        gx, gy, gyaw = (float(np.interp(tr, ego.t, q)) for q in (ego.x, ego.y, self._ego_yaw))
        back = self._gps_behind
        self._ghost.update(gx - back * math.cos(gyaw), gy - back * math.sin(gyaw), gyaw, 0.0)
        for agent in agents:
            car, trail = self._others[agent.agent_id]
            a = agent.pose
            car.update(a.x - OTHER_WHEELBASE_M / 2 * math.cos(a.yaw),
                       a.y - OTHER_WHEELBASE_M / 2 * math.sin(a.yaw), a.yaw, 0.0)
            track = next(x.track for x in self._world.scenario.agents if x.agent_id == agent.agent_id)
            past = (track.t >= tr - TRAIL_S) & (track.t <= tr)
            trail.set_data(track.x[past], track.y[past])

        h = self._hist
        h["s"].append(s_now)
        h["t"].append(t)
        _, self._sim_on_rec, _ = project(self._rec_line, np.array([state.x, state.y]),
                                         self._sim_on_rec - 10.0, self._sim_on_rec + 10.0)
        if t <= self._rec_t[-1]:
            h.setdefault("err_t", []).append(t)
            h.setdefault("err", []).append(
                self._sim_on_rec - float(np.interp(t, self._rec_t, self._rec_s)))
        h["v"].append(v * 3.6)
        h["a"].append(accel)
        h["limit"].append(limit * 3.6)
        h["gap"].append(self._nearest_gap(cx, cy, state.yaw, t))
        h["x"].append(state.x)
        h["y"].append(state.y)
        self._driven.set_data(h["x"], h["y"])
        for line, key in zip(self._lines, ("v", "a", "gap")):
            line.set_data(h["s"], h[key])
        self._limit.set_data(h["s"], h["limit"])
        if reference is not None:
            stations, speeds = reference
            h["ref_s"].append(float(stations[1]))
            h["ref"].append(float(speeds[1]) * 3.6)
            self._reference.set_data(h["ref_s"], h["ref"])
            self._reference_ahead.set_data(stations, np.asarray(speeds) * 3.6)
        h["asks"].append([asks[name] * 3.6 for name in PARTS])
        h["emergency"].append(emergency)
        rows = np.array(h["asks"])
        for k, line in enumerate(self._asks[:-1]):
            line.set_data(h["s"], np.where(np.isfinite(rows[:, k]), rows[:, k], np.nan))
        self._asks[-1].set_data(h["s"], np.where(h["emergency"], 0.4, np.nan))
        for now in self._now:
            now.set_xdata([s_now, s_now])
        self._distance.set_data(h.get("err_t", []), h.get("err", []))
        self._now_t.set_xdata([t, t])
        ahead = self._sim_on_rec - float(np.interp(t, self._rec_t, self._rec_s))
        v_rec = float(np.interp(tr, ego.t, ego.speed))
        self._status.set_text(f"t = {t:.1f} s\n"
                              f"simulated: {v * 3.6:.1f} km/h, {abs(ahead):.1f} m "
                              f"{'ahead of' if ahead >= 0 else 'behind'} the recording\n"
                              f"recorded: {v_rec * 3.6:.1f} km/h"
                              + (f"\n{flags}" if flags else ""))

        canvas = self._fig.canvas
        canvas.restore_region(self._bg)
        for artist in self._moving:
            artist.axes.draw_artist(artist)
        canvas.blit(self._fig.bbox)
        canvas.flush_events()
        self._ms.append((time.perf_counter() - f0) * 1000)
        self._frames += 1
        if self._speed > 0:
            wait = t / self._speed - (time.perf_counter() - self._wall0)
            if wait > 0:
                time.sleep(wait)

    def close(self) -> None:
        if self._ms:
            print(f"live view: {self._frames} frames, {np.mean(self._ms):.1f} ms per frame on average")
        if self.open:
            plt.show()
