"""Model predictive controller: tracks the path and the speed limit (linear time-varying,
one quadratic program per update). Weights are scales: weight = 1 / scale^2."""
import math
import time
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from shuttle_sim.config import MpcConfig, PathConfig
from shuttle_sim.kinematics import arc, traveled
from shuttle_sim.messages import Command, Path, VehicleState
from shuttle_sim.planning.path.progress import index_at_distance, nearest_index

NX = 4   # state: x, y, speed, yaw
NU = 2   # input: acceleration, steering


@dataclass(frozen=True)
class MpcSolution:
    command: Command
    planned_states: np.ndarray   # (N + 1, 4): x, y, speed, yaw over the horizon
    planned_inputs: np.ndarray   # (N, 2): acceleration, steering over the horizon
    speed_slack: np.ndarray      # (N,): how far the plan exceeds the speed limit
    cost_terms: dict[str, float]  # value of each cost term at the solution (empty if not solved)
    solved: bool                 # False: the previous plan was continued
    compute_time_s: float        # wall-clock time of the whole update, set-up and solve
    speed_reference: np.ndarray | None = None  # (N,): the speed asked at the end of each step


def _weight(scale: float) -> float:
    return 1.0 / scale ** 2


_JACOBIAN_STEP = 1e-6   # perturbation for the numerical linearization


def _step(x: np.ndarray, u: np.ndarray, dt: float, wheelbase_m: float,
          stop_at_zero: bool) -> np.ndarray:
    """Exact step of the kinematic bicycle model."""
    speed, yaw = x[2], x[3]
    if stop_at_zero:
        distance, end_speed = traveled(speed, u[0], dt)
    else:
        distance, end_speed = speed * dt + 0.5 * u[0] * dt ** 2, speed + u[0] * dt
    dx, dy, dyaw = arc(yaw, distance, math.tan(u[1]) / wheelbase_m)
    return np.array([x[0] + dx, x[1] + dy, end_speed, yaw + dyaw])


def _linearize(x: np.ndarray, u: np.ndarray, dt: float,
               wheelbase_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x_{t+1} = A x_t + B u_t + c around (x, u), by central differences."""
    def step(xi, ui):
        return _step(xi, ui, dt, wheelbase_m, stop_at_zero=False)

    a = np.empty((NX, NX))
    b = np.empty((NX, NU))
    for i in range(NX):
        e = np.zeros(NX)
        e[i] = _JACOBIAN_STEP
        a[:, i] = (step(x + e, u) - step(x - e, u)) / (2.0 * _JACOBIAN_STEP)
    for i in range(NU):
        e = np.zeros(NU)
        e[i] = _JACOBIAN_STEP
        b[:, i] = (step(x, u + e) - step(x, u - e)) / (2.0 * _JACOBIAN_STEP)
    c = step(x, u) - a @ x - b @ u
    return a, b, c


def follow_profile(s: np.ndarray, profile: np.ndarray, start_m: float, steps: np.ndarray,
                   substep_s: float = 0.05, rise: tuple[float, float] | None = None,
                   v0: float = 0.0, a0: float = 0.0,
                   accel_out: list | None = None) -> np.ndarray:
    """The speed limit followed in time from start_m, at the end of each step. With `rise`
    (rate, jerk): from the shuttle\'s speed v0 and acceleration a0, the acceleration rising at most
    at jerk."""
    w = profile ** 2
    accel = np.gradient(w / 2, s)
    at = float(np.clip(start_m, s[0], s[-1]))
    out = np.empty(len(steps))
    if rise is None:
        v = float(np.sqrt(np.interp(at, s, w)))
        for k, step in enumerate(steps):
            n = max(int(np.ceil(step / substep_s)), 1)
            for _ in range(n):
                at = min(at + v * step / n + 0.5 * np.interp(at, s, accel) * (step / n) ** 2,
                         s[-1])
                v = float(np.sqrt(np.interp(at, s, w)))
            out[k] = v
        return out
    rate, jerk = rise
    v_lim = float(np.sqrt(np.interp(at, s, w)))
    v, a = min(max(v0, 0.0), v_lim), a0
    for k, step in enumerate(steps):
        n = max(int(np.ceil(step / substep_s)), 1)
        dt = step / n
        for _ in range(n):
            on_profile = v >= v_lim - 1e-3
            wanted = float(np.interp(at, s, accel)) if on_profile else max(
                rate, float(np.interp(at, s, accel)))
            a = min(wanted, a + jerk * dt) if wanted > a else wanted
            at = min(at + max(v * dt + 0.5 * a * dt ** 2, 0.0), s[-1])
            v_lim = float(np.sqrt(np.interp(at, s, w)))
            v = min(max(v + a * dt, 0.0), v_lim)
        out[k] = v
        if k == 0 and accel_out is not None:
            accel_out.append(a)
    return out


RECOVER_FROM_MPS = 0.2       # a rise from above this speed is a recovery, not a launch from rest


class Mpc:
    def __init__(self, path: Path, cfg: MpcConfig, path_cfg: PathConfig, params: dict,
                 vehicle_params: dict, control_period_s: float,
                 rise: tuple[float, float] | None = None,
                 recover_jerk: float | None = None) -> None:
        """`rise`: the profile's launch rate and jerk; `recover_jerk`: the jerk of a rise that
        starts while moving."""
        self._path = path
        self._n = n = cfg.horizon_steps
        self._steps = steps = np.asarray(cfg.steps_s)
        self._step_starts = np.r_[0.0, np.cumsum(steps)[:-1]]
        self._control_period_s = control_period_s
        change_time = np.r_[control_period_s, steps[:-1]]
        # cost summed over time, not steps
        stage = np.sqrt(steps / control_period_s)
        change = np.sqrt(control_period_s / change_time)
        self._margin_m = path_cfg.projection_margin_m
        self._wheelbase_m = vehicle_params["wheelbase_m"]
        self._rise = rise
        self._recover_jerk = recover_jerk
        self._rise_jerk = rise[1] if rise is not None else None
        self._ref_accel = 0.0           # the reference's acceleration after its first step
        self._plan = np.zeros((n, NU))
        self._u_prev = np.zeros(NU)

        x = cp.Variable((NX, n + 1))
        u = cp.Variable((NU, n))
        speed_slack = cp.Variable(n, nonneg=True)
        reverse_slack = cp.Variable(n, nonneg=True)
        self._x, self._u, self._speed_slack = x, u, speed_slack

        self._x0 = cp.Parameter(NX)
        self._u_prev_p = cp.Parameter(NU)
        self._a = [cp.Parameter((NX, NX)) for _ in range(n)]
        self._b = [cp.Parameter((NX, NU)) for _ in range(n)]
        self._c = [cp.Parameter(NX) for _ in range(n)]
        self._normal = [cp.Parameter(2) for _ in range(n)]
        self._lateral_target = cp.Parameter(n)
        self._speed_ref = cp.Parameter(n)
        self._speed_limit = cp.Parameter(n)
        self._yaw_ref = cp.Parameter(n)
        self._steer_target = cp.Parameter(n)

        previous_inputs = cp.hstack([cp.reshape(self._u_prev_p, (NU, 1), order="F"), u[:, :-1]])
        du = u - previous_inputs

        lateral_error = cp.hstack([self._normal[t - 1] @ x[0:2, t] - self._lateral_target[t - 1]
                                   for t in range(1, n + 1)])

        def over_time(weights, error):
            return cp.sum_squares(cp.multiply(weights, error))

        self._terms = {
            "lateral": _weight(params["lateral_scale_m"]) * over_time(stage, lateral_error),
            "speed": _weight(params["speed_scale_mps"]) * over_time(
                stage, x[2, 1:] - self._speed_ref),
            "heading": _weight(params["heading_scale_rad"]) * over_time(
                stage, x[3, 1:] - self._yaw_ref),
            "acceleration": _weight(params["accel_scale_mps2"]) * over_time(stage, u[0, :]),
            "steering": _weight(params["steer_scale_rad"]) * over_time(
                stage, u[1, :] - self._steer_target),
            "acceleration change": _weight(params["accel_change_scale_mps2"]) * over_time(
                change, du[0, :]),
            "steering change": _weight(params["steer_change_scale_rad"]) * over_time(
                change, du[1, :]),
            "slack": _weight(params["speed_limit_slack_scale_mps"]) * (
                cp.sum_squares(speed_slack) + cp.sum_squares(reverse_slack)),
        }
        cost = cp.sum(cp.hstack(list(self._terms.values())))

        max_steer_rad = math.radians(vehicle_params["max_steer_deg"])
        constraints = [x[:, 0] == self._x0]
        constraints += [x[:, t + 1] == self._a[t] @ x[:, t] + self._b[t] @ u[:, t] + self._c[t]
                        for t in range(n)]
        constraints += [
            u[0, :] >= params["min_accel_mps2"],
            u[0, :] <= params["max_accel_mps2"],
            cp.abs(u[1, :]) <= max_steer_rad,
            cp.abs(du[1, :]) <= math.radians(params["max_steer_rate_dps"]) * change_time,
            cp.abs(du[0, :]) <= params["max_jerk_mps3"] * change_time,
            x[2, 1:] <= self._speed_limit + speed_slack,
            x[2, 1:] >= -reverse_slack,
        ]
        self._problem = cp.Problem(cp.Minimize(cost), constraints)
        assert self._problem.is_dpp()

    def continue_from(self, command: Command) -> None:
        """Continue as if `command` was the last one applied (a rolling start)."""
        self._u_prev = np.array([command.accel, command.steer])
        self._plan[:] = self._u_prev
        self._ref_accel = command.accel

    def solve(self, state: VehicleState, progress_index: int,
              speed_limit: np.ndarray) -> MpcSolution:
        started = time.perf_counter()
        x0 = np.array([state.x, state.y, state.speed, state.yaw])
        guess = self._shifted_plan()
        predicted = self._rollout(x0, guess)
        index = self._reference_indices(predicted, progress_index)
        self._set_parameters(x0, guess, predicted, index, speed_limit)

        try:
            self._problem.solve(solver=cp.CLARABEL)
            solved = self._problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        except cp.SolverError:
            solved = False

        if solved:
            self._plan = self._u.value.T.copy()
            planned_states = self._x.value.T.copy()
            speed_slack = self._speed_slack.value.copy()
            cost_terms = {name: float(term.value) for name, term in self._terms.items()}
        else:
            self._plan = guess
            planned_states = predicted.T
            speed_slack = np.zeros(self._n)
            cost_terms = {}
        command = Command(accel=float(self._plan[0, 0]), steer=float(self._plan[0, 1]))
        return MpcSolution(command=command, planned_states=planned_states,
                           planned_inputs=self._plan.copy(), speed_slack=speed_slack,
                           cost_terms=cost_terms, solved=solved,
                           speed_reference=self._speed_ref.value.copy(),
                           compute_time_s=time.perf_counter() - started)

    def set_applied(self, command: Command) -> None:
        """The command actually applied (the emergency brake may replace the MPC's)."""
        self._u_prev = np.array([command.accel, command.steer])

    def _shifted_plan(self) -> np.ndarray:
        """The previous plan, one control period later."""
        times = self._step_starts + self._control_period_s
        active = np.searchsorted(self._step_starts, times + 1e-9, side="right") - 1
        return self._plan[np.minimum(active, self._n - 1)]

    def _rollout(self, x0: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """Predicted states (4, N + 1) under `inputs`."""
        states = np.empty((NX, self._n + 1))
        states[:, 0] = x0
        for t in range(self._n):
            states[:, t + 1] = _step(states[:, t], inputs[t], self._steps[t], self._wheelbase_m,
                                     stop_at_zero=True)
        return states

    def _reference_indices(self, predicted: np.ndarray, progress_index: int) -> np.ndarray:
        """Path point nearest each predicted position, searched forward within one step's reach."""
        index = np.empty(self._n + 1, dtype=int)
        index[0] = progress_index
        for t in range(1, self._n + 1):
            reach_m = (max(predicted[2, t - 1], predicted[2, t]) * self._steps[t - 1]
                       + self._margin_m)
            hi = index_at_distance(self._path, index[t - 1], reach_m)
            index[t] = nearest_index(self._path, predicted[0, t], predicted[1, t],
                                     index[t - 1], hi)
        return index

    def _set_parameters(self, x0: np.ndarray, guess: np.ndarray, predicted: np.ndarray,
                        index: np.ndarray, speed_limit: np.ndarray) -> None:
        path = self._path
        self._x0.value = x0
        self._u_prev_p.value = self._u_prev
        for t in range(self._n):
            a, b, c = _linearize(predicted[:, t], guess[t], self._steps[t], self._wheelbase_m)
            self._a[t].value, self._b[t].value, self._c[t].value = a, b, c

        ref = index[1:]
        # path heading unwrapped to the predicted heading
        yaw = path.yaw[ref]
        yaw = yaw + 2.0 * np.pi * np.round((predicted[3, 1:] - yaw) / (2.0 * np.pi))
        normals = np.column_stack([-np.sin(yaw), np.cos(yaw)])
        for k in range(self._n):
            self._normal[k].value = normals[k]
        self._lateral_target.value = normals[:, 0] * path.x[ref] + normals[:, 1] * path.y[ref]
        i = index[0]
        along = ((x0[0] - path.x[i]) * np.cos(path.yaw[i])
                 + (x0[1] - path.y[i]) * np.sin(path.yaw[i]))
        # rise continues from the reference's acceleration, within one period of the applied one, never below 0
        a0 = float(self._u_prev[0])
        rise = self._rise
        if rise is not None:
            if self._ref_accel <= 0.0:          # a new rise
                moving = float(x0[2]) > RECOVER_FROM_MPS and self._recover_jerk is not None
                self._rise_jerk = self._recover_jerk if moving else rise[1]
            rise = (rise[0], self._rise_jerk)
            a0 = min(max(self._ref_accel, a0), a0 + rise[1] * self._control_period_s)
            a0 = max(a0, 0.0)
        accel_out = []
        self._speed_ref.value = follow_profile(path.s, speed_limit, path.s[i] + along, self._steps,
                                               rise=rise, v0=float(x0[2]), a0=a0,
                                               accel_out=accel_out)
        if accel_out:
            self._ref_accel = accel_out[0]
        self._speed_limit.value = np.maximum(speed_limit[ref], self._speed_ref.value)
        self._yaw_ref.value = yaw
        self._steer_target.value = np.arctan(
            path.curvature[index[:-1]] * self._wheelbase_m)
