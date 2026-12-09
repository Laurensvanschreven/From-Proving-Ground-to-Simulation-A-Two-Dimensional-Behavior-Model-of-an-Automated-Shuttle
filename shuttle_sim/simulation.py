"""Builds the parts once and runs the time loop."""
from dataclasses import dataclass

from common.params import load_params
from common.scenario import center_ahead_of_reference_m
from shuttle_sim.config import SimConfig
from shuttle_sim.control.controller import Controller, ControlOutput
from shuttle_sim.messages import Command, JunctionApproach, Path, Result
from shuttle_sim.planning.junctions import junction_approaches
from shuttle_sim.planning.path.path_builder import build_path
from shuttle_sim.planning.route.lane_graph import build_lane_graph
from shuttle_sim.planning.route.search import plan_route
from shuttle_sim.planning.route.snap import snap
from shuttle_sim.vehicle.bicycle import Vehicle
from shuttle_sim.world.scenario import load_scenario, split_of
from shuttle_sim.world.world import (MOVING_AT_START_MPS, STOPPED_MPS, World, collision,
                                     load_world, recorded_drive)

PARTS = ("speed_profile", "perception", "following", "outer_area", "junction_check",
         "safety_corridor", "mpc", "vehicle")


def plan_path(city_map, launch, goal, cfg: SimConfig, vehicle_params: dict) -> Path:
    """Global planner: route on the lane graph, then the path along it."""
    graph = build_lane_graph(city_map)
    route = plan_route(graph, snap(graph, launch, cfg.route)[0], snap(graph, goal, cfg.route))
    return build_path(graph, route, launch, goal, cfg.path, cfg.smoothing, vehicle_params,
                      load_params("path"))


def load_all(overrides: dict[str, dict] | None = None) -> dict[str, dict]:
    """Parameters of every part, with `overrides` per part."""
    params = {part: load_params(part) for part in PARTS}
    for part, values in (overrides or {}).items():
        params[part] = params[part] | values
    return params


@dataclass
class Run:
    world: World
    path: Path
    junctions: tuple[JunctionApproach, ...]
    result: Result


def simulate(scenario_name: str, cfg: SimConfig, start_t: float | None = None,
             live_speed: float = 1.0, overrides: dict[str, dict] | None = None,
             split: str | None = None, path: Path | None = None) -> Run:
    """`start_t`: start rolling at this recording time; `path`: drive this path instead of
    planning one."""
    split = split or split_of(scenario_name)
    moving = False
    if start_t is None:
        ego = load_scenario(scenario_name, split).recorded_ego
        if ego.speed[0] > MOVING_AT_START_MPS:
            start_t, moving = float(ego.t[0]), True
    world = load_world(scenario_name, cfg, split=split, start_t=start_t)
    params = load_all(overrides)
    vehicle_params = params["vehicle"]
    if path is None:
        path = plan_path(world.city_map, world.scenario.start, world.scenario.goal, cfg,
                         vehicle_params)
    front_m = center_ahead_of_reference_m(vehicle_params) + vehicle_params["length_m"] / 2
    junctions = junction_approaches(world.city_map, path, params["junction_check"], front_m)
    rolling = start_t is not None
    start_command = Command(world.start_accel, world.start_steer)
    controller = Controller(path, cfg, params, junctions=junctions,
                            v_start=world.start_speed if moving else 0.0,
                            start=world.start if rolling else None,
                            start_command=start_command if rolling else None)
    if rolling:
        controller.warm_up(recorded_drive(world, 1.0 / cfg.rates.control_hz), world.agents.at)
        controller.continue_from(start_command, world.start)
    vehicle = Vehicle(world.start, vehicle_params, speed=world.start_speed, command=start_command)
    view = None
    if cfg.live_view:
        from shuttle_sim.viz.live import LiveView
        view = LiveView(world, path, junctions, live_speed, params, cfg.off)
    result = Result(world.scenario.name)

    dt = 1.0 / cfg.rates.physics_hz
    output: ControlOutput | None = None
    t = 0.0
    while t < cfg.max_time_s:
        state = vehicle.state
        agents = world.agents.at(t)
        controller.sense(t, agents)

        if controller.due(t):
            output = controller.step(state, agents)
            result.states.append(state)
            result.commands.append(output.command)
            result.speed_limits.append(output.speed_limit)
            result.asks.append(output.asks)
            result.checks.append(output.check)
            result.yielding.append(output.yielding)
            if output.emergency:
                result.emergency_times.append(t)
            if not output.solver_ok:
                result.solver_failure_times.append(t)
            hit = collision(state, agents, vehicle_params)
            if hit is not None and result.collision_time is None:
                result.collision_time, result.collided_with = t, hit
            if output.stopped and result.emergency_stop_time is None:
                result.emergency_stop_time = t
            if (output.leader is None or state.speed >= STOPPED_MPS
                    or not world.agents.parked(output.leader, t)):
                result.stopped_behind_time = None
            elif result.stopped_behind_time is None:
                result.stopped_behind_time = t

        # end of run
        if world.goal_reached(state):
            result.reached_goal = True
            break
        if (result.emergency_stop_time is not None
                and t - result.emergency_stop_time >= cfg.after_emergency_stop_s):
            break
        if (result.stopped_behind_time is not None
                and t - result.stopped_behind_time >= cfg.stopped_behind_s):
            break

        vehicle.apply(output.command, dt)
        if view is not None:
            if not view.open:
                break
            view.draw(t, state, agents, output, result)
        t += dt

    if view is not None:
        view.close()
    return Run(world, path, junctions, result)
