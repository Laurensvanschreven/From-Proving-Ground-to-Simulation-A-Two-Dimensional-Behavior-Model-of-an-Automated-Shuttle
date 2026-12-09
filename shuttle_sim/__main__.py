"""Run one scenario: python -m shuttle_sim [scenario or recording number] [--live] [--off ...]"""
import argparse
import dataclasses
import re

from shuttle_sim.config import SAFETY_FEATURES, SimConfig
from shuttle_sim.simulation import simulate
from preprocessing.recordings.splits import SPLITS
from shuttle_sim.world.scenario import data_gap, list_scenarios, load_scenario


def run_number(name: str) -> int:
    """The three-digit recording number in a scenario name."""
    found = re.search(r"_(\d{3})(?:_|$)", name.split("/")[1])
    return int(found.group(1)) if found else 10 ** 6


def by_number(number: int, first: str = "calibration") -> tuple[str, str] | None:
    """(scenario, split) of the recording with this number."""
    for split in dict.fromkeys((first, *SPLITS)):
        for name in list_scenarios(split):
            if run_number(name) == number:
                return name, split
    return None


def usable(name: str, split: str) -> bool:
    """In the cache, with its other road user recorded over most of the drive."""
    try:
        return data_gap(load_scenario(name, split)) is None
    except FileNotFoundError:
        return False


def ask_scenario(split: str) -> str:
    """List the split's scenarios and ask for a number."""
    names = sorted((n for n in list_scenarios(split) if usable(n, split)), key=run_number)
    width = max(len(n.split("/")[1]) for n in names)
    for n in names:
        print(f"  {run_number(n):3d}  {n.split('/')[1]:{width}s}  ({n.split('/')[0]})")
    numbers = {run_number(n): n for n in names}
    while True:
        answer = input("recording number: ").strip()
        if answer.isdigit() and int(answer) in numbers:
            return numbers[int(answer)]
        print(f"  not a recording in {split}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate the shuttle in one scenario.")
    parser.add_argument("scenario", nargs="?",
                        help='e.g. "intersection_yield_right/yield_wo_any_object_right_045", or '
                             "just its recording number (45); chosen from a list when left out")
    parser.add_argument("--split", default="calibration", choices=SPLITS,
                        help="the split to list or search first (default calibration)")
    parser.add_argument("--live", action="store_true", help="show the live view")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="live view playback speed, times real time (0: as fast as possible)")
    parser.add_argument("--off", nargs="+", default=[], metavar="FEATURE",
                        choices=SAFETY_FEATURES + ("areas", "all"),
                        help="switch off: " + ", ".join(SAFETY_FEATURES) + ", areas or all")
    parser.add_argument("--start", type=float, default=None,
                        help="start rolling at this time of the recording [s]")
    args = parser.parse_args()

    split = args.split
    if args.scenario and args.scenario.isdigit():
        found = by_number(int(args.scenario), args.split)
        if found is None:
            raise SystemExit(f"no recording numbered {args.scenario}")
        name, split = found
    else:
        name = args.scenario or ask_scenario(split)
    off = (SAFETY_FEATURES if "all" in args.off else
           tuple(dict.fromkeys(f for o in args.off
                               for f in (("emergency", "slowdown") if o == "areas" else (o,)))))
    cfg = dataclasses.replace(SimConfig(), live_view=args.live, off=off)
    if off:
        print("switched off:", ", ".join(off))
    run = simulate(name, cfg, start_t=args.start, live_speed=args.speed, split=split)
    r = run.result
    end = r.states[-1] if r.states else None
    outcome = ("goal reached" if r.reached_goal
               else f"emergency stop at t {r.emergency_stop_time:.1f} s, manual override"
               if r.emergency_stop_time is not None
               else f"stopped behind the vehicle it follows since t {r.stopped_behind_time:.1f} s"
               if r.stopped_behind_time is not None else "goal NOT reached")
    if r.collision_time is not None:
        outcome += f", COLLIDED with {r.collided_with} at t {r.collision_time:.1f} s"
    print(f"{name}: {outcome}" + (f", ended at t {end.t:.1f} s" if end else "")
          + f", {len(r.emergency_times)} control steps emergency braking, "
            f"{len(r.solver_failure_times)} solver failures")


if __name__ == "__main__":
    main()
