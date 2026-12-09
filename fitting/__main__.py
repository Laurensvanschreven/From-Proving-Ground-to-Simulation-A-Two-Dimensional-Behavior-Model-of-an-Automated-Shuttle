"""Fit every parameter in calibration order: python -m fitting [--from STAGE] [--to STAGE]

Each stage is fitted with the stages before it fixed and writes its values to params/. The caches
are rebuilt where a stage changes what they are built from: the vehicle (scenario cache) and the
added lanes (map cache). The MPC stage takes several hours; the others take minutes.
"""
import argparse
import subprocess
import sys
import time

from common.paths import REPO_ROOT

STAGES = ("vehicle", "added_lanes", "lane_offsets", "speed_profile", "mpc", "safety_corridor",
          "outer_area", "junction_check", "following", "following.spring")
REBUILD_AFTER = ("vehicle", "added_lanes")


def run(module: str) -> None:
    """python -m module, from the repository, stopping at the first failure."""
    print(f"\n== python -m {module}", flush=True)
    start = time.perf_counter()
    subprocess.run([sys.executable, "-m", module], cwd=REPO_ROOT, check=True)
    print(f"== {module}: {(time.perf_counter() - start) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit every parameter in calibration order.")
    parser.add_argument("--from", dest="first", choices=STAGES, default=STAGES[0],
                        help="first stage to fit (default: the first)")
    parser.add_argument("--to", dest="last", choices=STAGES, default=STAGES[-1],
                        help="last stage to fit (default: the last)")
    args = parser.parse_args()
    stages = STAGES[STAGES.index(args.first):STAGES.index(args.last) + 1]
    if not stages:
        raise SystemExit(f"--from {args.first} comes after --to {args.last}")

    try:
        run("preprocessing")
        for stage in stages:
            run(f"fitting.{stage}")
            if stage in REBUILD_AFTER:
                run("preprocessing")
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"stopped: {' '.join(error.cmd[1:])} failed") from None
    print("\ndone; next: python -m evaluation")


if __name__ == "__main__":
    main()
