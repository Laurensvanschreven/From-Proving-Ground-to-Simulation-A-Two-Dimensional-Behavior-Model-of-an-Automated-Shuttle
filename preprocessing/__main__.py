"""Build the caches from the raw data: python -m preprocessing"""
from collections import Counter

from common.paths import MAP_CACHE_PATH, SCENARIO_CACHE_DIR
from preprocessing.map.build import build_map_cache
from preprocessing.recordings.pipeline import build_cache


def main() -> None:
    city_map = build_map_cache()
    print(f"map: {len(city_map.lanes)} lanes, {len(city_map.junctions)} junctions, "
          f"{len(city_map.parking_spaces)} parking spaces "
          f"-> {MAP_CACHE_PATH}")
    scenarios, left_out = build_cache(city_map)
    per_split = Counter(s.split for s in scenarios)
    goals = sum(s.goal_from is not None for s in scenarios)
    print(f"scenarios: {per_split['calibration']} calibration, {per_split['validation']} "
          f"validation, {goals} with a goal beyond their own end -> {SCENARIO_CACHE_DIR}")
    for name in left_out:
        print(f"  left out (no launch: already moving when the recording starts): {name}")


if __name__ == "__main__":
    main()
