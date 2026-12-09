"""Build only the map cache: python -m preprocessing.map"""
from common.paths import MAP_CACHE_PATH
from preprocessing.map.build import build_map_cache

if __name__ == "__main__":
    city_map = build_map_cache()
    print(f"map: {len(city_map.lanes)} lanes, {len(city_map.junctions)} junctions, "
          f"{len(city_map.parking_spaces)} parking spaces "
          f"-> {MAP_CACHE_PATH}")
