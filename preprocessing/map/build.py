"""Build the map cache from the GeoJSON, with the added lanes."""
from common import cache
from common.map_format import CityMap
from common.paths import MAP_CACHE_PATH, MAP_PATH
from preprocessing.map.added_lanes import ADDED_LANES_PATH, add_lanes, load_added
from preprocessing.map.read import read_map

MAP_FORMAT_VERSION = 5
REBUILD_COMMAND = "python -m preprocessing"


def map_fingerprint() -> str:
    return cache.fingerprint(MAP_PATH, ADDED_LANES_PATH, MAP_FORMAT_VERSION)


def build_map_cache() -> CityMap:
    city_map = add_lanes(read_map(MAP_PATH), load_added())
    cache.save(MAP_CACHE_PATH, city_map, map_fingerprint())
    return city_map
