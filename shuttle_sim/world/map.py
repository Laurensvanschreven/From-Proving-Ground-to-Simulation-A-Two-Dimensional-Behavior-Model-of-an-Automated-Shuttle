"""The processed map, from the cache."""
from common import cache
from common.map_format import CityMap
from common.paths import MAP_CACHE_PATH
from preprocessing.map.build import REBUILD_COMMAND, map_fingerprint


def load_map() -> CityMap:
    return cache.load(MAP_CACHE_PATH, map_fingerprint(), REBUILD_COMMAND)
