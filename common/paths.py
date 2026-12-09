"""File locations. The data folders sit next to the repository; generated data goes to cache/
and results/."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASETS_ROOT = os.path.dirname(REPO_ROOT)
RECORDINGS_DIR = os.path.join(DATASETS_ROOT, "JRC_shuttle_scenario_v2")
MAP_PATH = os.path.join(DATASETS_ROOT, "SmartCity_SC", "UTM33N_EPSG_25833",
                        "SC_ODR14-250225_V01.geojson")

PARAMS_DIR = os.path.join(REPO_ROOT, "params")

CACHE_DIR = os.path.join(REPO_ROOT, "cache")
SCENARIO_CACHE_DIR = os.path.join(CACHE_DIR, "scenarios")
MAP_CACHE_PATH = os.path.join(CACHE_DIR, "map.pkl")

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
