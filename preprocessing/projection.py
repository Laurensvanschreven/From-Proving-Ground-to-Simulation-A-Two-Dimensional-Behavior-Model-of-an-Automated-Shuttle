"""WGS84 to local site meters: equirectangular projection about the map origin."""
import numpy as np

ORIGIN_LAT_DEG = 46.8795303682185
ORIGIN_LON_DEG = 16.8254638824489
EARTH_RADIUS_M = 6371000.0


def wgs84_to_local(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x east and y north in meters from the map origin."""
    lon = np.asarray(lon_deg, dtype=float)
    lat = np.asarray(lat_deg, dtype=float)
    x = EARTH_RADIUS_M * np.radians(lon - ORIGIN_LON_DEG) * np.cos(np.radians(ORIGIN_LAT_DEG))
    y = EARTH_RADIUS_M * np.radians(lat - ORIGIN_LAT_DEG)
    return x, y
