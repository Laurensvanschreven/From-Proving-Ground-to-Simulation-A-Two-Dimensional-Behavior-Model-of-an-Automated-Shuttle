"""Read the GeoJSON map into the processed map format."""
import json
from collections import defaultdict

import numpy as np

from common.map_format import CityMap, Connection, Gate, Junction, Lane, ParkingSpace
from preprocessing.projection import wgs84_to_local


def _xy(coordinates: list) -> np.ndarray:
    lon = [c[0] for c in coordinates]
    lat = [c[1] for c in coordinates]
    x, y = wgs84_to_local(lon, lat)
    return np.column_stack([x, y])


def _connections(entries: list | None) -> tuple[Connection, ...]:
    return tuple(Connection(e["Id"], e["Dir"]) for e in entries or [])


def _boundary(boundaries: dict[str, np.ndarray], ref: dict | None) -> np.ndarray:
    """The boundary polyline, reversed when the lane traverses it backwards."""
    if not ref or ref.get("Id") not in boundaries:
        return np.empty((0, 2))
    xy = boundaries[ref["Id"]]
    return xy[::-1].copy() if ref.get("Dir") == "Backward" else xy


def read_map(geojson_path: str) -> CityMap:
    with open(geojson_path) as f:
        features = json.load(f)["features"]
    by_type = defaultdict(list)
    for feature in features:
        by_type[feature["properties"].get("Type")].append(feature)

    boundaries = {f["properties"]["Id"]: _xy(f["geometry"]["coordinates"])
                  for f in by_type["LaneBoundary"]}

    lanes = {}
    for feature in by_type["Lane"]:
        p = feature["properties"]
        lanes[p["Id"]] = Lane(
            lane_id=p["Id"],
            lane_type=p["LaneType"],
            centerline=_xy(feature["geometry"]["coordinates"]),
            left=_boundary(boundaries, p.get("LeftBoundary")),
            right=_boundary(boundaries, p.get("RightBoundary")),
            successors=_connections(p.get("Successors")),
            predecessors=_connections(p.get("Predecessors")),
            travel_direction=p.get("TravelDir", "Undirected"),
        )

    junctions = {}
    for feature in by_type["Junction"]:
        p = feature["properties"]
        polygons = feature["geometry"]["coordinates"]    # MultiPolygon: polygons of rings
        junctions[p["Id"]] = Junction(
            junction_id=p["Id"],
            outlines=tuple(_xy(polygon[0]) for polygon in polygons if polygon),
            lane_ids=tuple(entry["Id"] for entry in p.get("Lanes") or []),
        )

    parking_spaces = {}
    for feature in by_type["ParkingSpace"]:
        p = feature["properties"]
        parking_spaces[p["Id"]] = ParkingSpace(
            space_id=p["Id"],
            outline=_xy(feature["geometry"]["coordinates"][0]),
            entry=_xy([p["EntryPosition"]])[0],
        )
    gates = {}
    for feature in by_type["Gate"]:
        p = feature["properties"]
        gates[p["Id"]] = Gate(gate_id=p["Id"], lane_id=p["Lane"]["Id"],
                              line=_xy(feature["geometry"]["coordinates"]),
                              turn=p.get("TurnRelation", ""))
    return CityMap(lanes=lanes, junctions=junctions, parking_spaces=parking_spaces, gates=gates)
