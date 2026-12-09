"""The road surface as one polygon (union of the driven lanes), for drawing."""

import matplotlib
matplotlib.use("Agg")
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


DRIVEN = ("Driving", "Restricted", "Shoulder", "Biking", "Special 1", "Parking")
CLOSE_M = 0.15
ISLAND_TYPES = ("Curb", "Sidewalk", "Raised Median")
MIN_ISLAND_M2 = 40.0                 # larger holes are islands even without a curb in the map


def round_enough(p) -> bool:
    """Close to a circle (4 pi area / perimeter^2 near 1); junction gaps are thin triangles."""
    return p.length > 0 and 4 * np.pi * p.area / p.length ** 2 > 0.85


def road_surface(city_map, types=DRIVEN, close_m: float = CLOSE_M):
    """The union of the lane strips of `types` (shapely geometry, map coordinates)."""
    strips = []
    for lane in city_map.lanes_of_type(*types):
        if len(lane.left) >= 2 and len(lane.right) >= 2:
            p = Polygon(np.vstack([lane.left, np.asarray(lane.right)[::-1]]))
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                strips.append(p)
    union = unary_union(strips)
    closed = union.buffer(close_m, join_style="mitre").buffer(-close_m, join_style="mitre")
    # holes without a curb, sidewalk or median are gaps between turning lanes: filled
    marks = []
    for lane in city_map.lanes_of_type(*ISLAND_TYPES):
        if len(lane.left) >= 2 and len(lane.right) >= 2:
            q = Polygon(np.vstack([lane.left, np.asarray(lane.right)[::-1]]))
            marks.append(q if q.is_valid else q.buffer(0))
    marks = unary_union(marks)
    out = []
    for p in getattr(closed, "geoms", [closed]):
        keep = [r for r in p.interiors
                if Polygon(r).area > MIN_ISLAND_M2 or Polygon(r).intersects(marks)
                or round_enough(Polygon(r))]      # a roundabout's center, however small
        out.append(Polygon(p.exterior, keep))
    return unary_union(out)


def rings(geom):
    """Every exterior and interior ring of a (multi)polygon, as arrays."""
    polys = getattr(geom, "geoms", [geom])
    for p in polys:
        yield np.asarray(p.exterior.coords)
        for r in p.interiors:
            yield np.asarray(r.coords)


# ---- curb-first: the curb is the border where the map has one ----------------------------------
from shapely.geometry import LineString
from shapely.ops import polygonize

MAX_SLIVER_M2 = 400.0   # ... and smaller than this (blocks are far larger)
SLIVER_M = 5.0           # faces narrower than this are slivers between curb and lanes
CURB_NEAR_M = 5.0          # faces this close to a curb are classified by the curb's side
CURB_EXTEND_M = 2.0        # curb ends extended along their direction, to meet the lane outline


def _extend(line: np.ndarray, d: float) -> np.ndarray:
    a = line[0] + (line[0] - line[1]) / max(np.linalg.norm(line[0] - line[1]), 1e-9) * d
    b = line[-1] + (line[-1] - line[-2]) / max(np.linalg.norm(line[-1] - line[-2]), 1e-9) * d
    return np.vstack([a, line, b])


def curbs_with_side(city_map, lanes_surface):
    """(road-side edge as LineString, its points, unit normals pointing to the road) per curb."""
    out = []
    for lane in city_map.lanes_of_type("Curb"):
        if len(lane.left) < 2 or len(lane.right) < 2:
            continue
        L, R = np.asarray(lane.left), np.asarray(lane.right)
        # the edge nearer the driven lanes faces the road
        dl = lanes_surface.distance(LineString(L))
        dr = lanes_surface.distance(LineString(R))
        road_edge, back_edge = (L, R) if dl <= dr else (R, L)
        out.append((road_edge, back_edge))
    return out


def road_surface_curbed(city_map):
    lanes = road_surface(city_map)                   # the union of the driven lanes
    curbs = curbs_with_side(city_map, lanes)
    lines = [LineString(r) for r in rings(lanes) if len(r) >= 2]
    lines += [LineString(_extend(edge, CURB_EXTEND_M)) for edge, _ in curbs]
    faces = list(polygonize(unary_union(lines)))
    curb_road = [LineString(e) for e, _ in curbs]
    curb_back = [LineString(b) for _, b in curbs]
    from shapely.strtree import STRtree
    tree_r, tree_b = STRtree(curb_road), STRtree(curb_back)
    add, remove = [], []
    for f in faces:
        if f.area < 0.5 or f.area > MAX_SLIVER_M2 or 2 * f.area / f.length >= SLIVER_M:
            continue                                  # only thin slivers are corrected
        p = f.representative_point()
        i, j = tree_r.nearest(p), tree_b.nearest(p)
        if curb_road[i].distance(p) >= CURB_NEAR_M:
            continue
        road_side = curb_road[i].distance(p) < curb_back[j].distance(p)
        inside = lanes.contains(p)
        if road_side and not inside:
            add.append(f)                             # gap between the lanes and the curb
        elif not road_side and inside:
            remove.append(f)                          # lane poking behind the curb
    road = [unary_union([lanes] + add).difference(unary_union(remove))]
    return unary_union(road)
