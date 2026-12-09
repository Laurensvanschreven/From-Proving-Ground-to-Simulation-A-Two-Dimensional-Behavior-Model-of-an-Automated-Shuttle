"""Road markings from the OpenDRIVE map, for drawing."""
import functools
import math
import os
import pickle
import xml.etree.ElementTree as ET

import numpy as np

from common.paths import MAP_PATH, REPO_ROOT
from preprocessing.projection import wgs84_to_local

XODR_PATH = MAP_PATH.replace(".geojson", ".xodr")
CACHE = os.path.join(REPO_ROOT, "cache", "opendrive_marks.pkl")
STEP_M = 0.25                     # the reference lines sampled this often
ZEBRA_BAR_M, ZEBRA_GAP_M = 0.5, 0.5    # a zebra crossing's bars and the gaps between them
PAINTED = ("SolidSingleWhite", "SolidSingleYellow", "SolidSingleYellowWide", "LaneMarking1",
           "LaneMarking1_Spec", "ZZ_SC_SolidSingleWhite_01")


def utm_to_wgs84(e: np.ndarray, n: np.ndarray, zone: int = 33) -> tuple[np.ndarray, np.ndarray]:
    """Inverse transverse Mercator on GRS80 (the map's geoReference), series to the 4th order of
    the footpoint latitude (J. P. Snyder, Map Projections: A Working Manual, USGS 1987, pp. 63-64);
    well below a millimeter on this site."""
    a, f, k0 = 6378137.0, 1 / 298.257222101, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x, y = np.asarray(e, float) - 500000.0, np.asarray(n, float)
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    c1 = ep2 * np.cos(phi1) ** 2
    t1 = np.tan(phi1) ** 2
    n1 = a / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    r1 = a * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = phi1 - (n1 * np.tan(phi1) / r1) * (
        d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / np.cos(phi1)
    return np.degrees(lon) + (6 * zone - 183), np.degrees(lat)


def to_local(xy: np.ndarray) -> np.ndarray:
    lon, lat = utm_to_wgs84(xy[:, 0], xy[:, 1])
    return np.column_stack(wgs84_to_local(lon, lat))


def _f(el, key: str) -> float:
    return float(el.get(key))


def _poly(records: list[tuple], s: np.ndarray) -> np.ndarray:
    """A piecewise cubic (records (start, a, b, c, d), sorted) at `s`."""
    out = np.zeros_like(s)
    for i, (s0, a, b, c, d) in enumerate(records):
        end = records[i + 1][0] if i + 1 < len(records) else np.inf
        k = (s >= s0) & (s < end) if i + 1 < len(records) else s >= s0
        ds = s[k] - s0
        out[k] = a + b * ds + c * ds ** 2 + d * ds ** 3
    return out


def reference_line(road) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(s, xy, heading) along the road's reference line every STEP_M, the geometries integrated
    in their curvature (line 0, arc constant, spiral linear in s)."""
    ss, pts, hdgs = [], [], []
    for g in road.find("planView"):
        s0, x, y, h, length = (_f(g, k) for k in ("s", "x", "y", "hdg", "length"))
        kind = g[0]
        if kind.tag == "arc":
            k0 = k1 = _f(kind, "curvature")
        elif kind.tag == "spiral":
            k0, k1 = _f(kind, "curvStart"), _f(kind, "curvEnd")
        else:
            k0 = k1 = 0.0
        n = max(int(math.ceil(length / STEP_M)), 1)
        u = np.linspace(0.0, length, n + 1)
        kappa = k0 + (k1 - k0) * u / length if length > 0 else np.zeros_like(u)
        du = np.diff(u)
        heading = h + np.r_[0.0, np.cumsum(du * (kappa[1:] + kappa[:-1]) / 2)]
        mid = (heading[1:] + heading[:-1]) / 2
        px = x + np.r_[0.0, np.cumsum(du * np.cos(mid))]
        py = y + np.r_[0.0, np.cumsum(du * np.sin(mid))]
        ss.append(s0 + u[:-1]), pts.append(np.column_stack([px, py])[:-1]), hdgs.append(heading[:-1])
        last = (s0 + u[-1], px[-1], py[-1], heading[-1])
    s = np.r_[np.concatenate(ss), last[0]]
    xy = np.vstack([np.concatenate(pts), [last[1:3]]])
    return s, xy, np.r_[np.concatenate(hdgs), last[3]]


def road_marks(road) -> list[tuple[np.ndarray, str]]:
    s, xy, hdg = reference_line(road)
    normal = np.column_stack([-np.sin(hdg), np.cos(hdg)])
    lanes_el = road.find("lanes")
    offset = _poly(sorted((_f(o, "s"), _f(o, "a"), _f(o, "b"), _f(o, "c"), _f(o, "d"))
                          for o in lanes_el.findall("laneOffset")), s)
    sections = lanes_el.findall("laneSection")
    out = []
    for i, sec in enumerate(sections):
        s0 = _f(sec, "s")
        s1 = _f(sections[i + 1], "s") if i + 1 < len(sections) else s[-1] + 1e-9
        keep = (s >= s0 - 1e-9) & (s <= s1 + 1e-9)
        if keep.sum() < 2:
            continue
        ks, base = s[keep], offset[keep]
        for side, sign in (("left", 1.0), ("right", -1.0), ("center", 0.0)):
            group = sec.find(side)
            if group is None:
                continue
            lanes = sorted(group.findall("lane"), key=lambda l: abs(int(l.get("id"))))
            edge = base.copy()
            for lane in lanes:
                if sign:
                    widths = sorted((s0 + _f(w, "sOffset"), _f(w, "a"), _f(w, "b"), _f(w, "c"),
                                     _f(w, "d")) for w in lane.findall("width"))
                    edge = edge + sign * _poly(widths, ks)
                line_xy = xy[keep] + normal[keep] * edge[:, None]
                marks = sorted(lane.findall("roadMark"), key=lambda m: _f(m, "sOffset"))
                for j, m in enumerate(marks):
                    kind = m.get("type")
                    if kind in (None, "none"):
                        continue
                    a = s0 + _f(m, "sOffset")
                    b = s0 + _f(marks[j + 1], "sOffset") if j + 1 < len(marks) else np.inf
                    part = (ks >= a - 1e-9) & (ks <= b + 1e-9)
                    if part.sum() >= 2:
                        if kind != "curb" and m.get("color") == "yellow":
                            kind = "yellow " + kind
                        out.append((line_xy[part], kind))
    return out


def object_marks(road) -> list[tuple[np.ndarray, str]]:
    """The painted objects on the road, as lines (two corners) or closed outlines."""
    objects = road.find("objects")
    if objects is None:
        return []
    s, xy, hdg = reference_line(road)
    normal = np.column_stack([-np.sin(hdg), np.cos(hdg)])
    out = []
    for o in objects.findall("object"):
        if o.get("name") not in PAINTED:
            continue
        corners = o.findall("outline/cornerLocal")
        if len(corners) < 2:
            continue
        so, t, h = _f(o, "s"), _f(o, "t"), float(o.get("hdg") or 0.0)
        p = np.array([np.interp(so, s, xy[:, 0]), np.interp(so, s, xy[:, 1])])
        rh = np.interp(so, s, np.unwrap(hdg))
        n = np.array([-math.sin(rh), math.cos(rh)])
        origin, a = p + t * n, rh + h
        uv = np.array([[_f(c, "u"), _f(c, "v")] for c in corners])
        line = origin + uv[:, :1] * [math.cos(a), math.sin(a)] + uv[:, 1:] * [-math.sin(a),
                                                                              math.cos(a)]
        if len(line) > 2:
            line = np.vstack([line, line[:1]])
        out.append((line, "painted"))
    return out


def zebras() -> list[np.ndarray]:
    """The zebra crossings, bars across the crosswalk polygons of the GeoJSON map (the OpenDRIVE
    file has them only as RoadRunner assets): each polygon's long side is the walking direction,
    the bars run along the road, ZEBRA_BAR_M wide with ZEBRA_GAP_M between them."""
    import json
    from preprocessing.map.read import _xy
    with open(MAP_PATH) as f:
        features = json.load(f)["features"]
    out = []
    for feature in features:
        if feature["properties"].get("Type") != "Crosswalk":
            continue
        ring = _xy(feature["geometry"]["coordinates"][0])
        center = ring.mean(axis=0)
        _, _, vt = np.linalg.svd(ring - center)
        walk, along = vt[0], vt[1]                  # the long axis: across the road
        w = (ring - center) @ walk
        a = (ring - center) @ along
        start = w.min() + ZEBRA_GAP_M / 2
        while start + ZEBRA_BAR_M <= w.max():
            lo, hi = start, start + ZEBRA_BAR_M
            corners = [(lo, a.min()), (hi, a.min()), (hi, a.max()), (lo, a.max()), (lo, a.min())]
            out.append(np.array([center + u * walk + v * along for u, v in corners]))
            start += ZEBRA_BAR_M + ZEBRA_GAP_M
    return out


@functools.lru_cache(maxsize=1)
def marks() -> list[tuple[np.ndarray, str]]:
    """Every marking in the local frame, cached next to the map cache."""
    stamp = (os.path.getmtime(XODR_PATH), os.path.getmtime(__file__))
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            cached = pickle.load(f)
        if cached["stamp"] == stamp:
            return cached["marks"]
    root = ET.parse(XODR_PATH).getroot()
    # every road's marks, junctions included
    out = []
    for road in root.findall("road"):
        out += [(to_local(line), kind) for line, kind in road_marks(road) + object_marks(road)]
    out += [(zebra, "zebra") for zebra in zebras()]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump({"stamp": stamp, "marks": out}, f)
    return out


def main() -> None:
    """How far the curbs and lane edges lie from the GeoJSON lane edges, as a check of the
    reading and the projection."""
    from collections import Counter
    from scipy.spatial import cKDTree
    from shuttle_sim.world.map import load_map
    found = marks()
    print(Counter(k for _, k in found))
    city_map = load_map()
    edges = np.vstack([e for lane in city_map.lanes.values() for e in (lane.left, lane.right)
                       if len(e) >= 2])
    tree = cKDTree(edges)
    pts = np.vstack([line for line, kind in found if kind in ("solid", "broken", "curb")])
    d = tree.query(pts)[0]
    print(f"distance of the OpenDRIVE lane edges to the nearest GeoJSON edge point: median "
          f"{np.median(d):.3f} m, 95th percentile {np.percentile(d, 95):.3f} m")


if __name__ == "__main__":
    main()
