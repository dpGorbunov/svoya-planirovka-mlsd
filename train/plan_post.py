# ruff: noqa - модуль в своём стиле: одинарные кавычки, длинные строки
"""Шаг 1 постобработки: геометрия по чертежу. The plan model's polygons made exact against the drawing itself:
  rectilinear   every room edge on an axis (runs of edges of one orientation merge at their length-weighted level);
  snap_edges    every edge moved to the nearest wall fill along its outward normal, within REACH_M;
  share_walls   facing edges of two rooms closer than SHARE_M: a fill of MIN_WALL_M or more between them pins both to
                its faces (a doorway in it leaves samples without fill), a drawn line (a zone dash) or nothing puts
                both on one line; an edge a wall pinned pulls its dash partner onto its line;
  doors         the rectangle spans the wall band between the rooms' edges, its ends sit on the jambs, two
                predictions of one doorway merge; hinge and swing side read from the drawn leaf and quarter-circle arc
                (3 192 test doors, 02.11: the arc alone from the rectangle's corners got 92.9% of hinges right, the
                entrance rectangles run past the frame symbols; leaf and arc with the hinge free along the wall 97.8%,
                the rest mostly label errors); a weak or ambiguous drawing leaves the way open without a leaf;
  windows       the inner side on the room's edge, the ends on the piers, the depth to the piers' outer face.
Dependencies: numpy, scipy, shapely. Coordinates are the picture's pixels; `dark` is the wall-fill mask, `m` metres per
pixel."""

import math

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
from shapely.geometry import Point, Polygon, box

DARK = 90  # a wall-fill pixel is darker than this on the grey picture
LINE = 235  # a drawn line pixel (arcs are thin, antialiased light grey)
FILL = 120  # a 7 x 7 window lighter than this on average holds a line, not a fill
REACH_M = 0.12  # how far an edge may move onto a fill
SHARE_M = 0.10  # facing edges of two rooms closer than this share one wall
MIN_WALL_M = 0.05  # a fill thinner than this is a drawn line, not a wall
MIN_RUN_PX = 3
ARC_SAMPLES, LEAF_SAMPLES = 24, 12
LEAF_RADII_M = (
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.05,
    1.1,
)  # the leaf's length: the door's width less its frame
LEAF_SLACK_M = 0.25  # the hinge may sit this far from the rectangle's end
LEAF_STEP_PX = 3
LEAF_MIN_SCORE = 0.6  # a weaker drawing of leaf and arc: no leaf
LEAF_MIN_MARGIN = 0.1  # the runner-up at another jamb or side this close: no leaf


def dark_mask(gray: np.ndarray) -> np.ndarray:
    return gray < DARK


def rectilinear(pts: list) -> list:
    n = len(pts)
    if n < 4:
        return pts
    edges = []
    for i, p in enumerate(pts):
        q = pts[(i + 1) % n]
        horizontal = abs(q[0] - p[0]) >= abs(q[1] - p[1])
        length = abs(q[0] - p[0]) if horizontal else abs(q[1] - p[1])
        level = (p[1] + q[1]) / 2 if horizontal else (p[0] + q[0]) / 2
        edges.append(["h" if horizontal else "v", level, max(length, 1e-6)])
    while len(edges) >= 2 and edges[0][0] == edges[-1][0]:  # a run across the ring's start joins at the end
        last = edges.pop()
        edges[0] = [
            edges[0][0],
            (edges[0][1] * edges[0][2] + last[1] * last[2]) / (edges[0][2] + last[2]),
            edges[0][2] + last[2],
        ]
    merged = []
    for e in edges:
        if merged and merged[-1][0] == e[0]:
            m = merged[-1]
            merged[-1] = [m[0], (m[1] * m[2] + e[1] * e[2]) / (m[2] + e[2]), m[2] + e[2]]
        else:
            merged.append(list(e))
    if len(merged) < 4 or len(merged) % 2:
        return pts
    out = []
    for i in range(len(merged)):
        prev, cur = merged[i - 1], merged[i]
        out.append((prev[1] if prev[0] == "v" else cur[1], prev[1] if prev[0] == "h" else cur[1]))
    return out if Polygon(out).is_valid and Polygon(out).area > 0 else pts


def _outward(poly: Polygon, a, b):
    """The outward normal of the axis-aligned edge a-b as (dx, dy)."""
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    if abs(b[0] - a[0]) >= abs(b[1] - a[1]):
        return (0, 1) if not poly.contains(Point(mid[0], mid[1] + 3)) else (0, -1)
    return (1, 0) if not poly.contains(Point(mid[0] + 3, mid[1])) else (-1, 0)


def snap_edges(ring: list, dark: np.ndarray, reach: int) -> list:
    poly = Polygon(ring)
    if not poly.is_valid or poly.area <= 0:
        return ring
    h, w = dark.shape
    n = len(ring)
    levels = []
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        horizontal = abs(b[0] - a[0]) >= abs(b[1] - a[1])
        normal = _outward(poly, a, b)
        sign = normal[1] if horizontal else normal[0]
        lo, hi = sorted((a[0], b[0]) if horizontal else (a[1], b[1]))
        coord = a[1] if horizontal else a[0]
        found = []
        for s in np.linspace(lo + 2, hi - 2, max(3, int((hi - lo) / 6))):
            for step in range(-reach, reach + 1):  # from inside the room outward: the first dark run
                c = int(round(coord + step * sign))
                x, y = (int(round(s)), c) if horizontal else (c, int(round(s)))
                if not (0 <= x < w and 0 <= y < h):
                    break
                if dark[y, x]:
                    run = True
                    for k in range(MIN_RUN_PX):
                        cc = c + k * sign
                        xx, yy = (x, cc) if horizontal else (cc, y)
                        if not (0 <= xx < w and 0 <= yy < h and dark[yy, xx]):
                            run = False
                            break
                    if run:
                        found.append(step)
                        break
        shift = float(np.median(found)) if len(found) >= max(2, int((hi - lo) / 6) // 3) else 0.0
        levels.append(("h" if horizontal else "v", coord + shift * sign))
    pts = []
    for i in range(n):
        prev, cur = levels[i - 1], levels[i]
        if prev[0] == cur[0]:
            continue
        pts.append((prev[1] if prev[0] == "v" else cur[1], prev[1] if prev[0] == "h" else cur[1]))
    return pts if len(pts) >= 4 and Polygon(pts).is_valid else ring


def _runs(line: np.ndarray, start: int, mid: float, reach: int):
    """The dark run of `line` nearest `mid` (both in the line's own index space), as (first, last) or None."""
    best, k = None, 0
    while k < len(line):
        if line[k]:
            j = k
            while j + 1 < len(line) and line[j + 1]:
                j += 1
            dist = 0 if k <= mid <= j else min(abs(k - mid), abs(j - mid))
            if best is None or dist < best[0]:
                best = (dist, k + start, j + start)
            k = j + 1
        else:
            k += 1
    return (best[1], best[2]) if best and best[0] <= reach / 2 else None


def share_walls(rooms: list, dark: np.ndarray, m: float, doors: list = ()) -> list:
    """rooms: [{'polygon': [[x, y], ...], ...}] after snapping; the polygons change in place. doors: the model's door
    boxes [x0, y0, x1, y1]: the fill is sampled beside a doorway, not across it (a door that takes most of the common
    stretch of two rooms otherwise hides their wall), at the jambs when little else of the stretch is left."""
    h, w = dark.shape
    limit, reach = SHARE_M / m, int(REACH_M / m)
    polys = [Polygon(r["polygon"]).buffer(0) for r in rooms]
    edges = []  # (room index, vertex index, orientation, coordinate, span lo, span hi)
    for ri, r in enumerate(rooms):
        pts = r["polygon"]
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            if abs(a[1] - b[1]) <= 1:
                edges.append((ri, i, "h", a[1], min(a[0], b[0]), max(a[0], b[0])))
            elif abs(a[0] - b[0]) <= 1:
                edges.append((ri, i, "v", a[0], min(a[1], b[1]), max(a[1], b[1])))
    decisions = []
    for x in range(len(edges)):
        for y in range(x):
            ea, eb = edges[x], edges[y]
            if ea[0] == eb[0] or ea[2] != eb[2] or abs(ea[3] - eb[3]) > limit:
                continue
            lo, hi = max(ea[4], eb[4]), min(ea[5], eb[5])
            if hi - lo < 0.2 / m:
                continue
            near, far = (ea, eb) if ea[3] <= eb[3] else (eb, ea)
            mid_along = (lo + hi) / 2
            probe = lambda room_i, c, sign: polys[room_i].contains(
                Point(*((mid_along, c + sign * 4) if ea[2] == "h" else (c + sign * 4, mid_along)))
            )  # noqa: E731
            if not (probe(near[0], near[3], -1) and probe(far[0], far[3], 1)):
                continue  # not facing: two rooms side by side on one line
            c0, c1 = int(round(near[3])), int(round(far[3]))
            start, stop = max(0, c0 - reach), min((w if ea[2] == "v" else h), c1 + reach + 1)
            spans = [
                ((d[0], d[2], d[1], d[3]) if ea[2] == "h" else (d[1], d[3], d[0], d[2]))
                for d in doors  # along lo, hi, cross lo, hi
                if (d[2] - d[0] >= d[3] - d[1]) == (ea[2] == "h")
            ]  # the doors lying in a wall of this orientation
            gaps = [d for d in spans if d[1] > lo and d[0] < hi and d[3] > c0 - reach and d[2] < c1 + reach]
            samples = [s for s in np.linspace(lo + 3, hi - 3, 15) if not any(d[0] - 3 <= s <= d[1] + 3 for d in gaps)]
            if len(samples) < 3 and gaps:  # the jambs beside the doorway carry the wall's fill
                jambs = {v for d in gaps for v in (d[0] - 6, d[0] - 3, d[1] + 3, d[1] + 6) if lo + 1 <= v <= hi - 1}
                samples = sorted(set(samples) | jambs)
            samples = samples or list(np.linspace(lo + 3, hi - 3, 15))
            across = (
                h if ea[2] == "v" else w
            )  # a cut picture: rooms reach past its edge, the wall is read where it has rows
            samples = [s for s in samples if 0 <= int(round(s)) < across]
            if not samples:
                decisions.append(("line", near, far, None, None))
                continue
            runs = []
            for s in samples:
                si = int(round(s))
                line = dark[si, start:stop] if ea[2] == "v" else dark[start:stop, si]
                runs.append(_runs(line, start, (c0 + c1) / 2 - start, reach))
            found = [r for r in runs if r]
            lo_f = float(np.median([r[0] for r in found])) if found else None
            hi_f = float(np.median([r[1] for r in found])) + 1 if found else None
            share = len(found) / len(samples)
            if found and share >= 0.3 and (hi_f - lo_f) * m >= MIN_WALL_M:
                decisions.append(("wall", near, far, lo_f, hi_f))
            else:
                decisions.append(("line", near, far, (lo_f + hi_f) / 2 if found and share >= 0.6 else None, None))
    moves = {}
    for kind, near, far, lo_f, hi_f in decisions:
        if kind == "wall":
            moves[(near[0], near[1])] = lo_f
            moves[(far[0], far[1])] = hi_f
    for kind, near, far, centre, _ in decisions:
        if kind == "line":
            pinned = moves.get((near[0], near[1]), moves.get((far[0], far[1])))
            target = pinned if pinned is not None else (centre if centre is not None else (near[3] + far[3]) / 2)
            moves.setdefault((near[0], near[1]), target)
            moves.setdefault((far[0], far[1]), target)
    for (ri, i), c in moves.items():
        pts = rooms[ri]["polygon"]
        n = len(pts)
        a, b = pts[i], pts[(i + 1) % n]
        if abs(a[1] - b[1]) <= 1:
            pts[i], pts[(i + 1) % n] = [a[0], c], [b[0], c]
        else:
            pts[i], pts[(i + 1) % n] = [c, a[1]], [c, b[1]]
    return rooms


def axis_align(pts: list) -> list:
    """Every edge exactly on an axis (moves and rounding leave tenths of a pixel, which the digitizer reads as a
    slanted edge): the two ends share the mean of their near-equal coordinate; repeated points go."""
    out = [list(p) for p in pts]
    n = len(out)
    for i in range(n):
        a, b = out[i], out[(i + 1) % n]
        if abs(b[0] - a[0]) < abs(b[1] - a[1]):
            a[0] = b[0] = round((a[0] + b[0]) / 2, 1)
        else:
            a[1] = b[1] = round((a[1] + b[1]) / 2, 1)
    pts = [tuple(p) for p in out]
    return [p for j, p in enumerate(pts) if p != pts[j - 1]]


def _ordered(r):
    return [min(r[0], r[2]), min(r[1], r[3]), max(r[0], r[2]), max(r[1], r[3])]


def _edges_of(polys: list):
    hs = [
        (min(a[0], b[0]), max(a[0], b[0]), a[1])
        for p in polys
        for a, b in zip(p.exterior.coords[:-1], p.exterior.coords[1:])
        if abs(a[1] - b[1]) < 1
    ]
    vs = [
        (min(a[1], b[1]), max(a[1], b[1]), a[0])
        for p in polys
        for a, b in zip(p.exterior.coords[:-1], p.exterior.coords[1:])
        if abs(a[0] - b[0]) < 1
    ]
    return hs, vs


def _snap_end(dark, coord, direction, fixed, axis, limit):
    """From an opening's end outward along the wall to the first fill pixel: the jamb."""
    c, f = int(round(coord)), int(round(fixed))
    for step in range(0, limit):
        x, y = (c + direction * step, f) if axis == 0 else (f, c + direction * step)
        if not (0 <= x < dark.shape[1] and 0 <= y < dark.shape[0]):
            return coord
        if dark[y, x]:
            return c + direction * step - direction * 0.5 if step else coord
    return coord


def _dark(dark, x, y) -> bool:
    """A fill pixel at (x, y); there is none outside the picture (a plan cut by its edge)."""
    xi, yi = int(round(x)), int(round(y))
    return 0 <= yi < dark.shape[0] and 0 <= xi < dark.shape[1] and bool(dark[yi, xi])


def _ends_on_jambs(dark, rect, axis, reach):
    """The opening's ends moved along its wall to the jambs; an end past the picture's edge stays where it is (23.11: a
    window in the wall a guest's photo cut through reached past the picture, and the draft failed IndexError)."""
    x0, y0, x1, y1 = rect
    if axis == 0:
        mid = int(round((y0 + y1) / 2))
        a = _snap_end(dark, x0, -1, mid, 0, reach) if not _dark(dark, x0, mid) else x0
        b = _snap_end(dark, x1, 1, mid, 0, reach) if not _dark(dark, x1, mid) else x1
        return [min(a, b), y0, max(a, b), y1]
    mid = int(round((x0 + x1) / 2))
    a = _snap_end(dark, y0, -1, mid, 1, reach) if not _dark(dark, mid, y0) else y0
    b = _snap_end(dark, y1, 1, mid, 1, reach) if not _dark(dark, mid, y1) else y1
    return [x0, min(a, b), x1, max(a, b)]


def _outer_face(dark, rect, axis, edge, outward, m):
    """The outer face of the piers beside a window: along each pier from the room's edge outward, where the fill ends."""
    x0, y0, x1, y1 = rect
    faces = []
    for along in (x0 - 4, x1 + 4) if axis == 0 else (y0 - 4, y1 + 4):
        c, seen = int(round(edge)), False
        for step in range(0, int(0.6 / m)):
            pos = c + outward * step
            x, y = (int(round(along)), pos) if axis == 0 else (pos, int(round(along)))
            if not (0 <= x < dark.shape[1] and 0 <= y < dark.shape[0]):
                break
            if dark[y, x]:
                seen = True
            elif seen:
                faces.append(pos)
                break
    return float(np.median(faces)) if faces else None


def refine(pred: dict, gray: np.ndarray) -> dict:
    """pred: the plan model's output (rooms with polygons, doors with corners, windows with rects, m_per_px) in the
    picture's pixels -> the same with exact geometry; door rects as [x0, y0, x1, y1]."""
    dark = dark_mask(gray)
    m = pred["m_per_px"] or 0.006
    reach = max(6, int(REACH_M / m))
    rooms = []
    for r in pred["rooms"]:
        ring = rectilinear([tuple(p) for p in r["polygon"]])
        ring = snap_edges(ring, dark, reach)
        rooms.append(dict(r, polygon=[[round(x, 1), round(y, 1)] for x, y in ring]))
    boxes = [
        [
            min(p[0] for p in d["corners"]),
            min(p[1] for p in d["corners"]),
            max(p[0] for p in d["corners"]),
            max(p[1] for p in d["corners"]),
        ]
        for d in pred["doors"]
    ]
    rooms = share_walls(rooms, dark, m, boxes)
    polys = [Polygon(r["polygon"]).buffer(0) for r in rooms]
    polys = [(max(p.geoms, key=lambda g: g.area) if p.geom_type == "MultiPolygon" else p) for p in polys]
    for i in range(len(rooms)):  # overlaps: the later room yields to the earlier; a cut that leaves no room is not made
        whole = polys[i]
        for j in range(i):
            if polys[i].intersects(polys[j]) and polys[i].intersection(polys[j]).area > 1:
                cut = polys[i].difference(polys[j])
                if cut.geom_type != "Polygon":
                    cut = max(cut.geoms, key=lambda g: g.area) if not cut.is_empty else polys[i]
                polys[i] = cut
        aligned = (
            axis_align([(round(x, 1), round(y, 1)) for x, y in polys[i].exterior.coords[:-1]])
            if polys[i].area > 1
            else []
        )
        if len(aligned) >= 4 and Polygon(aligned).is_valid and Polygon(aligned).area > 1:
            rooms[i]["polygon"] = [list(p) for p in aligned]
            polys[i] = Polygon(rooms[i]["polygon"])
        else:
            polys[i] = whole
    edges_h, edges_v = _edges_of(polys)
    doors = []
    for d in pred["doors"]:
        xs, ys = [p[0] for p in d["corners"]], [p[1] for p in d["corners"]]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        axis = 0 if x1 - x0 >= y1 - y0 else 1
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        rect = [x0, y0, x1, y1]
        if axis == 0:
            near = sorted(
                {e[2] for e in edges_h if e[0] <= cx <= e[1] and abs(e[2] - cy) <= reach * 2}, key=lambda v: abs(v - cy)
            )
            if len(near) >= 2:
                lo, hi = sorted(near[:2])
                rect = [x0, lo, x1, hi]
        else:
            near = sorted(
                {e[2] for e in edges_v if e[0] <= cy <= e[1] and abs(e[2] - cx) <= reach * 2}, key=lambda v: abs(v - cx)
            )
            if len(near) >= 2:
                lo, hi = sorted(near[:2])
                rect = [lo, y0, hi, y1]
        rect = _ends_on_jambs(dark, rect, axis, reach)
        dup = next(
            (
                k
                for k, o in enumerate(doors)
                if box(*_ordered(o["rect"])).intersection(box(*_ordered(rect))).area
                > 0.5 * min(box(*_ordered(o["rect"])).area, box(*_ordered(rect)).area)
            ),
            None,
        )
        made = {"class": d["class"], "rect": rect, "corners": d["corners"]}
        if dup is not None:  # two predictions of one doorway: the entrance wins, else the first
            if made["class"] == "entrance" and doors[dup]["class"] != "entrance":
                doors[dup] = made
            continue
        doors.append(made)
    windows = []
    for wd in pred["windows"]:
        x0, y0, x1, y1 = wd["rect"]
        axis = 0 if x1 - x0 >= y1 - y0 else 1
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        rect = [x0, y0, x1, y1]
        if axis == 0:
            near = sorted(
                {e[2] for e in edges_h if e[0] <= cx <= e[1] and abs(e[2] - cy) <= reach * 3}, key=lambda v: abs(v - cy)
            )
            if near:
                edge, depth = near[0], y1 - y0
                outward = 1 if edge < cy else -1
                rect = [x0, min(edge, edge + outward * depth), x1, max(edge, edge + outward * depth)]
                snapped = _ends_on_jambs(dark, rect, 0, reach)
                if abs(snapped[0] - rect[0]) * m < 0.1 and abs(snapped[2] - rect[2]) * m < 0.1:
                    rect = snapped
                face = _outer_face(dark, rect, 0, edge, outward, m)
                if face is not None and 0.06 < abs(face - edge) * m < 0.45:
                    rect = [rect[0], min(edge, face), rect[2], max(edge, face)]
        else:
            near = sorted(
                {e[2] for e in edges_v if e[0] <= cy <= e[1] and abs(e[2] - cx) <= reach * 3}, key=lambda v: abs(v - cx)
            )
            if near:
                edge, depth = near[0], x1 - x0
                outward = 1 if edge < cx else -1
                rect = [min(edge, edge + outward * depth), y0, max(edge, edge + outward * depth), y1]
                snapped = _ends_on_jambs(dark, rect, 1, reach)
                if abs(snapped[1] - rect[1]) * m < 0.1 and abs(snapped[3] - rect[3]) * m < 0.1:
                    rect = snapped
                face = _outer_face(dark, rect, 1, edge, outward, m)
                if face is not None and 0.06 < abs(face - edge) * m < 0.45:
                    rect = [min(edge, face), rect[1], max(edge, face), rect[3]]
        windows.append({"rect": rect})
    return dict(pred, rooms=rooms, doors=doors, windows=windows)


def line_mask(gray: np.ndarray) -> np.ndarray:
    """A pixel within 3 px of a drawn line: the 7 x 7 window around it has a line pixel and is no fill."""
    return (minimum_filter(gray, 7) < LINE) & (uniform_filter(gray.astype(np.float32), 7) > FILL)


def _at(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    xi, yi = np.rint(xs).astype(int), np.rint(ys).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.zeros(xs.shape, bool)
    out[inside] = mask[yi[inside], xi[inside]]
    return out


def hinge_from_arc(lines: np.ndarray, rect: list, m: float) -> tuple:
    """(score, hinge [x, y], swing side 'u' | 'd' | 'l' | 'r', margin) of the best drawn leaf and arc: the hinge within
    LEAF_SLACK_M of either end of the rectangle on either face, the leaf a line of LEAF_RADII_M across the opening from
    it, the arc the quarter circle from the leaf's tip to the wall; the score is the mean of the leaf's and the arc's
    shares of samples on a line, the margin the score's lead over the best of the other jamb-and-side choices."""
    x0, y0, x1, y1 = rect
    axis = 0 if x1 - x0 >= y1 - y0 else 1
    lo, hi = (x0, x1) if axis == 0 else (y0, y1)
    slack = LEAF_SLACK_M / m
    radii = np.array(LEAF_RADII_M) / m
    t_arc = np.linspace(0.08, math.pi / 2 - 0.08, ARC_SAMPLES)
    t_leaf = np.linspace(0.12, 0.92, LEAF_SAMPLES)
    bests = []
    faces = ((y0, "u", -1), (y1, "d", 1)) if axis == 0 else ((x0, "l", -1), (x1, "r", 1))
    for face, side, normal in faces:
        for end, along in ((lo, 1), (hi, -1)):
            pos = np.arange(end - slack, end + slack + 1, LEAF_STEP_PX)
            d_along = np.concatenate(
                [np.cos(t_arc)[None] * radii[:, None] * along, np.zeros((len(radii), LEAF_SAMPLES))], axis=1
            )
            d_cross = (
                np.concatenate([np.sin(t_arc)[None] * radii[:, None], t_leaf[None] * radii[:, None]], axis=1) * normal
            )
            p_along = pos[:, None, None] + d_along[None]
            p_cross = face + np.broadcast_to(d_cross[None], p_along.shape)
            hits = _at(lines, p_along, p_cross) if axis == 0 else _at(lines, p_cross, p_along)
            score = (hits[:, :, :ARC_SAMPLES].mean(axis=2) + hits[:, :, ARC_SAMPLES:].mean(axis=2)) / 2
            k = int(np.argmax(score))
            p = float(pos[k // len(radii)])
            bests.append((float(score.flat[k]), [p, float(face)] if axis == 0 else [float(face), p], side))
    bests.sort(key=lambda c: -c[0])
    return bests[0][0], bests[0][1], bests[0][2], bests[0][0] - bests[1][0]


def hinges(pred: dict, gray: np.ndarray) -> dict:
    """Every door gets 'hinge', 'swing', 'arc_score', 'arc_margin' and 'leaf': the hinge of the best drawn leaf and arc;
    leaf False (the way stays open, no door drawn in 3D) when the drawing is weak (score under LEAF_MIN_SCORE) or
    ambiguous (margin under LEAF_MIN_MARGIN); an entrance always keeps its leaf. 'hinge_source' is 'arc' or 'weak'."""
    lines = line_mask(gray)
    doors = []
    for d in pred["doors"]:
        score, hinge, side, margin = hinge_from_arc(lines, d["rect"], pred["m_per_px"])
        sure = score >= LEAF_MIN_SCORE and margin >= LEAF_MIN_MARGIN
        doors.append(
            dict(
                d,
                hinge=hinge,
                swing=side,
                leaf=sure or d["class"] == "entrance",
                hinge_source="arc" if sure else "weak",
                arc_score=round(score, 2),
                arc_margin=round(margin, 2),
            )
        )
    return dict(pred, doors=doors)
