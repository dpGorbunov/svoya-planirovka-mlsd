"""Строгая оценка: стенд bench_v2.
The strict bench, closer to what the eye sees. Per flat, over bench_v1's matching (Hungarian on IoU):
  edges:      for every matched room, points every 5 cm along the label's boundary -> distance to the prediction's
              boundary; mean and p90 in cm over the flat; share of label edges whose points all lie within 2 cm;
  doors:      centre offset in cm for matched doors (tolerance 30 cm), hinge within 25 cm, swing side = the label's
              swing_into room contains a point beyond the predicted face; the same offsets for windows;
  partitions: the thinnest gap between two predicted rooms that face each other closer than 40 cm (a partition under
              5 cm is a wall the 3D cannot build);
  numbers / scale: numbers shown right (the label's number), scale error;
  strict ok:  every room matched with IoU >= 0.8, edges p90 <= 5 cm, every door and window matched within 15 cm,
              every hinge and swing right, no partition under 5 cm, scale error <= 2%, nothing extra, not refused.
python bench_v2.py <labels dir> <preds dir> <split file> [--out report.json]"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, Polygon

TOL_M, STRICT_M, EDGE_OK_M, PART_MIN_M, NEAR_M = 0.30, 0.15, 0.02, 0.05, 0.40


KIND_GROUP = {"b": "blt", "l": "blt", "t": "blt"}  # balcony / loggia / terrace: one kind to the eye and to the 3D


def _kind(k):
    return KIND_GROUP.get(k, k)


def _poly(ring):
    p = Polygon(ring).buffer(0)
    return p if p.geom_type == "Polygon" else (max(p.geoms, key=lambda g: g.area) if not p.is_empty else Polygon())


def _iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


def _centre(r):
    return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)


def _match_rects(preds, truths, tol):
    pairs, used = [], set()
    for ti, t in enumerate(truths):
        best = None
        for pi, p in enumerate(preds):
            if pi in used:
                continue
            d = math.dist(_centre(p), _centre(t))
            if d <= tol and (best is None or d < best[0]):
                best = (d, pi)
        if best:
            used.add(best[1])
            pairs.append((ti, best[1], best[0]))
    return pairs


def flat(label, pred):
    m = label["m_per_px"]
    cm = 100 * m
    truths = [(_poly(r["polygon"]), r["kind"], r.get("number"), r) for r in label["rooms"]]
    preds = [
        (_poly(r["polygon"]), r.get("kind"), r.get("number"))
        for r in pred.get("rooms", [])
        if len(r.get("polygon", [])) >= 3
    ]
    ious = np.zeros((len(truths), len(preds)))
    for i, t in enumerate(truths):
        for j, p in enumerate(preds):
            ious[i, j] = _iou(t[0], p[0])
    matched = []
    if len(truths) and len(preds):
        ri, ci = linear_sum_assignment(-ious)
        matched = [
            (i, j)
            for i, j in zip(ri, ci, strict=True)
            if ious[i, j] >= 0.5 and _kind(truths[i][1]) == _kind(preds[j][1])
        ]
    dists, edges_ok, edges_n = [], 0, 0
    for i, j in matched:
        tb, pb = truths[i][0].exterior, preds[j][0].exterior
        ring = list(tb.coords)
        for a, b in zip(ring, ring[1:], strict=False):
            seg = LineString([a, b])
            n = max(2, int(seg.length * m / 0.05))
            ds = [pb.distance(seg.interpolate(k / (n - 1), normalized=True)) * cm for k in range(n)]
            dists += ds
            edges_n += 1
            edges_ok += max(ds) <= EDGE_OK_M * 100
    numbers_ok = sum(1 for i, j in matched if truths[i][2] is not None and preds[j][2] == truths[i][2])
    doors_t = [d for d in label["doors"] if d["class"] != "balcony"]
    doors_p = [d for d in pred.get("doors", []) if d.get("class") != "balcony"]
    dpairs = _match_rects([d["rect"] for d in doors_p], [d["rect"] for d in doors_t], TOL_M / m)
    rooms_lab = {r["id"]: r["polygon"] for r in label["rooms"]}
    hinge_ok = swing_ok = 0
    for ti, pi, _ in dpairs:
        ld, pd = doors_t[ti], doors_p[pi]
        hinge_ok += math.dist(pd.get("hinge", [1e9, 1e9]), ld["hinge"]) * m <= 0.25
        x0, y0, x1, y1 = pd["rect"]
        sw = pd.get("swing")
        probe = {
            "u": ((x0 + x1) / 2, y0 - 12),
            "d": ((x0 + x1) / 2, y1 + 12),
            "l": (x0 - 12, (y0 + y1) / 2),
            "r": (x1 + 12, (y0 + y1) / 2),
        }.get(sw)
        into = rooms_lab.get(ld.get("swing_into"))
        swing_ok += into is None or (probe is not None and Polygon(into).buffer(0).contains(Point(probe)))
    win_t = [w["rect"] for w in label["windows"]]
    win_p = [w["rect"] for w in pred.get("windows", [])]
    wpairs = _match_rects(win_p, win_t, TOL_M / m)
    ent_t = [d for d in label["doors"] if d["class"] == "entrance"]
    ent_p = [d for d in pred.get("doors", []) if d.get("class") == "entrance"]
    ent_ok = len(ent_p) == len(ent_t) and len(
        _match_rects([d["rect"] for d in ent_p], [d["rect"] for d in ent_t], TOL_M / m)
    ) == len(ent_t)
    thin = []
    pp = [p[0] for p in preds]
    for a in range(len(pp)):
        for b in range(a):
            d = pp[a].distance(pp[b]) * m
            if 0 < d < NEAR_M and pp[a].buffer(NEAR_M / m).intersection(pp[b]).area * m * m > 0.3:
                thin.append(d)
    pm = pred.get("m_per_px") or m
    scale_err = abs(pm - m) / m
    strict = (
        len(matched) == len(truths) == len(preds)
        and all(ious[i, j] >= 0.8 for i, j in matched)
        and (not dists or np.percentile(dists, 90) <= 5)
        and len(dpairs) == len(doors_t) == len(doors_p)
        and all(d <= STRICT_M / m for _, _, d in dpairs)
        and hinge_ok == swing_ok == len(dpairs)
        and len(wpairs) == len(win_t) == len(win_p)
        and all(d <= STRICT_M / m for _, _, d in wpairs)
        and ent_ok
        and not any(t < PART_MIN_M for t in thin)
        and scale_err <= 0.02
        and not pred.get("refused")
    )
    return {
        "rooms_truth": len(truths),
        "rooms_pred": len(preds),
        "rooms_found": len(matched),
        "iou_sum": float(sum(ious[i, j] for i, j in matched)),
        "edge_mean_cm": float(np.mean(dists)) if dists else None,
        "edge_p90_cm": float(np.percentile(dists, 90)) if dists else None,
        "edges_ok": edges_ok,
        "edges_n": edges_n,
        "numbers_ok": numbers_ok,
        "numbers_truth": sum(1 for t in truths if t[2] is not None),
        "doors_truth": len(doors_t),
        "doors_pred": len(doors_p),
        "doors_hit": len(dpairs),
        "door_off_cm": [d * cm for _, _, d in dpairs],
        "hinge_ok": hinge_ok,
        "swing_ok": swing_ok,
        "windows_truth": len(win_t),
        "windows_pred": len(win_p),
        "windows_hit": len(wpairs),
        "window_off_cm": [d * cm for _, _, d in wpairs],
        "entrance_ok": bool(ent_ok),
        "thin_partitions": sum(1 for t in thin if t < PART_MIN_M),
        "scale_err": scale_err,
        "scale_source": pred.get("scale_source"),
        "refused": bool(pred.get("refused")),
        "strict_ok": bool(strict),
    }


def main():
    labels, preds, split = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    rows = {}
    for code in split.read_text().split():
        label = json.loads((labels / f"{code}.json").read_text())
        pf = preds / f"{code}.json"
        rows[code] = flat(label, json.loads(pf.read_text()) if pf.exists() else {})
    n = len(rows)
    s = lambda k: sum(r[k] for r in rows.values())  # noqa: E731
    door_off = [v for r in rows.values() for v in r["door_off_cm"]]
    win_off = [v for r in rows.values() for v in r["window_off_cm"]]
    rep = {
        "flats": n,
        "rooms": {
            "recall": s("rooms_found") / s("rooms_truth"),
            "precision": s("rooms_found") / max(1, s("rooms_pred")),
            "mean_iou": s("iou_sum") / max(1, s("rooms_found")),
        },
        "edges": {
            "mean_cm_median": float(
                np.median([r["edge_mean_cm"] for r in rows.values() if r["edge_mean_cm"] is not None])
            ),
            "p90_cm_median": float(
                np.median([r["edge_p90_cm"] for r in rows.values() if r["edge_p90_cm"] is not None])
            ),
            "share_within_2cm": s("edges_ok") / max(1, s("edges_n")),
        },
        "numbers": {"shown_right": s("numbers_ok") / max(1, s("numbers_truth")), "truth": s("numbers_truth")},
        "doors": {
            "recall": s("doors_hit") / s("doors_truth"),
            "precision": s("doors_hit") / max(1, s("doors_pred")),
            "offset_cm_median": float(np.median(door_off)) if door_off else None,
            "within_15cm": sum(1 for v in door_off if v <= 15) / max(1, len(door_off)),
            "hinge_ok": s("hinge_ok") / max(1, s("doors_hit")),
            "swing_ok": s("swing_ok") / max(1, s("doors_hit")),
        },
        "windows": {
            "recall": s("windows_hit") / s("windows_truth"),
            "precision": s("windows_hit") / max(1, s("windows_pred")),
            "offset_cm_median": float(np.median(win_off)) if win_off else None,
            "within_15cm": sum(1 for v in win_off if v <= 15) / max(1, len(win_off)),
        },
        "entrance_ok": s("entrance_ok") / n,
        "flats_with_thin_partition": sum(1 for r in rows.values() if r["thin_partitions"]) / n,
        "scale_err_median": float(np.median([r["scale_err"] for r in rows.values()])),
        "scale_from_numbers": sum(1 for r in rows.values() if r["scale_source"] == "numbers") / n,
        "refused": s("refused") / n,
        "strict_ok": s("strict_ok") / n,
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if out:
        out.write_text(json.dumps({"report": rep, "flats": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
