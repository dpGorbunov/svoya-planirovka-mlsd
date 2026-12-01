"""Оценка: стенд валидации (bench_v1).
The bench: a prediction against the label, per flat and over a split.
A prediction is a JSON in the label's shape (rooms: kind, polygon in picture pixels, number; doors: rect, class;
windows: rect; m_per_px). Metrics, each with its base:
  rooms:    IoU per matched room (Hungarian on IoU), mean IoU; a room is found when IoU >= 0.5 and the kind agrees;
            precision / recall of rooms;
  doors:    F1 with a tolerance (a predicted door matches a labelled one when their centres are within TOL_M and
            their long sides overlap); same for windows; the entrance: found when a predicted entrance matches it;
  scale:    |pred m_per_px - label m_per_px| / label, and the room area error per matched room in m²;
  flat ok:  every room found with IoU >= 0.8, every door and window matched, no extra room, entrance right.
python bench_v1.py <labels dir> <predictions dir> <split file> [--out report.json]
A prediction file missing for a flat counts as an empty prediction."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

TOL_M = 0.3
IOU_FOUND, IOU_OK = 0.5, 0.8


def _poly(ring):
    p = Polygon(ring).buffer(0)
    return p if not p.is_empty else Polygon()


def _iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u else 0.0


def _rect_match(pred, truth, tol_px):
    """Centres within tol and the long sides overlap at least half of the shorter one."""
    pc = ((pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2)
    tc = ((truth[0] + truth[2]) / 2, (truth[1] + truth[3]) / 2)
    if abs(pc[0] - tc[0]) > tol_px or abs(pc[1] - tc[1]) > tol_px:
        return False
    axis = 0 if truth[2] - truth[0] >= truth[3] - truth[1] else 1
    lo, hi = max(pred[axis], truth[axis]), min(pred[axis + 2], truth[axis + 2])
    return hi - lo >= 0.5 * min(pred[axis + 2] - pred[axis], truth[axis + 2] - truth[axis])


def _match_rects(preds, truths, tol_px):
    used, hits = set(), 0
    for t in truths:
        for i, p in enumerate(preds):
            if i not in used and _rect_match(p, t, tol_px):
                used.add(i)
                hits += 1
                break
    return hits


def flat_metrics(label, pred):
    m = label["m_per_px"]
    tol_px = TOL_M / m
    truths = [(_poly(r["polygon"]), r["kind"], r.get("number"), r["area_m2"]) for r in label["rooms"]]
    preds = [(_poly(r["polygon"]), r.get("kind"), r.get("number")) for r in pred.get("rooms", [])]
    ious = np.zeros((len(truths), len(preds)))
    for i, (tp, _, _, _) in enumerate(truths):
        for j, (pp, _, _) in enumerate(preds):
            ious[i, j] = _iou(tp, pp)
    matched = []
    if len(truths) and len(preds):
        ri, ci = linear_sum_assignment(-ious)
        matched = [(i, j) for i, j in zip(ri, ci, strict=True) if ious[i, j] > 0]
    found = [(i, j) for i, j in matched if ious[i, j] >= IOU_FOUND and truths[i][1] == preds[j][1]]
    pm = pred.get("m_per_px") or m
    area_err = [abs(preds[j][0].area * pm**2 - truths[i][3]) for i, j in found]
    number_ok = sum(1 for i, j in found if truths[i][2] is not None and preds[j][2] == truths[i][2])
    doors_t = [d["rect"] for d in label["doors"] if d["class"] != "balcony"]
    doors_p = [d["rect"] for d in pred.get("doors", []) if d.get("class") != "balcony"]
    win_t = [w["rect"] for w in label["windows"]]
    win_p = [w["rect"] for w in pred.get("windows", [])]
    ent_t = [d["rect"] for d in label["doors"] if d["class"] == "entrance"]
    ent_p = [d["rect"] for d in pred.get("doors", []) if d.get("class") == "entrance"]
    d_hits, w_hits = _match_rects(doors_p, doors_t, tol_px), _match_rects(win_p, win_t, tol_px)
    e_hit = _match_rects(ent_p, ent_t, tol_px) == len(ent_t) and len(ent_p) == len(ent_t)
    all_ok = (
        len(found) == len(truths) == len(preds)
        and all(ious[i, j] >= IOU_OK for i, j in found)
        and d_hits == len(doors_t) == len(doors_p)
        and w_hits == len(win_t) == len(win_p)
        and e_hit
    )
    return {
        "rooms_truth": len(truths),
        "rooms_pred": len(preds),
        "rooms_found": len(found),
        "iou_sum": float(sum(ious[i, j] for i, j in found)),
        "area_err": area_err,
        "numbers_ok": number_ok,
        "numbers_truth": sum(1 for t in truths if t[2] is not None),
        "doors_truth": len(doors_t),
        "doors_pred": len(doors_p),
        "doors_hit": d_hits,
        "windows_truth": len(win_t),
        "windows_pred": len(win_p),
        "windows_hit": w_hits,
        "entrance_ok": bool(e_hit),
        "scale_err": abs(pm - m) / m,
        "flat_ok": bool(all_ok),
    }


def prf(hit, pred, truth):
    p = hit / pred if pred else 0.0
    r = hit / truth if truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    labels, preds, split = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    codes = split.read_text().split()
    rows = {}
    for code in codes:
        label = json.loads((labels / f"{code}.json").read_text())
        pf = preds / f"{code}.json"
        pred = json.loads(pf.read_text()) if pf.exists() else {}
        rows[code] = flat_metrics(label, pred)
    n = len(rows)
    s = lambda k: sum(r[k] for r in rows.values())  # noqa: E731
    area = [e for r in rows.values() for e in r["area_err"]]
    rp, rr, rf = prf(s("rooms_found"), s("rooms_pred"), s("rooms_truth"))
    dp, dr, df = prf(s("doors_hit"), s("doors_pred"), s("doors_truth"))
    wp, wr, wf = prf(s("windows_hit"), s("windows_pred"), s("windows_truth"))
    report = {
        "flats": n,
        "rooms": {
            "truth": s("rooms_truth"),
            "found_iou50_kind": s("rooms_found"),
            "precision": rp,
            "recall": rr,
            "f1": rf,
            "mean_iou_of_found": s("iou_sum") / s("rooms_found") if s("rooms_found") else 0.0,
        },
        "numbers": {"truth": s("numbers_truth"), "read_right": s("numbers_ok")},
        "doors": {"truth": s("doors_truth"), "f1_tol_0.3m": df, "precision": dp, "recall": dr},
        "windows": {"truth": s("windows_truth"), "f1_tol_0.3m": wf, "precision": wp, "recall": wr},
        "entrance_ok": s("entrance_ok") / n if n else 0.0,
        "area_err_m2": {
            "n": len(area),
            "median": float(np.median(area)) if area else None,
            "p90": float(np.percentile(area, 90)) if area else None,
        },
        "scale_err_median": float(np.median([r["scale_err"] for r in rows.values()])) if n else None,
        "flats_ok": s("flat_ok") / n if n else 0.0,
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if out:
        out.write_text(json.dumps({"report": report, "flats": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
