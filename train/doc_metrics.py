"""Метрики Этапа 2 диздока на предсказаниях после postprocess.py; ответ сравнивается с разметкой.
  Квартира целиком (главная, порог 90%): среди выданных моделей - найдены все помещения (сопоставление по IoU >= 0,5
      без учёта типа, лишних нет), площадь каждого отличается от разметки не больше чем на 5% (с масштабом ответа),
      граница каждого - не дальше 5 см от разметки (90-й перцентиль расстояний, как в bench_v2). Считается дважды:
      по чертежам и по планировкам (среднее по группам одинаковых планировок из data/layouts.json (train/layouts.py)).
  Модель построена (80%): выданные / все квартиры.     Ошибка масштаба (медиана 2%): |m - m_разметки| / m_разметки.
  Тип помещения (95%): доля сопоставленных помещений с верным типом (балкон, лоджия, терраса - один тип).
  Полнота и точность дверей и окон (90%): объект найден, если центры не дальше 0,3 м поперёк и он перекрывает
      объект разметки не меньше чем на половину его длины.   Сторона петли (90%): петля не дальше 25 см и сторона
      открывания верна, среди найденных дверей.
Доверительный интервал главной метрики - Уилсона, 95%. Срезы: косые стены, 8+ помещений, числа с сайта / с чертежа.
usage: python doc_metrics.py <labels v3> <preds dir> <codes file> <layouts.json> [--out report.json]"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, Polygon

GROUP = {"b": "blt", "l": "blt", "t": "blt"}
THRESHOLDS = {
    "whole_flat": 0.90,
    "built": 0.80,
    "scale_err_median": 0.02,
    "kind": 0.95,
    "doors_recall": 0.90,
    "doors_precision": 0.90,
    "windows_recall": 0.90,
    "windows_precision": 0.90,
    "hinge": 0.90,
}


def poly(ring):
    p = Polygon(ring).buffer(0)
    return p if p.geom_type == "Polygon" else (max(p.geoms, key=lambda g: g.area) if not p.is_empty else Polygon())


def rect_found(p, t, tol_px):
    """Центры не дальше tol поперёк, перекрытие вдоль не меньше половины длины объекта разметки."""
    axis = 0 if t[2] - t[0] >= t[3] - t[1] else 1
    cross = abs((p[1 - axis] + p[3 - axis]) / 2 - (t[1 - axis] + t[3 - axis]) / 2)
    overlap = min(p[axis + 2], t[axis + 2]) - max(p[axis], t[axis])
    return cross <= tol_px and overlap >= 0.5 * (t[axis + 2] - t[axis])


def match_rects(preds, truths, tol_px):
    used, pairs = set(), []
    for ti, t in enumerate(truths):
        for pi, p in enumerate(preds):
            if pi not in used and rect_found(p, t, tol_px):
                used.add(pi)
                pairs.append((ti, pi))
                break
    return pairs


def flat(label, pred):
    m = label["m_per_px"]
    truths = [(poly(r["polygon"]), r) for r in label["rooms"]]
    preds = [(poly(r["polygon"]), r) for r in pred.get("rooms", []) if len(r.get("polygon", [])) >= 3]
    iou = np.zeros((len(truths), len(preds)))
    for i, (tp, _) in enumerate(truths):
        for j, (pp, _) in enumerate(preds):
            u = tp.union(pp).area
            iou[i, j] = tp.intersection(pp).area / u if u else 0.0
    matched = []
    if truths and preds:
        ri, ci = linear_sum_assignment(-iou)
        matched = [(i, j) for i, j in zip(ri, ci, strict=True) if iou[i, j] >= 0.5]
    pm = pred.get("m_per_px")
    area_ok = edge_ok = kind_ok = 0
    for i, j in matched:
        tp, tr = truths[i]
        pp, pr = preds[j]
        if pm and abs(pp.area * pm * pm - tr["area_m2"]) <= 0.05 * tr["area_m2"]:
            area_ok += 1
        ds = []
        for a, b in zip(list(tp.exterior.coords), list(tp.exterior.coords)[1:], strict=False):
            seg = LineString([a, b])
            n = max(2, int(seg.length * m / 0.05))
            ds += [pp.exterior.distance(seg.interpolate(k / (n - 1), normalized=True)) * m for k in range(n)]
        edge_ok += bool(ds) and float(np.percentile(ds, 90)) <= 0.05
        kind_ok += pr.get("kind") is not None and GROUP.get(pr["kind"], pr["kind"]) == GROUP.get(tr["kind"], tr["kind"])
    issued = not pred.get("refused", True)
    all_found = len(matched) == len(truths) == len(preds)
    whole = issued and all_found and area_ok == edge_ok == len(matched)
    tol = 0.3 / m
    d_t = [d for d in label["doors"] if d["class"] != "balcony"]
    d_p = [d for d in pred.get("doors", []) if d.get("class") != "balcony"]
    dpairs = match_rects([d["rect"] for d in d_p], [d["rect"] for d in d_t], tol)
    w_t, w_p = [w["rect"] for w in label["windows"]], [w["rect"] for w in pred.get("windows", [])]
    wpairs = match_rects(w_p, w_t, tol)
    rooms_lab = {r["id"]: r["polygon"] for r in label["rooms"]}
    hinge_ok = 0
    for ti, pi in dpairs:
        ld, pd = d_t[ti], d_p[pi]
        near = "hinge" in pd and math.dist(pd["hinge"], ld["hinge"]) * m <= 0.25
        x0, y0, x1, y1 = pd["rect"]
        probe = {
            "u": ((x0 + x1) / 2, y0 - 12),
            "d": ((x0 + x1) / 2, y1 + 12),
            "l": (x0 - 12, (y0 + y1) / 2),
            "r": (x1 + 12, (y0 + y1) / 2),
        }.get(pd.get("swing"))
        into = rooms_lab.get(ld.get("swing_into"))
        side = into is None or (probe is not None and Polygon(into).buffer(0).contains(Point(probe)))
        hinge_ok += near and side
    return {
        "issued": issued,
        "whole": bool(whole),
        "rooms_truth": len(truths),
        "rooms_pred": len(preds),
        "rooms_matched": len(matched),
        "kind_ok": kind_ok,
        "area_ok": area_ok,
        "edge_ok": edge_ok,
        "scale_err": abs(pm - m) / m if pm else None,
        "doors_truth": len(d_t),
        "doors_pred": len(d_p),
        "doors_hit": len(dpairs),
        "hinge_ok": hinge_ok,
        "windows_truth": len(w_t),
        "windows_pred": len(w_p),
        "windows_hit": len(wpairs),
        "slanted": bool(label.get("slanted")),
        "big": len(truths) >= 8,
        "numbers_source": label.get("numbers_source"),
    }


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    c, h = (
        (p + z * z / (2 * n)) / (1 + z * z / n),
        z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n),
    )
    return (c - h, c + h)


def summary(rows, layout_of):
    s = lambda k: sum(r[k] for r in rows.values())  # noqa: E731
    issued = {c: r for c, r in rows.items() if r["issued"]}
    whole_n = sum(r["whole"] for r in issued.values())
    groups = {}
    for c, r in issued.items():
        groups.setdefault(layout_of.get(c, c), []).append(r["whole"])
    ratio = lambda a, b: a / b if b else None  # noqa: E731
    scale = [r["scale_err"] for r in issued.values() if r["scale_err"] is not None]
    out = {
        "flats": len(rows),
        "issued": len(issued),
        "built": ratio(len(issued), len(rows)),
        "whole_flat": ratio(whole_n, len(issued)),
        "whole_flat_ci95": wilson(whole_n, len(issued)),
        "whole_flat_by_layout": float(np.mean([np.mean(g) for g in groups.values()])) if groups else None,
        "layouts": len(groups),
        "scale_err_median": float(np.median(scale)) if scale else None,
        "kind": ratio(s("kind_ok"), s("rooms_matched")),
        "rooms_recall": ratio(s("rooms_matched"), s("rooms_truth")),
        "rooms_precision": ratio(s("rooms_matched"), s("rooms_pred")),
        "doors_recall": ratio(s("doors_hit"), s("doors_truth")),
        "doors_precision": ratio(s("doors_hit"), s("doors_pred")),
        "windows_recall": ratio(s("windows_hit"), s("windows_truth")),
        "windows_precision": ratio(s("windows_hit"), s("windows_pred")),
        "hinge": ratio(s("hinge_ok"), s("doors_hit")),
    }
    out["passed"] = {
        k: (out[k] is not None and (out[k] <= v if k == "scale_err_median" else out[k] >= v))
        for k, v in THRESHOLDS.items()
    }
    return out


def main():
    labels, preds, codes_f, layouts_f = (Path(a) for a in sys.argv[1:5])
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    layout_of = {c: rep for rep, members in json.loads(layouts_f.read_text()).items() for c in members}
    rows = {}
    for code in codes_f.read_text().split():
        pf = preds / f"{code}.json"
        rows[code] = flat(
            json.loads((labels / f"{code}.json").read_text()), json.loads(pf.read_text()) if pf.exists() else {}
        )
    rep = {"all": summary(rows, layout_of)}
    for name, keep in (
        ("slanted", lambda r: r["slanted"]),
        ("straight", lambda r: not r["slanted"]),
        ("rooms_8plus", lambda r: r["big"]),
        ("numbers_site", lambda r: r["numbers_source"] == "site"),
        ("numbers_floor", lambda r: r["numbers_source"] != "site"),
    ):
        sub = {c: r for c, r in rows.items() if keep(r)}
        if sub:
            rep[name] = summary(sub, layout_of)
    print(json.dumps(rep["all"], ensure_ascii=False, indent=1))
    if out:
        out.write_text(json.dumps({"report": rep, "flats": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
