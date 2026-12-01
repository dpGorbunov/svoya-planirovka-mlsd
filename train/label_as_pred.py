"""Разметка как идеальное предсказание (помещения разметки без масштаба) - проверка общих шагов на эталоне. Дверь -
в формате ответа модели: прямоугольник, петля и сторона открывания u/d/l/r (сторона, где помещение, в которое она
открывается).
usage: python label_as_pred.py <labels v3> <codes file> <out dir>"""

import json
import sys
from pathlib import Path

from shapely.geometry import Point, Polygon


def swing_of(door, rooms):
    """Сторона прямоугольника двери, за которой помещение swing_into; None, если его нет."""
    into = rooms.get(door.get("swing_into"))
    if into is None:
        return None
    x0, y0, x1, y1 = door["rect"]
    probe = {
        "u": ((x0 + x1) / 2, y0 - 12),
        "d": ((x0 + x1) / 2, y1 + 12),
        "l": (x0 - 12, (y0 + y1) / 2),
        "r": (x1 + 12, (y0 + y1) / 2),
    }
    sides = ("u", "d") if x1 - x0 >= y1 - y0 else ("l", "r")
    return next((s for s in sides if into.contains(Point(probe[s]))), None)


labels, codes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
for c in codes.read_text().split():
    lab = json.loads((labels / f"{c}.json").read_text())
    rooms = {r["id"]: Polygon(r["polygon"]).buffer(0) for r in lab["rooms"]}
    (out / f"{c}.json").write_text(
        json.dumps(
            {
                "rooms": [{"kind": r["kind"], "polygon": r["polygon"]} for r in lab["rooms"]],
                "doors": [dict(d, swing=swing_of(d, rooms)) for d in lab["doors"]],
                "windows": [{"rect": w["rect"]} for w in lab["windows"]],
            }
        )
    )
