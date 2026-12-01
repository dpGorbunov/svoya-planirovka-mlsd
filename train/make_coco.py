"""Датасет ПИК v3 и деление из диздока (data/split.csv) -> COCO-файлы, которые читает Raster2Seq:
<out>/{train,val,test}/<code>.png (длинная сторона SIDE) и <out>/annotations/<part>.json.
Чертежи с косыми стенами входят: двери в них все стоят по осям, а окно в косой стене задаётся повёрнутым
четырёхугольником по своему отрезку (толщина - из описанного прямоугольника). Зеркальных копий у косых чертежей нет.
К обучающей части добавляются зеркальные копии (готовые из dataset-pik-v2/aug-mirror и досозданные mirror.py).
Разметка полигона: категория (тип помещения 0-13, дверь 14, входная 15, балконная 16, окно 17),
контур, цифры площади (десятки, единицы, десятые; 10 = нет), m_per_px сохранённой картинки. Углы двери начинаются
с петли на грани в сторону открывания: [петля, второй косяк, второй косяк напротив, петля напротив].
usage: python make_coco.py <split.csv> <dataset v3> <out> <mirror dir> [<mirror dir> ...]"""

import csv
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

SIDE = 1024
KINDS = "ckrhsgfbltupdo"
DOOR = {"door": 14, "entrance": 15, "balcony": 16}
WINDOW = 17
CATEGORIES = (
    [{"id": i, "name": k} for i, k in enumerate(KINDS)]
    + [{"id": v, "name": f"door:{k}"} for k, v in DOOR.items()]
    + [{"id": WINDOW, "name": "window"}, {"id": 18, "name": "undefined"}]
)


def digits(number):
    if number is None:
        return [10, 10, 10]
    n = int(round(float(number) * 10))
    return [min(9, n // 100), (n // 10) % 10, n % 10]


def centroid(poly):
    return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)


def door_corners(d, rooms):
    x0, y0, x1, y1 = d["rect"]
    axis = 0 if x1 - x0 >= y1 - y0 else 1
    into = rooms.get(d.get("swing_into"))
    if into is None:  # открывается наружу: грань от помещения, в котором дверь
        frm = rooms.get(d.get("room_from")) or rooms.get(d.get("room_to"))
        c = centroid(frm) if frm else ((x0 + x1) / 2, (y0 + y1) / 2 + 1)
        away = True
    else:
        c = centroid(into)
        away = False
    lo, hi = (y0, y1) if axis == 0 else (x0, x1)
    face = lo if (c[1 - axis] < (lo + hi) / 2) != away else hi
    back = hi if face == lo else lo
    hx = d["hinge"][axis]
    a, b = (x0, x1) if axis == 0 else (y0, y1)
    h_along, o_along = (a, b) if abs(hx - a) <= abs(hx - b) else (b, a)

    def pt(along, cross):
        return [along, cross] if axis == 0 else [cross, along]

    return [pt(h_along, face), pt(o_along, face), pt(o_along, back), pt(h_along, back)]


def window_quad(wd):
    """Окно по осям - его прямоугольник; окно в косой стене - прямоугольник вдоль отрезка той же толщины."""
    x0, y0, x1, y1 = wd["rect"]
    seg = wd.get("segment")
    if seg:
        (ax, ay), (bx, by) = seg
        length = math.hypot(bx - ax, by - ay)
        ang = math.atan2(by - ay, bx - ax)
        c, s_ = abs(math.cos(ang)), abs(math.sin(ang))
        if length > 0 and min(c, s_) > math.sin(math.radians(1)):
            # описанный прямоугольник: ширина = L*cos + t*sin, высота = L*sin + t*cos -> t по лучше обусловленной оси
            t = (x1 - x0 - length * c) / s_ if s_ >= c else (y1 - y0 - length * s_) / c
            t = max(t, 1.0)
            nx, ny = -(by - ay) / length * t / 2, (bx - ax) / length * t / 2
            return [[ax + nx, ay + ny], [bx + nx, by + ny], [bx - nx, by - ny], [ax - nx, ay - ny]]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def one(job):
    code, part, src, out = job
    lab = json.loads((src / "labels" / f"{code}.json").read_text())
    img = Image.open(src / "images" / f"{code}.png").convert("RGB")
    k = SIDE / max(img.width, img.height)
    w, h = max(1, round(img.width * k)), max(1, round(img.height * k))
    img.resize((w, h), Image.BICUBIC).save(out / part / f"{code}.png")
    m_per_px = lab["m_per_px"] / k
    rooms = {r["id"]: r["polygon"] for r in lab["rooms"]}
    polys = [
        (KINDS.index(r["kind"]), r["polygon"], digits(r.get("number"))) for r in lab["rooms"] if r["kind"] in KINDS
    ]
    polys += [(DOOR[d["class"]], door_corners(d, rooms), [10, 10, 10]) for d in lab["doors"]]
    polys += [(WINDOW, window_quad(wd), [10, 10, 10]) for wd in lab["windows"]]
    anns = []
    for cat, poly, dg in polys:
        flat = [round(v * k, 2) for x, y in poly for v in (x, y)]
        px, py = flat[0::2], flat[1::2]
        area = 0.5 * abs(sum(px[i] * py[(i + 1) % len(px)] - px[(i + 1) % len(px)] * py[i] for i in range(len(px))))
        anns.append(
            {
                "category_id": cat,
                "segmentation": [flat],
                "bbox": [min(px), min(py), max(px) - min(px), max(py) - min(py)],
                "area": area,
                "iscrowd": 0,
                "digits": dg,
                "m_per_px": m_per_px,
            }
        )
    return code, part, w, h, m_per_px, anns


def jobs_for(split_csv, v3, out, mirror_dirs):
    rows = list(csv.DictReader(open(split_csv)))
    slanted = {r["code"] for r in rows if json.loads((v3 / "labels" / f"{r['code']}.json").read_text()).get("slanted")}
    jobs = [(r["code"], r["part"], v3, out) for r in rows]
    train = {r["code"] for r in rows if r["part"] == "train" and r["code"] not in slanted}
    found = set()
    for d in mirror_dirs:
        for p in sorted((d / "labels").glob("*-m.json")):
            code = p.stem[:-2]
            if code in train and code not in found:
                found.add(code)
                jobs.append((p.stem, "train", d, out))
    return jobs, slanted, train - found


if __name__ == "__main__":
    split_csv, v3, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    jobs, slanted, no_mirror = jobs_for(split_csv, v3, out, [Path(p) for p in sys.argv[4:]])
    print(f"косых {len(slanted)} (без зеркал), прямых обучающих без зеркала {len(no_mirror)}", flush=True)
    for part in ("train", "val", "test"):
        (out / part).mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    coco = {p: {"images": [], "annotations": [], "categories": CATEGORIES} for p in ("train", "val", "test")}
    with Pool(8) as pool:
        for n, (code, part, w, h, m_per_px, anns) in enumerate(pool.imap_unordered(one, jobs, chunksize=16)):
            iid = len(coco[part]["images"]) + 1
            coco[part]["images"].append(
                {"id": iid, "file_name": f"{code}.png", "width": w, "height": h, "m_per_px": m_per_px, "code": code}
            )
            for a in anns:
                coco[part]["annotations"].append({**a, "id": len(coco[part]["annotations"]) + 1, "image_id": iid})
            if n % 2000 == 0:
                print(n, flush=True)
    for part in coco:
        (out / "annotations" / f"{part}.json").write_text(json.dumps(coco[part]))
    print({p: (len(coco[p]["images"]), len(coco[p]["annotations"])) for p in coco})
