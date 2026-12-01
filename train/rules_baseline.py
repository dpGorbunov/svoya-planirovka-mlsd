"""Бейзлайн распознавания плана на правилах, без обучения (диздок, Этап 2). Картинки ПИК нарисованы в одном стиле:
стены - сплошная чёрная заливка, фон светлый. Правила:
  помещения - самые тёмные пиксели считаем стенами, разрывы в стенах закрываем на ширину двери (около 4,5 толщины
              стены), замкнутые светлые области внутри квартиры - помещения;
  двери     - закрытый разрыв между двумя помещениями;
  окна      - закрытый разрыв между помещением и улицей, внутри которого нарисованы тонкие линии остекления;
              такой же разрыв без линий - входная дверь;
  тип помещения правила не определяют.
Масштаб, петля двери и отказ - общие шаги для бейзлайна и модели (postprocess.py).
Выход - JSON в формате разметки в пикселях исходной картинки, как у predict.py.
usage: python rules_baseline.py <coco dir> <labels v3> <part> <out dir>"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DARK = 70  # стена: заливка почти чёрная
LINE = 200  # тонкая линия остекления темнее этого
GLASS_SHARE = 0.12  # доля пикселей линий внутри разрыва, начиная с которой разрыв - окно
MIN_ROOM_SHARE = 0.0015  # помещение не меньше этой доли картинки (отсекает щели и обводку)


def walls_of(gray):
    dark = (gray < DARK).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.0004 * gray.size  # цифры и подписи - мелкие тёмные пятна
    return keep[lab].astype(np.uint8)


def close_both(mask, n):
    out = mask.copy()
    for k in (np.ones((1, n), np.uint8), np.ones((n, 1), np.uint8)):
        out |= cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return out


def predict(gray):
    h, w = gray.shape
    walls = walls_of(gray)
    dt = cv2.distanceTransform(walls, cv2.DIST_L2, 3)
    thick = max(4.0, 2 * float(np.percentile(dt[dt > 0], 90))) if (dt > 0).any() else 8.0
    gap = int(round(4.5 * thick))  # дверной проём около 0,9 м при стене около 0,2 м
    # контур квартиры: стены, закрытые на ширину окна, и всё внутри внешнего контура
    outline = close_both(walls, 4 * gap)
    cs, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    flat = np.zeros_like(walls)
    if cs:
        cv2.drawContours(flat, [max(cs, key=cv2.contourArea)], -1, 1, thickness=-1)
    band = flat & (1 - cv2.erode(flat, np.ones((int(2 * thick) + 1,) * 2, np.uint8)))  # полоса наружной стены
    closed = close_both(walls, gap) | band
    free = (flat & (1 - closed)).astype(np.uint8)
    n, lab = cv2.connectedComponents(free, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    rooms, room_ids = [], {}
    for i in range(1, n):
        mask = (lab == i).astype(np.uint8)
        if i in border or mask.sum() < MIN_ROOM_SHARE * h * w:  # у края картинки - не квартира
            continue
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 2.0, True)[:, 0, :].tolist()
        if len(poly) >= 3:
            room_ids[i] = len(rooms)
            rooms.append({"kind": None, "polygon": [[float(x), float(y)] for x, y in poly]})
    doors, windows, entrances = [], [], []
    # двери: компактные закрытые разрывы внутри квартиры между двумя помещениями
    inner = (close_both(walls, gap) & (1 - walls) & (1 - band)).astype(np.uint8)
    gn, glab, gst, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)
    for g in range(1, gn):
        x, y, bw, bh = gst[g, :4]
        if not (1.5 * thick <= max(bw, bh) <= 1.2 * gap and min(bw, bh) <= 2.5 * thick):
            continue
        ring = cv2.dilate((glab == g).astype(np.uint8), np.ones((5, 5), np.uint8))
        if len({room_ids[t] for t in np.unique(lab[ring > 0]) if t in room_ids}) >= 2:
            doors.append({"class": "door", "rect": [float(x), float(y), float(x + bw), float(y + bh)]})
    # окна и входная дверь: разрывы стены на полосе вдоль контура квартиры
    holes = (band & (1 - walls)).astype(np.uint8)
    hn, hlab, hst, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    for g in range(1, hn):
        x, y, bw, bh = hst[g, :4]
        if max(bw, bh) < 3 * thick or min(bw, bh) > 3 * thick or x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        glass = float((gray[y : y + bh, x : x + bw] < LINE).mean())
        (windows if glass >= GLASS_SHARE else entrances).append(
            (glass, [float(x), float(y), float(x + bw), float(y + bh)])
        )
    if entrances:  # входная дверь одна: разрыв с наименьшей долей линий; остальные - окна
        entrances.sort()
        doors.append({"class": "entrance", "rect": entrances[0][1]})
        windows += entrances[1:]
    return {"rooms": rooms, "doors": doors, "windows": [{"rect": r} for _, r in windows]}


def to_label_px(pred, k):
    """Координаты COCO-картинки (длинная сторона 1024) -> пиксели исходной картинки разметки."""
    s = lambda v: v / k  # noqa: E731
    return {
        "rooms": [dict(r, polygon=[[s(x), s(y)] for x, y in r["polygon"]]) for r in pred["rooms"]],
        "doors": [dict(d, rect=[s(v) for v in d["rect"]]) for d in pred["doors"]],
        "windows": [dict(wd, rect=[s(v) for v in wd["rect"]]) for wd in pred["windows"]],
    }


def one(job):
    code, img_path, label_path, out = job
    lab = json.loads(Path(label_path).read_text())
    gray = np.array(Image.open(img_path).convert("L"))
    k = 1024.0 / max(lab["w"], lab["h"])
    pred = to_label_px(predict(gray), k)
    (Path(out) / f"{code}.json").write_text(json.dumps(pred))
    return code


if __name__ == "__main__":
    coco, labels, part, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    ims = json.loads((coco / "annotations" / f"{part}.json").read_text())["images"]
    jobs = [(i["code"], str(coco / part / i["file_name"]), str(labels / f"{i['code']}.json"), str(out)) for i in ims]
    with Pool(int(os.environ.get("WORKERS", 8))) as pool:
        done = list(pool.imap_unordered(one, jobs, chunksize=8))
    print("baseline", part, len(done))
