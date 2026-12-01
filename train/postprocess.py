"""Общие шаги после распознавания, одинаковые для бейзлайна и модели (диздок, Этап 2):
  1. геометрия по чертежу и петли: plan_post.py. refine:
     рёбра помещений по осям и к заливке стен, перекрытия помещений снимаются, контур без самопересечений; двери и
     окна по проёмам. hinges: сторона петли по нарисованным полотну и дуге открывания; где рисунок слабый,
     петля остаётся та, что пришла на вход (у модели - порядок углов двери);
  2. масштаб: OCR (RapidOCR) читает числа площадей, число относится к помещению, внутри которого стоит. Балконы и
     лоджии не участвуют: их число напечатано с понижающим коэффициентом. Число, которое сильно выбивается из
     остальных (масштаб по нему отличается от медианного больше чем на OUTLIER), не учитывается - это ошибка OCR.
     Масштаб подбирается так, чтобы сумма площадей контуров совпала с суммой их чисел;
  3. отказ (определение из EDA ДЗ 2): в одном контуре два числа - помещение пропущено; помещение расходится со своим
     числом больше чем на 5% или 0,3 м², что больше; сумма площадей расходится с суммой чисел больше чем на 2%;
     чисел нет. На эталонной разметке правило по помещениям не проходят 5,9% квартир (EDA). Кроме того:
     помещения пересекаются больше чем на 0,2 м², нет входной двери, площадь квартиры вне
     15-250 м². Против сломанного вывода модели: контур помещения самопересекается; прочитанное число площади не
     попало ни в одно помещение.
Числа сравниваются с тем, что напечатано на картинке, разметку шаг не видит.
usage: python postprocess.py <preds dir> <coco dir> <part> <labels v3> <out dir>"""

import json
import math
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import plan_post
from PIL import Image
from shapely.geometry import Point, Polygon

TOL_SUM, TOL_ROOM_REL, TOL_ROOM_M2, OUTLIER = 0.02, 0.05, 0.3, 0.15
BALCONY = {"b", "l"}
OVERLAP_M2, TOTAL_M2 = 0.2, (15, 250)
GEOMETRY = os.environ.get("GEOMETRY", "1") != "0"  # "0" - без шага 1, для сравнения в ноутбуке
NUMBER = re.compile(r"^\d{1,3}(?:[.,]\d{1,2})?$")
_ocr = None


def read_numbers(rgb):
    """Числа площадей на картинке: [(значение, (x, y) центра)]."""
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        # явное число потоков: иначе onnxruntime привязывает потоки к ядрам вне набора CPU задания Slurm и падает
        _ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    res, _ = _ocr(rgb)
    out = []
    for box, text, _score in res or []:
        t = text.strip().replace(" ", "")
        if NUMBER.match(t):
            v = float(t.replace(",", "."))
            if 0.5 <= v <= 300:
                out.append((v, (sum(p[0] for p in box) / 4, sum(p[1] for p in box) / 4)))
    return out


def geometry(pred, gray):
    """Шаг 1 в пикселях разметки: refine и hinges из plan_post. На вход дверь - углы своего прямоугольника (refine
    берёт из них только рамку); масштаб - голова модели или предварительный по числам (rough_scale), без него -
    0,006 м на пиксель, как в refine."""
    if not pred.get("rooms"):
        return pred
    src = dict(
        pred,
        doors=[dict(d, corners=corners_of(d)) for d in pred.get("doors", [])],
        windows=pred.get("windows", []),
        m_per_px=pred.get("m_per_px") or 0.006,
    )
    given = {json.dumps(d["corners"]): d.get("swing") for d in src["doors"]}
    out = plan_post.hinges(plan_post.refine(src, gray), gray)
    doors = []
    for d in out["doors"]:
        swing = given.get(json.dumps(d["corners"]))
        if d["hinge_source"] == "weak" and swing:
            d = dict(d, swing=swing, hinge=hinge_on(d["rect"], d["corners"][0], swing), hinge_source="input")
        doors.append({k: v for k, v in d.items() if k != "corners"})
    return dict(pred, rooms=out["rooms"], doors=doors, windows=out["windows"])


def corners_of(d):
    """Дверь углами, как в разметке: петля, второй косяк на стороне открывания, дальше по кругу; без петли - углы
    прямоугольника (refine берёт из них только рамку)."""
    x0, y0, x1, y1 = d["rect"]
    if d.get("swing") not in ("u", "d", "l", "r") or "hinge" not in d:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    hx, hy = d["hinge"]
    if d["swing"] in ("u", "d"):
        face, back = (y0, y1) if d["swing"] == "u" else (y1, y0)
        hx, ox = (x0, x1) if abs(hx - x0) <= abs(hx - x1) else (x1, x0)
        return [[hx, face], [ox, face], [ox, back], [hx, back]]
    face, back = (x0, x1) if d["swing"] == "l" else (x1, x0)
    hy, oy = (y0, y1) if abs(hy - y0) <= abs(hy - y1) else (y1, y0)
    return [[face, hy], [face, oy], [back, oy], [back, hy]]


def hinge_on(rect, hinge, swing):
    """Петля на уточнённом прямоугольнике: у ближнего к прежней петле косяка, на стороне открывания."""
    x0, y0, x1, y1 = rect
    if swing in ("u", "d"):
        return [x0 if abs(hinge[0] - x0) <= abs(hinge[0] - x1) else x1, y0 if swing == "u" else y1]
    return [x0 if swing == "l" else x1, y0 if abs(hinge[1] - y0) <= abs(hinge[1] - y1) else y1]


def rough_scale(pred, numbers):
    """Предварительный масштаб для шага 1, когда своего нет (бейзлайн, эталон): медиана по помещениям (не балконам)
    с одним числом внутри исходного контура; None без таких чисел."""
    implied = []
    for r in pred.get("rooms", []):
        p = Polygon(r["polygon"]).buffer(0)
        vs = [v for v, c in numbers if p.contains(Point(c))]
        if len(vs) == 1 and r.get("kind") not in BALCONY and p.area > 0:
            implied.append(math.sqrt(vs[0] / p.area))
    return float(np.median(implied)) if implied else None


def process(pred, rgb, k, gray):
    """pred в пикселях разметки; rgb - COCO-картинка; k - пиксели COCO на пиксель разметки; gray - картинка
    в пикселях разметки."""
    numbers = [(v, (x / k, y / k)) for v, (x, y) in read_numbers(rgb)]
    if GEOMETRY:
        if not pred.get("m_per_px"):
            pred = dict(pred, m_per_px=rough_scale(pred, numbers))
        pred = geometry(pred, gray)
    doors = pred.get("doors", [])
    polys = [Polygon(r["polygon"]).buffer(0) for r in pred.get("rooms", [])]
    inside = {}
    for v, c in numbers:
        for i, p in enumerate(polys):
            if p.contains(Point(c)):
                inside.setdefault(i, []).append(v)
                break
    out = dict(pred, doors=doors, numbers_read=len(numbers), numbers_in_rooms=sum(len(v) for v in inside.values()))
    rooms = [
        dict(r, number_read=inside[i][0] if len(inside.get(i, [])) == 1 else None)
        for i, r in enumerate(pred.get("rooms", []))
    ]
    out["rooms"] = rooms
    refuse = lambda why: dict(out, m_per_px=out.get("m_per_px", pred.get("m_per_px")), refused=True, refusal=why)  # noqa: E731
    if any(len(v) > 1 for v in inside.values()):
        return refuse("в одном контуре два числа: помещение пропущено")
    if any(not Polygon(r["polygon"]).is_valid for r in rooms):
        return refuse("контур помещения самопересекается")
    if out["numbers_in_rooms"] < out["numbers_read"]:
        return refuse("число площади вне помещений")
    if not any(d.get("class") == "entrance" for d in doors):
        return refuse("нет входной двери")
    use = {i: v[0] for i, v in inside.items() if pred["rooms"][i].get("kind") not in BALCONY and polys[i].area > 0}
    if not use:
        return refuse("нет чисел площадей в помещениях")
    implied = {i: math.sqrt(v / polys[i].area) for i, v in use.items()}
    med = float(np.median(list(implied.values())))
    use = {i: v for i, v in use.items() if abs(implied[i] / med - 1) <= OUTLIER}
    if not use:
        return refuse("числа противоречат друг другу")
    m = math.sqrt(sum(use.values()) / sum(polys[i].area for i in use))
    out.update(m_per_px=m, scale_source="numbers", numbers_used=len(use))
    area = {i: polys[i].area * m * m for i in use}
    if abs(sum(area.values()) / sum(use.values()) - 1) > TOL_SUM:
        return refuse(f"сумма площадей {sum(area.values()):.1f} против суммы чисел {sum(use.values()):.1f}")
    for i, v in use.items():
        if abs(area[i] - v) > max(TOL_ROOM_REL * v, TOL_ROOM_M2):
            return refuse(f"помещение {area[i]:.1f} против числа {v}")
    if any(polys[a].intersection(polys[b]).area * m * m > OVERLAP_M2 for a in range(len(polys)) for b in range(a)):
        return refuse("помещения пересекаются")
    total = sum(p.area for p, r in zip(polys, rooms, strict=True) if r.get("kind") not in {"b", "l", "t"}) * m * m
    if not TOTAL_M2[0] <= total <= TOTAL_M2[1]:
        return refuse(f"площадь квартиры {total:.0f} м²")
    return dict(out, refused=False)


def one(job):
    code, pred_f, img_f, label_f, out = job
    lab = json.loads(Path(label_f).read_text())
    k = 1024.0 / max(lab["w"], lab["h"])
    pred = json.loads(Path(pred_f).read_text()) if Path(pred_f).exists() else {"rooms": [], "doors": [], "windows": []}
    rgb = np.array(Image.open(img_f).convert("RGB"))
    gray = np.array(Image.open(Path(label_f).parent.parent / "images" / f"{code}.png").convert("L"))
    (Path(out) / f"{code}.json").write_text(json.dumps(process(pred, rgb, k, gray)))
    return code


if __name__ == "__main__":
    preds, coco, part, labels, out = (Path(a) for a in sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    ims = json.loads((coco / "annotations" / f"{part}.json").read_text())["images"]
    jobs = [
        (
            i["code"],
            str(preds / f"{i['code']}.json"),
            str(coco / str(part) / i["file_name"]),
            str(labels / f"{i['code']}.json"),
            str(out),
        )
        for i in ims
        if not i["code"].endswith("-m")
    ]
    with Pool(int(os.environ.get("WORKERS", 8))) as pool:
        n = sum(1 for _ in pool.imap_unordered(one, jobs, chunksize=4))
    print("postprocess", part, n)
