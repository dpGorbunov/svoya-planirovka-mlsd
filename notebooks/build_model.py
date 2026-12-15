"""Собирает notebooks/model.ipynb. Запуск: python build_model.py <путь к ipynb>."""
# ruff: noqa: E501

import sys

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Распознавание плана квартиры: бейзлайн и модель

Задача (Этап 2 диздока): по картинке планировки получить план квартиры в метрах - помещения с типом, двери, окна,
масштаб. Сравниваем две системы:
- **бейзлайн** - правила по пикселям, без обучения;
- **модель** - нейросеть Raster2Seq, обученная на наших данных.

Ответ обеих систем проходит одну и ту же постобработку. Оценка - метрики диздока на отложенном тесте, тест
используется один раз. Картинки, разметка и веса в репозиторий не выкладываются.
""")

code("""
import json
import re
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Polygon

DATASET = Path.home() / "svoya-ml" / "dataset-pik-v3"  # картинки и разметка, вне репозитория
RUN = Path("..") / "runs" / "pik_split_cc5k"  # логи и отчёты обучения, вне репозитория
SPLIT = pd.read_csv("../data/split.csv")
LAYOUTS = json.loads(Path("../data/layouts.json").read_text())  # группы планировок: train/layouts.py

sns.set_theme(style="whitegrid", font_scale=0.9)
plt.rcParams["figure.dpi"] = 150
pd.set_option("display.width", 160)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
""")

# ---------------------------------------------------------------- 1
md("""
## 1. Данные

Деление на части - из EDA: по планировкам (группам одинаковых чертежей), чтобы одна планировка не попала в обучение и
тест одновременно. Чертежи с косыми стенами есть во всех частях. Обучающая часть дополнена зеркальными копиями чертежей.
""")

code("""
coco = {part: load_json(Path("..") / "runs" / "data" / "coco" / "annotations" / f"{part}.json") for part in ("train", "val", "test")}
slanted = {c for c in SPLIT.code if load_json(DATASET / "labels" / f"{c}.json").get("slanted")}
rows = []
for part, a in coco.items():
    codes = [i["code"] for i in a["images"]]
    orig = [c for c in codes if not c.endswith("-m")]
    rows.append({"часть": part, "чертежей": len(orig), "из них с косыми стенами": len(set(orig) & slanted),
                 "зеркальных копий": len(codes) - len(orig)})
pd.DataFrame(rows).set_index("часть")
""")

code("""
layout_of = {c: g for g, members in LAYOUTS.items() for c in members}
parts = {p: {i["code"].removesuffix("-m") for i in a["images"]} for p, a in coco.items()}
layouts = {p: {layout_of.get(c, c) for c in cs} for p, cs in parts.items()}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    print(f"{a} и {b}: общих чертежей {len(parts[a] & parts[b])}, общих планировок {len(layouts[a] & layouts[b])}")
""")

# ---------------------------------------------------------------- 2
md("""
## 2. Бейзлайн на правилах

`train/rules_baseline.py`:
- самые тёмные пиксели - стены;
- замкнутые светлые области внутри квартиры - помещения;
- разрыв стены между двумя помещениями - дверь;
- разрыв наружной стены с линиями остекления - окно, без линий - входная дверь.

Тип помещения правила не определяют. Цвета на рисунках: зелёный - помещения, красный - двери, оранжевый - входная
дверь, синий - окна.
""")

code("""
import sys

sys.path.insert(0, "../train")
from rules_baseline import predict as rules_predict  # noqa: E402


def crop(ax, image):
    ys, xs = np.where(image[..., :3].min(axis=2) < 0.85)
    ax.set_xlim(xs.min() - 20, xs.max() + 20)
    ax.set_ylim(ys.max() + 20, ys.min() - 20)
    ax.set_axis_off()


def draw_pred(ax, pred, color_rooms="green"):
    for r in pred["rooms"]:
        ax.add_patch(MplPolygon(r["polygon"], fill=False, edgecolor=color_rooms, lw=1.5))
    for d in pred["doors"]:
        x0, y0, x1, y1 = d["rect"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.8, edgecolor="orange" if d["class"] == "entrance" else "red"))
    for w in pred["windows"]:
        x0, y0, x1, y1 = w["rect"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1.8, edgecolor="blue"))


def show_flats(codes, rows, title_size=9):
    \"\"\"rows: [(подпись, функция code -> ответ, цвет помещений)] - строка рисунков на каждую.\"\"\"
    fig, axes = plt.subplots(len(rows), len(codes), figsize=(4.5 * len(codes), 4.5 * len(rows)), squeeze=False)
    for col, code_ in enumerate(codes):
        image = mpimg.imread(DATASET / "images" / f"{code_}.png")
        for row, (label, get, color) in enumerate(rows):
            ax = axes[row, col]
            ax.imshow(image)
            draw_pred(ax, get(code_), color_rooms=color)
            crop(ax, image)
            ax.set_title(f"{code_}: {label(code_) if callable(label) else label}", fontsize=title_size)
    plt.tight_layout()
    plt.show()


def rules_on(code_):
    image = mpimg.imread(DATASET / "images" / f"{code_}.png")
    return rules_predict((image[..., :3].mean(axis=2) * 255).astype(np.uint8))


show_flats(["2ngt-x-3k-86-8", "1dubr-1-4-2k-49-3", "2ngt-x-1k-31-2"], [("бейзлайн", rules_on, "green")], title_size=10)
""")

# ---------------------------------------------------------------- 3
md("""
## 3. Модель и обучение

**Модель.** Raster2Seq: энкодер картинки и декодер, который выдаёт план последовательностью токенов - тип объекта и
углы его контура. Наш патч к коду авторов (`train/raster2seq.patch`):
- 14 типов помещений, двери трёх видов (межкомнатная, входная, балконная) и окна;
- отдельные головы для цифр площади и масштаба;
- порядок углов двери задаёт петлю и сторону открывания.

**Обучение.**
- Старт - публичные веса авторов, обученные на чужом наборе планировок (CubiCasa5K): наших чертежей они не видели.
- Аугментации: масштаб 60-100%, случайное положение в кадре, повороты на 90°, зеркальные копии.
- Батч 32 на двух GPU H200, lr 4e-4 (у энкодера 4e-5), 60 эпох, на 40-й эпохе lr снижается в 10 раз.
- Код запуска - `train/train.sbatch` (кластер, Slurm).
""")

code("""
print((RUN / "env.log").read_text().split("\\n== ")[0].strip())  # окружение запуска: GPU, версии, хэши весов и кода
""")

code("""
log = pd.DataFrame([json.loads(line) for line in (RUN / "pik_split_cc5k" / "log.txt").read_text().splitlines() if line.strip()])
log = log.drop_duplicates("epoch", keep="last").set_index("epoch")
log = log[log.index < 60]  # 60 эпох основного запуска
losses = {"train_loss": "общая", "train_loss_ce": "токены", "train_loss_coords": "координаты", "train_loss_ce_room": "тип помещения",
          "train_loss_digits": "цифры площади", "train_loss_scale": "масштаб"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
log[[k for k in losses if k in log]].rename(columns=losses).plot(ax=axes[0], logy=True)
axes[0].set(title="Потери на обучении", xlabel="эпоха", ylabel="потеря (лог. шкала)")
log["train_lr"].plot(ax=axes[1], logy=True, color="black")
axes[1].set(title="Скорость обучения (lr)", xlabel="эпоха")
plt.tight_layout()
plt.show()
stamps = dict(re.findall(r"^Epoch: \\[(\\d+)\\] Total time: (\\d+:\\d+:\\d+)", (RUN / "train.out").read_text(), flags=re.M))
times = [sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":")))) for e, t in stamps.items() if int(e) < 60]
print(f"эпоха - {np.median(times):.0f} с, всё обучение - {sum(times) / 60:.0f} мин")
""")

# ---------------------------------------------------------------- 4
md("""
## 4. Выбор эпохи

Эпохи оцениваются на валидации (818 чертежей, `train/bench.py`): помещение найдено, если пересекается с разметкой
не меньше чем на половину (IoU от 0,5) и тип совпадает; дверь и окно - если центр не дальше 0,3 м. Счёт эпохи - сумма
полноты помещений, F1 дверей, F1 окон и доли верных входных дверей. Берём эпоху с лучшим счётом.
""")

code("""
val = []
for f in sorted((RUN / "val").glob("e[0-9][0-9][0-9][0-9].json")):
    r = load_json(f)["report"]
    val.append({"эпоха": int(f.stem[1:]), "помещения: полнота": r["rooms"]["recall"], "помещения: точность": r["rooms"]["precision"],
                "двери F1": r["doors"]["f1_tol_0.3m"], "окна F1": r["windows"]["f1_tol_0.3m"], "входная дверь": r["entrance_ok"]})
val = pd.DataFrame(val).set_index("эпоха")
val = val[val.index < 60]
best = load_json(RUN / "val" / "best.json")["epoch"]
ax = val.plot(figsize=(11, 4), marker="o", ms=3)
ax.axvline(best, color="black", ls="--", lw=1)
ax.axvline(40, color="grey", ls=":", lw=1)
ax.set(title=f"Валидация: штрих - выбранная эпоха {best}, точечная линия - снижение lr", xlabel="эпоха", ylabel="доля")
plt.show()
val.loc[[best]].round(3)
""")

# ---------------------------------------------------------------- 5
md("""
## 5. Постобработка

Ответ бейзлайна и модели проходит одни и те же шаги (`train/postprocess.py`):
1. **Геометрия по чертежу** (`train/plan_post.py`): рёбра помещений выравниваются по осям и прижимаются к нарисованным
   стенам, перекрытия и самопересечения снимаются, двери и окна ставятся точно в проёмы.
2. **Петля двери** - по нарисованным полотну и дуге открывания; если рисунок неразборчив, остаётся петля из ответа.
3. **Масштаб**: OCR читает числа площадей на картинке, масштаб подбирается так, чтобы сумма площадей совпала с суммой
   чисел.
4. **Отказ** - квартира не строится, если:
   - в одном помещении два числа площади (значит, помещение пропущено) или число не попало ни в одно помещение;
   - площадь помещения расходится со своим числом больше чем на 5% (не меньше 0,3 м²) или сумма - больше чем на 2%;
   - контур помещения самопересекается или помещения перекрываются больше чем на 0,2 м²;
   - нет входной двери или площадь квартиры вне 15-250 м².

Шаг 1 нужен модели: она видит план картинкой 512 пикселей, пиксель - 2-5 см квартиры, а допуск границы - 5 см.
Сравнение модели без шага 1 и с ним:
""")

code("""
model = load_json(RUN / "test" / "model-doc.json")
nogeo = load_json(RUN / "test" / "model-nogeo-doc.json")
base = load_json(RUN / "test" / "base-test-doc.json")
ref = load_json(RUN / "test" / "ref-doc.json")
names = {"built": "Построена, доля квартир", "whole_flat": "Полностью верна, доля построенных (главная)",
         "whole_flat_by_layout": "то же, среднее по планировкам", "scale_err_median": "Ошибка масштаба, медиана",
         "kind": "Тип помещения верен", "rooms_recall": "Помещения: полнота", "rooms_precision": "Помещения: точность",
         "doors_recall": "Двери: полнота", "doors_precision": "Двери: точность", "windows_recall": "Окна: полнота",
         "windows_precision": "Окна: точность", "hinge": "Сторона петли верна"}
keys = ["built", "whole_flat", "hinge"]
pd.DataFrame({"без шага 1": {names[k]: nogeo["report"]["all"][k] for k in keys},
              "с шагом 1": {names[k]: model["report"]["all"][k] for k in keys}}).round(3)
""")

md("""
Ответ модели до постобработки и после - три случайные построенные квартиры теста. Разница - сантиметры: граница
помещения отходит от разметки до постобработки на 6,5 см, после - на 2,1 см (90-й перцентиль, медиана по квартирам).
""")

code("""
rng = np.random.default_rng(0)
sample = list(rng.choice(sorted(c for c, r in model["flats"].items() if r["issued"]), 3, replace=False))
show_flats(sample, [("ответ модели", lambda c: load_json(RUN / "test" / "model-raw" / f"{c}.json"), "green"),
                    ("после постобработки", lambda c: load_json(RUN / "test" / "model-pp" / f"{c}.json"), "green")])
""")

# ---------------------------------------------------------------- 6
md("""
## 6. Результат на тесте

Квартира **построена**, если постобработка не дала отказа. Построенная квартира **полностью верна**, если:
- все помещения найдены и лишних нет;
- площадь каждого помещения не дальше 5% от разметки;
- граница каждого помещения не дальше 5 см от разметки (90-й перцентиль расстояний).
""")

code("""
def outcome(doc):
    flats = doc["flats"].values()
    return {"построена, полностью верна": sum(r["issued"] and r["whole"] for r in flats),
            "построена, есть ошибка": sum(r["issued"] and not r["whole"] for r in flats),
            "отказ": sum(not r["issued"] for r in flats)}


res = pd.DataFrame({"бейзлайн": outcome(base), "модель": outcome(model)})
res = pd.concat([res, (res / res.sum() * 100).round(1).add_suffix(", %")], axis=1)
print(f"квартир в тесте: {len(model['flats'])}")
res
""")

md("""
Все метрики диздока. Столбец "эталон" - сама разметка, пропущенная через постобработку: какой результат дают шаги
постобработки на идеальном ответе.
""")

code("""
thr = {"whole_flat": ">= 0.90", "built": ">= 0.80", "scale_err_median": "<= 0.02", "kind": ">= 0.95", "doors_recall": ">= 0.90",
       "doors_precision": ">= 0.90", "windows_recall": ">= 0.90", "windows_precision": ">= 0.90", "hinge": ">= 0.90"}
table = pd.DataFrame({"порог": {names[k]: thr.get(k, "") for k in names},
                      "бейзлайн": {names[k]: base["report"]["all"][k] for k in names},
                      "модель": {names[k]: model["report"]["all"][k] for k in names},
                      "эталон": {names[k]: ref["report"]["all"][k] for k in names}})
lo, hi = model["report"]["all"]["whole_flat_ci95"]
print(f"модель, полностью верна: 95%-интервал {lo:.3f}-{hi:.3f}")
table.round(3)
""")

md("""
Модель проходит все пороги, кроме главного: полностью верна 38,5% построенных квартир при пороге 90%.
""")

# ---------------------------------------------------------------- 7
md("""
## 7. Анализ ошибок

**Почему построенная квартира неверна.** Проверяем по отдельности: найдены ли помещения, верны ли площади и границы.
""")

code("""
issued = {c: r for c, r in model["flats"].items() if r["issued"]}
wrong = [r for r in issued.values() if not r["whole"]]
matched = sum(r["rooms_matched"] for r in issued.values())
print(f"построено {len(issued)}, из них с ошибкой {len(wrong)}:")
extra = sum(r["rooms_matched"] < max(r["rooms_truth"], r["rooms_pred"]) for r in wrong)
print(f"  пропущено или лишнее помещение - {extra}")
print(f"  площадь хотя бы одного помещения дальше 5% - {sum(r['area_ok'] < r['rooms_matched'] for r in wrong)}")
print(f"  граница хотя бы одного помещения дальше 5 см - {sum(r['edge_ok'] < r['rooms_matched'] for r in wrong)}")
print(f"по помещениям: площадь в пределах 5% у {sum(r['area_ok'] for r in issued.values()) / matched:.1%}, "
      f"граница в пределах 5 см у {sum(r['edge_ok'] for r in issued.values()) / matched:.1%}")
edges = load_json(RUN / "test" / "model-bench_v2.json")["report"]["edges"]
print(f"отклонение границы, медиана по квартирам: 90-й перцентиль {edges['p90_cm_median']:.1f} см")
""")

md("""
**Причины отказов.**
""")

code("""
reasons = pd.Series([re.sub(r"[0-9.]+", "N", load_json(f).get("refusal") or "построена") for f in (RUN / "test" / "model-pp").glob("*.json")])
reasons[reasons != "построена"].value_counts().rename("квартир").to_frame()
""")

md("""
**Срезы.** Косые стены и большие квартиры - самые трудные.
""")

code("""
slices = {"all": "все", "straight": "прямые стены", "slanted": "косые стены", "rooms_8plus": "8 и больше помещений"}
cols = {"flats": "квартир", "built": "построена", "whole_flat": "полностью верна", "rooms_recall": "помещения: полнота", "hinge": "петля"}
sl = pd.DataFrame({slices[s]: {v: model["report"][s][k] for k, v in cols.items()} for s in slices}).T.round(3)
sl["квартир"] = sl["квартир"].astype(int)
sl
""")

md("""
**Сломанный ответ модели.** Иногда декодер не закрывает контур вовремя: координаты нескольких помещений уходят в один
контур, и контур самопересекается или становится ломаной с десятками вершин. Постобработка такие квартиры либо
исправляет (одно небольшое самопересечение), либо отказывает.
""")

code("""
broken = {}
for f in sorted((RUN / "test" / "model-raw").glob("*.json")):
    rooms = [r["polygon"] for r in load_json(f)["rooms"] if len(r["polygon"]) >= 3]
    bad = sum(not Polygon(p).is_valid for p in rooms)
    if bad:
        broken[f.stem] = (bad, max(len(p) for p in rooms))
fate = pd.Series({c: load_json(RUN / "test" / "model-pp" / f"{c}.json").get("refusal") or "построена" for c in broken})
print(f"квартир со сломанным контуром в ответе модели: {len(broken)} из {len(model['flats'])}")
print(f"  после постобработки построено {(fate == 'построена').sum()}, отказ {(fate != 'построена').sum()}")
print(f"  полностью верных среди построенных: {sum(model['flats'][c]['whole'] for c in fate.index[fate == 'построена'])}")
""")

code("""
examples = sorted(broken, key=lambda c: -broken[c][1])[:2]
show_flats(examples, [("разметка", lambda c: load_json(DATASET / "labels" / f"{c}.json"), "purple"),
                      (lambda c: f"ответ модели, итог: {fate[c]}", lambda c: load_json(RUN / "test" / "model-raw" / f"{c}.json"), "green")])
""")

md("""
**Худшие из построенных квартир** - то, что получил бы пользователь: больше всего пропущенных и лишних помещений, затем
помещений с неверной площадью. Сверху разметка, снизу ответ модели после постобработки.
""")

code("""
flats = pd.DataFrame(model["flats"]).T
flats = flats[flats.issued.astype(bool)]
flats["пропущено_и_лишнее"] = (flats.rooms_truth - flats.rooms_matched) + (flats.rooms_pred - flats.rooms_matched)
flats["площадь_мимо"] = flats.rooms_matched - flats.area_ok
worst = list(flats.sort_values(["пропущено_и_лишнее", "площадь_мимо"], ascending=False).head(4).index)
show_flats(worst, [("разметка", lambda c: load_json(DATASET / "labels" / f"{c}.json"), "purple"),
                   ("модель", lambda c: load_json(RUN / "test" / "model-pp" / f"{c}.json"), "green")])
""")

# ---------------------------------------------------------------- 8
md("""
## 8. Выводы

1. **Итог на тесте.** Из 818 квартир модель строит 668 (81,7%, порог 80% пройден). Полностью верны 257 - 38,5%
   построенных при пороге 90%; 150 квартир получают отказ.
2. **Объекты модель находит хорошо.** Помещения - полнота 99,3% и точность 99,1%, тип верен у 99,1%; двери и окна -
   96-98%; петля верна у 98,2%; ошибка масштаба 0,2%. Все эти пороги пройдены. Бейзлайн находит 69% помещений, 31%
   дверей и 30% окон, тип не определяет и строит 6% квартир - обучение модели оправдано.
3. **Ошибки - в границах.** В 410 из 411 неверных квартир граница хотя бы одного помещения дальше 5 см от разметки,
   а пропущенное или лишнее помещение - только в 12. Без шага геометрии полностью верны только 7,5% построенных.
4. **Предел постобработки - 95,3%.** На идеальном ответе (разметке) шаги дают 95,3% полностью верных: шаг геометрии
   сам сдвигает часть верных границ. Разрыв между 38,5% у модели и 95,3% у эталона - точность границ самой модели.
5. **Сломанный ответ** (самопересекающийся контур) - у 66 квартир из 818. Постобработка исправляет или отсекает все: построенных
   квартир со сломанным контуром нет.
6. **Что дальше.** Точность границ: вход 1024 пикселя вместо 512 и более мелкая сетка координат. Косые стены: построено
   69%, полностью верных нет - шаг геометрии ставит рёбра только по осям.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
}
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1], len(cells), "cells")
