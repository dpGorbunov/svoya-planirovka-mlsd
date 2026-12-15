"""Отчёт bench.py по эпохе -> строка в val.log и счёт эпохи. Счёт эпохи:
полнота комнат + F1 дверей + F1 окон + доля верных входных дверей. Лучшая эпоха выбирается только по валидации.
usage: python val_line.py <report.json> <epoch> <val.log> <best.json> -> печатает keep или drop"""

import json
import sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text())["report"]
epoch, log, best_f = int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
score = rep["rooms"]["recall"] + rep["doors"]["f1_tol_0.3m"] + rep["windows"]["f1_tol_0.3m"] + rep["entrance_ok"]
line = (
    f"epoch {epoch} rooms recall {rep['rooms']['recall']:.3f} prec {rep['rooms']['precision']:.3f} "
    f"iou {rep['rooms']['mean_iou_of_found']:.3f} numbers {rep['numbers']['read_right']}/{rep['numbers']['truth']} "
    f"doors f1 {rep['doors']['f1_tol_0.3m']:.3f} windows f1 {rep['windows']['f1_tol_0.3m']:.3f} "
    f"entrance {rep['entrance_ok']:.3f} scale err {rep['scale_err_median']:.3f} flats_ok {rep['flats_ok']:.3f} "
    f"score {score:.4f}"
)
with log.open("a") as f:
    f.write(line + "\n")
best = json.loads(best_f.read_text()) if best_f.exists() else {"epoch": None, "score": -1}
if score > best["score"]:
    best_f.write_text(json.dumps({"epoch": epoch, "score": score, "previous": best.get("epoch")}))
    print("keep", best.get("epoch") if best.get("epoch") is not None else "")
else:
    print("drop")
