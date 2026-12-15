"""Все отчёты eNNNN.json по эпохам -> val.log по порядку эпох (val_line.py) и лучшая эпоха (best.json) по счёту
val_line.py; чекпойнты эпох, кроме лучшей, удаляются (checkpoint.pth для продолжения обучения остаётся).
usage: python val_finalize.py <runs/JOB>"""

import json
import subprocess
import sys
from pathlib import Path

run = Path(sys.argv[1])
val = run / "val"
ck = run / run.name
reports = sorted(val.glob("e[0-9][0-9][0-9][0-9].json"))
log, best = val / "val.log", val / "best.json"
for f in (log, best):
    f.unlink(missing_ok=True)
for r in reports:
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("val_line.py")),
            str(r),
            str(int(r.stem[1:])),
            str(log),
            str(best),
        ],
        check=True,
        capture_output=True,
    )
b = json.loads(best.read_text())
removed = [p.name for p in sorted(ck.glob("checkpoint0*.pth")) if int(p.stem[len("checkpoint") :]) != b["epoch"]]
for name in removed:
    (ck / name).unlink()
print(f"эпох оценено {len(reports)}, лучшая {b['epoch']} (счёт {b['score']:.4f}), удалены чекпойнты: {removed}")
