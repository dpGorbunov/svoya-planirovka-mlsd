"""Два запуска load_test.py на одной машине. Нужен учебный стенд с Blender и шаблоном ПИК."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def measure(images, folder, name, build=None):
    command = [sys.executable, str(Path(__file__).with_name("load_test.py")), str(images)]
    with (folder / f"{name}.csv").open("x") as output, subprocess.Popen(command, stdout=output) as client:
        try:
            if build:
                if client.poll() is not None:
                    raise RuntimeError("Клиент завершился до запуска Blender")
                while True:
                    build()
                    if client.poll() is not None:
                        break
            if client.wait():
                raise RuntimeError(f"Ошибка клиента в серии {name}")
        finally:
            if client.poll() is None:
                client.terminate()

    with (folder / f"{name}.csv").open() as source:
        rows = list(csv.DictReader(source))
    samples = sorted((int(row["clients"]), int(row["sample"])) for row in rows)
    if samples != [(n, i) for n in (1, 2, 4) for i in range(1, 21)]:
        raise RuntimeError(f"Неполная серия {name}")
    if any(row["model"] != "raster2seq" or row["status"] not in ("ok", "refused") for row in rows):
        raise RuntimeError(f"Проверьте модель и ошибки в {name}.csv")
    for n in (1, 2, 4):
        times = sorted(float(row["seconds"]) for row in rows if int(row["clients"]) == n)
        print(f"{name}, клиентов {n}, p90 {times[17]:.2f} с", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("project", type=Path, help="Копия основного проекта на стенде")
    parser.add_argument("output", type=Path, help="Новый каталог результатов")
    args = parser.parse_args()
    with urlopen("http://127.0.0.1:18404/health", timeout=10) as response:
        if json.load(response)["model"] != "raster2seq":
            parser.error("Нужен локальный Raster2Seq")
    template = args.project / "templates/bp-1-4/bp-1-4-2k-54-9"
    script = args.project / "pipeline/plan3d_pipeline/blender/build.py"
    for path in (script, template / "scene.blend", template / "presets/family.json"):
        if not path.is_file():
            parser.error(f"Нет файла {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    measure(args.images, args.output, "control")
    with (args.output / "blender.log").open("x") as log:

        def build():
            with TemporaryDirectory() as work:
                command = [
                    os.getenv("PLAN3D_BLENDER", "blender"),
                    "--background",
                    "--gpu-backend",
                    "vulkan",
                    str(template / "scene.blend"),
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(script),
                    "--",
                    str(template),
                    str(template / "presets/family.json"),
                    work,
                    "1",
                    "--no-views",
                ]
                start = time.time()
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                size = (Path(work) / "apartment.glb").stat().st_size
                if not size or not json.loads((Path(work) / "result.json").read_text())["validation_ok"]:
                    raise RuntimeError("Blender не собрал корректную сцену")
                print(f"GLB {size} bytes, start {start:.3f}, end {time.time():.3f}", file=log, flush=True)

        measure(args.images, args.output, "with_blender", build)


if __name__ == "__main__":
    main()
