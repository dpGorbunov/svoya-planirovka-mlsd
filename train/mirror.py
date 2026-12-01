"""Зеркальные копии обучающих чертежей (аугментация, считается заранее). Папка вывода задаётся аргументом;
исходный SVG ПИК отражается относительно центра, каждое число отражается обратно, чтобы цифры читались; разметка
отражается арифметически (x -> w - x, обход контуров обратный, у дверей отражается петля).
Нужны каталог ПИК и модули сборки датасета из ~/svoya-ml (render-venv).
usage: render-venv/bin/python mirror.py <out dir> <codes file>"""

import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cairosvg
from PIL import Image

sys.path.insert(0, "/home/dima/svoya-ml")
import build_dataset_v1 as B
import pik_render as R

V2 = Path.home() / "svoya-ml/dataset-pik-v2"
OUT = Path(sys.argv[1])
originals = json.loads((Path.home() / "svoya-data/pik-areas/plans-index.json").read_text())
SVG_OPEN = re.compile(r"<svg\b[^>]*>", re.S)
TEXT_TAG = re.compile(r"<text\b[^>]*>")


def mirror_svg(svg):
    vb = B.VIEWBOX.search(svg)
    vx, vy, vw, vh = (float(v) for v in vb.group(1).split())

    def flip_text(m):
        tag = m.group(0)
        tag = (
            re.sub(r'transform="([^"]*)"', lambda t: f'transform="{t.group(1)} scale(-1,1)"', tag, count=1)
            if 'transform="' in tag
            else tag.replace("<text", '<text transform="scale(-1,1)"', 1)
        )
        if "text-anchor" in tag:
            tag = tag.replace("text-anchor: middle", "text-anchor: middle").replace(
                'text-anchor="middle"', 'text-anchor="middle"'
            )
            tag = re.sub(r"text-anchor:\s*start", "text-anchor: end", tag)
            tag = tag.replace('text-anchor="start"', 'text-anchor="end"')
        else:
            tag = tag.replace("<text", '<text text-anchor="end"', 1)
        return tag

    svg = TEXT_TAG.sub(flip_text, svg)
    open_tag = SVG_OPEN.search(svg)
    head, body = svg[: open_tag.end()], svg[open_tag.end() :]
    close = body.rfind("</svg>")
    return head + f'<g transform="translate({2 * vx + vw},0) scale(-1,1)">' + body[:close] + "</g>" + body[close:]


def mirror_label(lab):
    w = lab["w"]
    mx = lambda x: round(w - x, 1)  # noqa: E731
    out = dict(lab)
    out["code"] = lab["code"] + "-m"
    out["mirror_of"] = lab["code"]
    out["rooms"] = [dict(r, polygon=[[mx(x), y] for x, y in reversed(r["polygon"])]) for r in lab["rooms"]]
    rect = lambda r: [mx(r[2]), r[1], mx(r[0]), r[3]]  # noqa: E731
    out["doors"] = [dict(d, rect=rect(d["rect"]), hinge=[mx(d["hinge"][0]), d["hinge"][1]]) for d in lab["doors"]]
    out["windows"] = [dict(wd, rect=rect(wd["rect"])) for wd in lab["windows"]]
    out["walls"] = [rect(wl) for wl in lab["walls"]]
    return out


def one(code):
    lab = json.loads((V2 / "labels" / f"{code}.json").read_text())
    catalog_svg = (B.CAT / lab["folder"] / "план.svg").read_text(encoding="utf-8")
    name = originals.get(R.key(catalog_svg))
    if not name:
        return code, "no original"
    src = B.CAT / ".cache" / "plans" / name
    if not src.exists():
        return code, "no original file"
    original = src.read_text(encoding="utf-8", errors="replace")
    vb = B.VIEWBOX.search(original)
    vx, vy, vw, vh = (float(v) for v in vb.group(1).split())
    k = B.LONG / max(vw, vh)
    w, h = round(vw * k), round(vh * k)
    margin = round(w * R.MARGIN)
    numbers = {r["id"]: r["number"] for r in lab["rooms"] if r.get("number") is not None}
    filled = mirror_svg(R.site_svg(original, numbers))
    png = cairosvg.svg2png(bytestring=filled.encode(), output_width=w, output_height=h, background_color=R.PAPER)
    sheet = Image.new("RGB", (w + 2 * margin, h + 2 * margin), R.PAPER)
    sheet.paste(Image.open(io.BytesIO(png)).convert("RGB"), (margin, margin))
    assert sheet.size == (lab["w"], lab["h"]), (code, sheet.size, lab["w"], lab["h"])
    sheet.save(OUT / "images" / f"{code}-m.png", optimize=True)
    (OUT / "labels" / f"{code}-m.json").write_text(json.dumps(mirror_label(lab), ensure_ascii=False))
    return code, "ok"


if __name__ == "__main__":
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(exist_ok=True)
    codes = Path(sys.argv[2]).read_text().split()
    from collections import Counter

    status = Counter()
    with ProcessPoolExecutor(6) as pool:
        for i, (_code, st) in enumerate(pool.map(one, codes, chunksize=8)):
            status[st] += 1
            if i % 200 == 0:
                print(i, dict(status), flush=True)
    print("done", dict(status), flush=True)
