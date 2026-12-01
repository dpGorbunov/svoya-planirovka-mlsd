"""Обученная модель на части COCO (val или test) -> предсказания в формате разметки (пиксели исходной картинки)
для bench.py: помещения (тип, контур, число из голов цифр), двери (класс, прямоугольник, петля = первый угол, сторона
открывания по порядку углов), окна (прямоугольник), m_per_px из головы масштаба. Поток токенов разбирается так же,
как room_generate; логиты класса и цифр суммируются по токенам полигона. Пути к данным
в аргументах, разметка v3.
python predict.py --root <raster2seq> --coco <coco> --labels <labels v3> --checkpoint <ckpt> --split val --out <dir>"""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

_root = sys.argv[sys.argv.index("--root") + 1]
sys.path.insert(0, _root)
os.chdir(_root)
os.environ["WANDB_MODE"] = "disabled"
import main_ddp  # noqa: E402
from datasets.discrete_tokenizer import DiscreteTokenizer  # noqa: E402
from datasets.poly_data import TokenType  # noqa: E402
from datasets.transforms import ResizeAndPad  # noqa: E402
from detectron2.data import transforms as T  # noqa: E402
from models import build_model  # noqa: E402

KINDS = "ckrhsgfbltupdo"
DOOR = {14: "door", 15: "entrance", 16: "balcony"}
WINDOW = 17


class Pictures(Dataset):
    def __init__(self, items, size):
        self.items = items
        self.t = T.AugmentationList([ResizeAndPad((size, size), pad_value=247)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        code, path = self.items[i]
        img = np.array(Image.open(path).convert("RGB"))
        h, w = img.shape[:2]
        aug = T.AugInput(img)
        tf = self.t(aug)
        probe = tf.apply_coords(np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]], dtype=np.float32))
        k = float(np.linalg.norm(probe[1] - probe[0]) / 100.0)
        off = probe[0]
        return {
            "code": code,
            "image": (1 / 255) * torch.as_tensor(aug.image.transpose(2, 0, 1).copy()),
            "k": k,
            "off": off.astype(np.float32),
            "w": w,
            "h": h,
        }


def split_tokens(tokens):
    """Polygons as lists of (x, y) in [0, 1] with their token index ranges (coords only), as _process_predictions."""
    polys, cur, start = [], [], 0
    for j, t in enumerate(tokens):
        if isinstance(t, int):
            if t in (TokenType.sep.value, TokenType.eos.value, TokenType.cls.value, -1):
                if cur:
                    polys.append((cur, start, j))
                    cur = []
                if t in (-1, TokenType.eos.value):
                    break
                start = j + 1
            continue
        cur.append(t)
    if cur:
        polys.append((cur, start, len(tokens)))
    return polys


def decode(tokens, room_logits, digit_logits, log_scale, k, off, w, h, size):
    """One picture's model output -> label-shaped dict in the picture's own pixels."""
    to_px = lambda p: [float((p[0] * (size - 1) - off[0]) / k), float((p[1] * (size - 1) - off[1]) / k)]  # noqa: E731
    out = {"rooms": [], "doors": [], "windows": [], "m_per_px": math.exp(float(log_scale)) / 1000.0 * k}
    counts = {}
    for pts, a, b in split_tokens(tokens):
        if len(pts) < 2:
            continue
        cls = int(room_logits[a:b].sum(0)[:-1].argmax())
        poly = [to_px(p) for p in pts]
        if cls < 14:
            if len(poly) < 3:
                continue
            kind = KINDS[cls]
            counts[kind] = counts.get(kind, 0) + 1
            dg = digit_logits[a:b].sum(0).argmax(-1).tolist()
            number = (
                None
                if dg[0] == 10 and dg[1] == 10
                else (0 if dg[0] == 10 else dg[0]) * 10
                + (0 if dg[1] == 10 else dg[1])
                + (0 if dg[2] == 10 else dg[2]) / 10
            )
            out["rooms"].append({"id": f"{kind}{counts[kind]}", "kind": kind, "polygon": poly, "number": number})
        else:
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            rect = [min(xs), min(ys), max(xs), max(ys)]
            if cls == WINDOW:
                out["windows"].append({"rect": rect})
            elif len(poly) >= 2:
                hinge, other = poly[0], poly[1]
                axis = 0 if abs(other[0] - hinge[0]) >= abs(other[1] - hinge[1]) else 1
                cross = 1 - axis
                face = hinge[cross]
                mid = (rect[cross] + rect[cross + 2]) / 2
                swing = ("u" if face < mid else "d") if axis == 0 else ("l" if face < mid else "r")
                out["doors"].append({"class": DOOR[cls], "rect": rect, "hinge": [hinge[0], hinge[1]], "swing": swing})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ema", action="store_true")
    a = ap.parse_args()
    args = main_ddp.get_args_parser().parse_args(
        [
            "--dataset_name=pik",
            "--semantic_classes=19",
            "--poly2seq",
            "--seq_len",
            "512",
            "--num_bins",
            str(a.bins),
            "--input_channels=3",
            "--per_token_sem_loss",
            "--jointly_train",
            "--converter_version",
            "v3",
            "--use_anchor",
            "--image_size",
            "512",
            "--disable_poly_refine",
            "--dec_attn_concat_src",
            "--ema4eval",
        ]
    )
    if args.disable_poly_refine:
        args.with_poly_refine = False
    device = torch.device("cuda")
    tokenizer = DiscreteTokenizer(num_bins=args.num_bins, seq_len=args.seq_len, add_cls=False)
    args.vocab_size = len(tokenizer)
    model = build_model(args, train=False, tokenizer=tokenizer)
    if isinstance(model, tuple):
        model = model[0]
    model.to(device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = copy.deepcopy(ck["ema"] if a.ema and "ema" in ck else ck["model"])
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing", len(missing), "unexpected", len(unexpected), "epoch", ck.get("epoch"))
    model.eval()
    coco = json.loads((Path(a.coco) / "annotations" / f"{a.split}.json").read_text())
    items = [(im["code"], str(Path(a.coco) / a.split / im["file_name"])) for im in coco["images"]]
    if a.limit:
        items = items[: a.limit]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dl = DataLoader(Pictures(items, args.image_size), batch_size=a.batch, num_workers=4)
    with torch.no_grad():
        for batch in dl:
            x = batch["image"].to(device)
            o = model.forward_inference(x, True)
            tokens = o["gen_out"]
            rl = o["pred_room_logits"].float().cpu().numpy()
            dl_ = o["pred_digit_logits"].float().cpu().numpy()
            sc = o["pred_scale"].float().cpu().numpy()
            for i in range(len(batch["code"])):
                code = batch["code"][i]
                lab = json.loads((Path(a.labels) / f"{code}.json").read_text())
                k_img = 1024.0 / max(
                    lab["w"], lab["h"]
                )  # coco picture -> label pixels: the coco picture is the label's at long side 1024
                pred = decode(
                    tokens[i],
                    rl[i],
                    dl_[i],
                    sc[i],
                    float(batch["k"][i]) * k_img,
                    batch["off"][i].numpy(),
                    lab["w"],
                    lab["h"],
                    args.image_size,
                )
                (out_dir / f"{code}.json").write_text(json.dumps(pred))
    print("written", len(items), "to", out_dir)


if __name__ == "__main__":
    main()
