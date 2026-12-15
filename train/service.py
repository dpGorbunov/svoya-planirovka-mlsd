"""Внутренний HTTP-сервис распознавания одной планировки ПИК."""

import argparse
import io
import os
import sys
from pathlib import Path
from threading import Lock

import numpy as np
import postprocess
import rules_baseline
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps

MAX_BYTES = 5 * 1024**2
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


def load_model():
    """Загрузка CPU-модели по схеме worker/recognition/plan_model.py из «Своей планировки»."""
    import torch
    from predict import decode

    sys.path.insert(0, str(Path(os.environ["RASTER2SEQ_ROOT"]).resolve()))
    from datasets.discrete_tokenizer import DiscreteTokenizer
    from models import build_model

    torch.set_num_threads(3)
    # В чекпойнте ДЗ 3 параметры лежат в Namespace, в облегчённых весах сервиса - в словаре.
    with torch.serialization.safe_globals([argparse.Namespace]):
        saved = torch.load(os.environ["PLAN_WEIGHTS"], map_location="cpu", weights_only=True, mmap=True)
    args = saved["args"]
    if isinstance(args, dict):
        args = argparse.Namespace(**args)
    args.device = "cpu"
    tokenizer = DiscreteTokenizer(args.num_bins, args.seq_len, add_cls=args.add_cls_token)
    args.vocab_size = len(tokenizer)
    model = build_model(args, train=False, tokenizer=tokenizer)
    state = {key.removeprefix("module."): value for key, value in saved["model"].items()}
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"В весах нет параметров: {missing[:3]}")
    model.eval()
    size = args.image_size

    @torch.no_grad()
    def predict(image):
        w, h = image.size
        scale = size / max(w, h)
        width, height = max(1, int(w * scale)), max(1, int(h * scale))
        offset = ((size - width) // 2, (size - height) // 2)
        canvas = Image.new("RGB", (size, size), (247, 247, 247))
        canvas.paste(image.resize((width, height), Image.Resampling.BICUBIC), offset)
        tensor = torch.from_numpy(np.array(canvas, dtype=np.float32).transpose(2, 0, 1) / 255)
        out = model.forward_inference(tensor[None], True)
        return decode(
            out["gen_out"][0],
            out["pred_room_logits"][0].float().numpy(),
            out["pred_digit_logits"][0].float().numpy(),
            out["pred_scale"][0].item(),
            scale,
            offset,
            w,
            h,
            size,
        )

    return predict


def read_image(data, mime):
    try:
        with Image.open(io.BytesIO(data), formats=[FORMATS[mime]]) as image:
            if image.width * image.height > 12_000_000:
                raise HTTPException(413, "Больше 12 млн пикселей")
            if min(image.size) < 64 or max(image.size) > 10 * min(image.size):
                raise HTTPException(422, "Проверьте размеры плана")
            image = ImageOps.exif_transpose(image).convert("RGBA")
            page = Image.new("RGB", image.size, "white")
            page.paste(image, mask=image.getchannel("A"))
            return page
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Слишком большая картинка") from error
    except (OSError, ValueError, SyntaxError) as error:
        raise HTTPException(422, "Не удалось прочитать картинку") from error


def create_app(mode=None):
    mode = mode or os.environ.get("PLAN_MODEL", "raster2seq")
    if mode not in ("baseline", "raster2seq"):
        raise ValueError("PLAN_MODEL: baseline или raster2seq")
    model = load_model() if mode == "raster2seq" else None
    app = FastAPI(title="Распознавание плана ПИК")
    lock = Lock()

    def recognize(data, mime):
        with lock:
            image = read_image(data, mime)
            scale = 1024 / max(image.size)
            resized = image.resize(tuple(round(x * scale) for x in image.size), Image.Resampling.LANCZOS)
            if model is None:
                raw = rules_baseline.predict(np.asarray(resized.convert("L")))
                prediction = rules_baseline.to_label_px(raw, scale)
            else:
                prediction = model(image)
            result = postprocess.process(prediction, np.asarray(resized), scale, np.asarray(image.convert("L")))
            return dict(result, model=mode, width=image.width, height=image.height)

    @app.get("/health")
    def health():
        return {"model": mode}

    @app.post("/predict")
    async def predict(request: Request):
        mime = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if mime not in FORMATS:
            raise HTTPException(415, "Ожидается PNG, JPEG или WebP")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Больше 5 МиБ")
            data.extend(chunk)
        return await run_in_threadpool(recognize, data, mime)

    return app
