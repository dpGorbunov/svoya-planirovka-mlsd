"""Сборка квартиры из результата Raster2Seq и правки на изолированном стенде."""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agent_bench as bench
import agent_eval
import gradio as gr
import numpy as np
import trimesh
from gradio.processing_utils import save_bytes_to_cache
from PIL import Image
from plan3d_pipeline import markup
from plan3d_pipeline.digitize import accept
from plan3d_pipeline.furniture import FurnitureTable
from plan3d_pipeline.mock import scene, shot
from plan3d_pipeline.openings import effective
from plan3d_pipeline.space import fit
from plan3d_pipeline.template import Template
from recognition.plan_draft import HEIGHT_M, pixel_plan
from support.scripted_gateway import ScriptedGateway

# Контекст VTK принадлежит потоку, в котором он создан.
RENDER = ThreadPoolExecutor(max_workers=1)


def build_flat(result, furnish):
    if result["refused"]:
        raise ValueError(result["refusal"])
    size = result["width"], result["height"]
    plan = pixel_plan(result, result["m_per_px"], size)
    compiled = accept(plan, size, HEIGHT_M)
    if "template" not in compiled:
        raise ValueError(" ".join(compiled["reasons"]))
    flat = Template.model_validate(compiled["template"])
    for room, detected in zip(flat.rooms, result["rooms"], strict=True):
        if detected.get("number_read"):
            room.area_label = detected["number_read"]
    # У черновика наружная стена огибает окна. Как в редакторе, строим её
    # по контуру комнат и прорезаем проёмы на всю толщину стены.
    rebuilt = markup.build(markup.from_template(flat), size, HEIGHT_M)
    if "template" not in rebuilt:
        raise ValueError(" ".join(rebuilt["reasons"]))
    flat = Template.model_validate(rebuilt["template"])
    table = FurnitureTable(items=[])
    if furnish:
        with tempfile.TemporaryDirectory() as folder:
            flat.dump(folder)
            scene.load(table, folder)
            scene.svoya.furnish()
            table = scene.table()
    return flat, table, []


def model_file(flat, table):
    """Геометрия стен и предметов из проекта. В GLB ось Y направлена вверх."""
    architecture, furniture = shot.scene_parts(flat, table)
    parts = [part for part in architecture if part.kind != "ceiling"] + furniture
    vertices = np.concatenate([p.tris for p in parts]).reshape(-1, 3)
    colors = np.concatenate([p.colors for p in parts])
    # В GLB цвета вершин линейные, макет хранит их в sRGB.
    colors[:, :3] = np.round(255 * (colors[:, :3] / 255) ** 2.2)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, faces, vertex_colors=colors.repeat(3, axis=0), process=False)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    cache = os.getenv("GRADIO_TEMP_DIR", str(Path(tempfile.gettempdir()) / "gradio"))
    path = save_bytes_to_cache(mesh.export(file_type="glb"), "apartment.glb", cache)
    # Отодвигаем камеру пропорционально диагонали квартиры, оставляя место для поворота.
    return gr.update(value=path, camera_position=(105, 25, 1.4 * float(mesh.scale)))


def views(state):
    flat, table, _ = state
    flat = effective(flat, table)
    with tempfile.TemporaryDirectory() as folder:
        path = RENDER.submit(shot.shoot, flat, table, {"plan": True}, Path(folder) / "plan.png").result()
        with Image.open(path) as image:
            return model_file(flat, table), image.copy()


def examples(flat):
    commands = {}
    for room, label in flat.room_labels().items():
        commands[f"Кровать 160 см · {label} ({room})"] = room, "bed", "Кровать", (1.6, 2.1, 0.9)
        commands[f"Шкаф 120 см · {label} ({room})"] = room, "wardrobe", "Шкаф", (1.2, 0.6, 2.1)
    return commands


def example_steps(prompt, flat, table):
    """Локальный режим без запроса к языковой модели."""
    room, kind, name, size = examples(flat)[prompt]
    places = fit(flat, table, room, size[:2], type=kind)["places"]
    if not places:
        raise gr.Error("У стены нет подходящего места. Выберите другую комнату.")
    place = places[0]
    catalog = json.loads((agent_eval.TEMPLATES.parent / "assets/catalog/catalog.json").read_text())
    asset = next(a["id"] for a in catalog["assets"] if a["type"] == kind and not a.get("rejected"))
    code = (
        f"svoya.add_model({asset!r}, {name!r}, {room!r}, {place['center']!r}, "
        f"rot={place['rot']!r}, size={size}, exact=True)"
    )
    actions = [
        ("blender_exec", {"code": code}),
        ("check_project", {}),
        ("finish", {"answer": f"{name} у стены.", "claims": [f"against_wall(@{kind})"]}),
    ]
    return [{"tools": [{"name": "plan3d_" + tool, "input": data}]} for tool, data in actions]


def edit(prompt, state, url):
    flat, table, history = state
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        env = bench.environment(bench.ENV_FILE, out=work, anthropic_url=url, router="off")
        os.environ.update(env, PLAN3D_RUN_DIR=folder)
        template = work / "template"
        flat.dump(template)
        project = work / "project"
        (project / "inputs").mkdir(parents=True)
        registry = project / "furniture.json"
        registry.write_text(table.model_dump_json(exclude_none=True))
        result = bench.one_edit(project, template, prompt, history, "1", bench.BENCH_MODEL)
        entry = bench.history_entry(prompt, result)
        if result["status"] == "done":
            updated = FurnitureTable.load(registry)
            if set(bench.problems(flat, updated)) - set(bench.problems(flat, table)):
                return state, "Расстановка не изменилась. Проверка нашла новые нарушения."
            table = updated
        return (flat, table, [*history, entry][-5:]), entry["answer"]


def change(prompt, current, gateway):
    if not current:
        raise gr.Error('Сессия завершилась. Нажмите "Другой план" и загрузите план заново.')
    if not prompt or not prompt.strip():
        if gateway:
            raise gr.Error('Введите правку, например "Убери стулья", и нажмите "Применить".')
        raise gr.Error('Выберите правку из списка и нажмите "Применить".')
    if not gateway:
        with ScriptedGateway(example_steps(prompt, *current[:2])) as local:
            return edit(prompt, current, local.url)

    if gateway.balance < 0.65:
        raise gr.Error("Лимит правок исчерпан. Квартиру можно осмотреть или скачать во вкладке 3D.")
    token = gateway.register()
    updated, text = edit(prompt.strip(), current, gateway.url + "/" + token)
    calls = gateway.edits[token]
    cost = sum(value for value, source in calls if source == "reported")
    held = sum(value for value, source in calls if source == "reserved")
    for _, source in calls:
        if source.startswith("http_"):
            text = f"Сервис отклонил запрос (HTTP {source[5:]}). Квартира не изменилась."
            updated = current
            break
    if cost:
        text += f" Расход на правку ${cost:.3f}."
    if held:
        text += f" Расход не подтверждён. В резерве ${held:.2f}."
    return updated, f"{text} Доступно ${gateway.balance:.3f}."
