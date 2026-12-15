"""Gradio для локального сервиса распознавания и учебного стенда правок."""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import gradio as gr
import httpx
from PIL import Image, ImageDraw, ImageOps


def recognize(path):
    if not path:
        raise gr.Error("Загрузите план квартиры.")
    try:
        with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as image:
            mime = image.get_format_mimetype()
    except (OSError, Image.DecompressionBombError) as error:
        raise gr.Error("Нужна картинка в PNG, JPEG или WebP.") from error
    try:
        response = httpx.post(
            "http://127.0.0.1:18404/predict",
            content=Path(path).read_bytes(),
            headers={"Content-Type": mime},
            timeout=180,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        message = f"Сервис вернул HTTP {response.status_code}. Повторите запрос позже."
        if response.headers.get("content-type", "").startswith("application/json"):
            message = response.json().get("detail", message)
        raise gr.Error(message) from error
    except httpx.RequestError as error:
        raise gr.Error("Нет ответа от сервиса распознавания на порту 18404.") from error

    result = response.json()
    with Image.open(path) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        plan = Image.new("RGB", rgba.size, "white")
        plan.paste(rgba, mask=rgba.getchannel("A"))
    draw = ImageDraw.Draw(plan, "RGBA")
    width = max(2, round(max(plan.size) / 300))
    for room in result["rooms"]:
        points = [tuple(point) for point in room["polygon"]]
        draw.polygon(points, fill=(0, 144, 123, 32), outline="#008573", width=width)
    for kind, color in [("doors", "#d56a16"), ("windows", "#236adc")]:
        for opening in result[kind]:
            draw.rectangle(opening["rect"], outline=color, width=width)

    model = "Raster2Seq" if result["model"] == "raster2seq" else "Базовый алгоритм"
    status = f"Проверка не пройдена. {result['refusal']}" if result["refused"] else "Геометрия прошла проверку."
    counts = f"помещений {len(result['rooms'])} · дверей {len(result['doors'])} · окон {len(result['windows'])}"
    return plan, f"{model} · {counts}. {status}", result


def apartment_ui(example, gateway):
    from demo_agent import build_flat, change, examples, views

    current, previous = gr.State(), gr.State()
    with gr.Column(elem_id="start") as start:
        gr.Markdown("# Своя планировка\nЗагрузите план квартиры, чтобы увидеть её в 3D и поменять расстановку.")
        furnish = gr.Checkbox(value=True, label="Расставить мебель", container=False)
        upload = gr.UploadButton("Загрузить план", variant="primary", file_types=[".png", ".jpg", ".jpeg", ".webp"])
        gr.Markdown("План ПИК с площадями комнат · PNG, JPG или WebP до 5 МБ")
        if example:
            sample = gr.Button("Открыть пример")
        status = gr.Markdown()

    with gr.Column(visible=False) as editor:
        with gr.Row():
            gr.Markdown("## Квартира")
            reset = gr.Button("Другой план", size="sm", scale=0, min_width=112)
        height = "min(55vh, 70vw, 610px)"
        with gr.Tabs(selected="model") as tabs:
            with gr.Tab("3D", id="model"):
                model = gr.Model3D(
                    show_label=False,
                    interactive=False,
                    height=height,
                    clear_color=(0.96, 0.97, 0.98, 1),
                )
            with gr.Tab("Вид сверху"):
                top = gr.Image(show_label=False, height=height, interactive=False, format="png")
            with gr.Tab("План"):
                overlay = gr.Image(show_label=False, height=height, interactive=False, format="png")
        with gr.Row():
            if gateway:
                command = gr.Textbox(
                    label="Что изменить?",
                    show_label=False,
                    max_length=500,
                    scale=4,
                    placeholder="Напишите, что изменить",
                    min_width=245,
                )
            else:
                command = gr.Dropdown([], label="Выберите правку", scale=4, min_width=245)
            apply = gr.Button("Применить", variant="primary", min_width=112)
            undo = gr.Button("Отменить правку", visible=False, min_width=190)
        answer = gr.Textbox(show_label=False, container=False, interactive=False, visible=False, lines=2)
        if gateway:
            gr.Markdown(
                "При правке модель получит команду и 3D-сцену. Исходный файл останется на стенде.", elem_id="notice"
            )

    def build(path, with_furniture):
        yield {status: "Распознаём план и собираем квартиру…"}
        try:
            image, _, result = recognize(path)
        except gr.Error as error:
            yield {status: error.message}
            return
        try:
            state = build_flat(result, with_furniture)
        except ValueError as error:
            yield {status: f"Не удалось собрать квартиру. {error} Загрузите другой план."}
            return
        yield {
            start: gr.update(visible=False),
            current: state,
            editor: gr.update(visible=True),
            overlay: image,
            status: "",
            command: "" if gateway else gr.update(choices=list(examples(state[0])), value=None),
        }

    def apply_edit(prompt, state):
        try:
            updated, text = change(prompt, state, gateway)
        except gr.Error as error:
            # Ошибка Gradio перекрывает все выходы события, в том числе квартиру.
            return {answer: gr.update(value=error.message, visible=True)}
        result = {current: updated, answer: gr.update(value=text, visible=True)}
        if updated[1] is not state[1]:
            glb, plan = views(updated)
            result.update(
                {
                    previous: state,
                    model: glb,
                    top: plan,
                    undo: gr.update(visible=True),
                    command: "" if gateway else None,
                }
            )
        return result

    def revert(state):
        return (
            state,
            None,
            *views(state),
            gr.update(visible=False),
            gr.update(visible=False, value=""),
        )

    def restart():
        values = {component: None for component in (current, previous, model, top, overlay, upload)}
        values.update(
            {
                start: gr.update(visible=True),
                editor: gr.update(visible=False),
                tabs: gr.update(selected="model"),
                undo: gr.update(visible=False),
                answer: gr.update(visible=False, value=""),
            }
        )
        return values

    # Сначала открываем экран. Gradio загружает просмотрщик только на видимой вкладке.
    def connect(trigger, source):
        event = trigger(
            build,
            [source, furnish],
            [start, editor, current, overlay, command, status],
            concurrency_id="scene",
            show_progress="hidden",
        )
        event.success(
            lambda state: views(state) if state else (None, None), current, [model, top], concurrency_id="scene"
        )

    connect(upload.upload, upload)
    if example:
        connect(sample.click, gr.State(example))
    edit_outputs = [current, previous, model, top, undo, answer]
    triggers = [apply.click, command.submit] if gateway else [apply.click]
    gr.on(
        triggers,
        apply_edit,
        [command, current],
        [*edit_outputs, command],
        concurrency_id="scene",
        show_progress_on=apply,
    )
    undo.click(revert, previous, edit_outputs, concurrency_id="scene")
    reset.click(
        restart,
        outputs=[start, editor, tabs, current, previous, model, top, overlay, undo, answer, upload],
        concurrency_id="scene",
    )


def build_ui(example=None, agent=False, gateway=None):
    with gr.Blocks(title="Своя планировка", analytics_enabled=False, delete_cache=(3600, 3600)) as page:
        if agent:
            apartment_ui(example, gateway)
        else:
            gr.Markdown("# Своя планировка")
            with gr.Row():
                with gr.Column():
                    source = gr.Image(
                        value=example,
                        label="План квартиры",
                        type="filepath",
                        image_mode=None,
                        sources=["upload"],
                        height=305,
                    )
                    submit = gr.Button("Распознать", variant="primary")
                    info = gr.Textbox(label="Результат", interactive=False)
                overlay = gr.Image(label="Контуры помещений, двери и окна", interactive=False, height=440, format="png")
            source.input(lambda: (None, ""), outputs=[overlay, info])
            submit.click(lambda path: recognize(path)[:2], source, [overlay, info])
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", help="Путь к учебному плану")
    parser.add_argument("--agent", action="store_true", help="Подключить стенд правок")
    parser.add_argument("--budget-usd", type=float, help="Включить платные команды в пределах бюджета")
    args = parser.parse_args()
    connection = nullcontext()
    if args.budget_usd is not None:
        if not args.agent or not 0.65 <= args.budget_usd <= 3:
            parser.error("Нужны --agent и бюджет от 0.65 до 3 USD")
        from agent_gateway import Gateway

        connection = Gateway(args.budget_usd)
    with connection as gateway:
        demo = build_ui(args.example, args.agent, gateway)
        demo.launch(
            server_name="127.0.0.1",
            server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
            share=False,
            footer_links=[],
            css="""
                #start { max-width: 470px; margin: min(16vh, 128px) auto 0; gap: 18px; }
                #start h1 { margin-bottom: 12px; }
                #start button { min-height: 48px; }
                #notice p { font-size: 13px; }
                textarea::placeholder, #notice p { color: var(--body-text-color); opacity: 0.78; }
            """,
            theme=gr.themes.Soft(primary_hue="teal").set(
                button_primary_background_fill="*primary_700",
                button_primary_background_fill_hover="*primary_800",
                block_label_text_color="*primary_900",
                block_title_text_color="*primary_900",
                color_accent="*primary_700",
            ),
            max_file_size="5mb",
        )
