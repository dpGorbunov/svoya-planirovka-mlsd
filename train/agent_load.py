"""Две команды для пустой квартиры. Нужен изолированный стенд основного проекта."""

import argparse
import csv
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import agent_bench
import agent_eval
from agent_gateway import MODEL, RESERVE, Gateway

CASES = {"bed": ("кровать", 160), "wardrobe": ("шкаф", 120)}


def placed(items, kind):
    """В комнате 10,7 м² должен появиться один предмет заданной ширины."""
    if len(items) != 1:
        return False
    item = items[0]
    left, top, right, bottom = item["rect"]
    width = abs(top - bottom) if (item.get("rot") or 0) % 180 else abs(right - left)
    return item["type"] == kind and item["room"] == "r1" and abs(width * 100 - CASES[kind][1]) < 1


def run_edit(kind, url):
    name, width = CASES[kind]
    prompt = f"Поставь {name} шириной {width} см у стены в комнате 10,7 м²"
    scenario = {
        "name": kind,
        "template": "bp-1-4/bp-1-4-2k-54-9",
        "preset": "empty",
        "steps": [{"prompt": prompt, "expect": {"claims": [f"against_wall(@{kind})"]}}],
    }
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        case = out / "scenario.json"
        case.write_text(json.dumps(scenario))
        # Шлюз стенда принимает формат Messages и направляет запрос в Sol.
        env = agent_bench.environment(agent_bench.ENV_FILE, out=out, anthropic_url=url, router="off")
        row = agent_bench.run_scenario(agent_eval.load_scenario(case), out, agent_bench.PLANS, env)[0]
        record = json.loads((out / kind / "step-1.json").read_text())
        items = (record.get("registry_after") or {}).get("items", [])
        violations = len(row["new_problems"])
        ok = row["status"] == "done" and row["ok"] and not violations and placed(items, kind)
        return row["status"], int(ok), violations, row["seconds"]


def run_series(clients, gateway, writer):
    # Отдельный процесс для каждого клиента, чтобы у сцен не было общих настроек.
    with ProcessPoolExecutor(max_workers=clients, mp_context=get_context("spawn")) as workers:
        start = time.monotonic()
        jobs = {}
        for sample, kind in enumerate(list(CASES) * 4, start=1):
            token = gateway.register()
            job = workers.submit(run_edit, kind, gateway.url + "/" + token)
            jobs[job] = sample, kind, token

        for job in as_completed(jobs):
            sample, kind, token = jobs[job]
            calls = gateway.edits[token]
            cost = round(sum(value for value, _ in calls), 7)
            source = "+".join(sorted({s for _, s in calls}))
            elapsed = round(time.monotonic() - start, 3)
            writer.writerow([MODEL, clients, sample, kind, *job.result(), len(calls), cost, source, elapsed])
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-usd", type=float, required=True)
    args = parser.parse_args()
    if not RESERVE <= args.budget_usd <= 3:
        parser.error(f"Бюджет от {RESERVE} до 3 USD")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("model clients sample case status passed violations seconds calls usd source elapsed_s".split())
    with Gateway(args.budget_usd) as gateway:
        for clients in (2, 1):
            run_series(clients, gateway, writer)
