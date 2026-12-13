"""Сравнение времени ответа на одних и тех же PNG при разном числе клиентов."""

import argparse
import csv
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def send(url, image):
    request = Request(url, data=image, headers={"Content-Type": "image/png"})
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        if not isinstance(result.get("refused"), bool) or not result.get("model"):
            raise ValueError("Некорректный ответ")
        status = "refused" if result["refused"] else "ok"
    except HTTPError as error:
        status = str(error.code)
    except (URLError, OSError, ValueError):
        status = "error"
    return status, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18404")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    paths = sorted(args.images.glob("*.png"))
    if not 1 <= args.count < len(paths) or not 1 <= min(args.clients) <= max(args.clients) <= args.count:
        parser.error("Нужны PNG для каждого клиента и ещё один для прогрева")
    warmup, *sample = random.Random(42).sample(paths, args.count + 1)
    images = [path.read_bytes() for path in sample]
    with urlopen(args.url + "/health", timeout=10) as response:
        model = json.load(response)["model"]
    url = args.url + "/predict"
    if send(url, warmup.read_bytes())[0] not in ("ok", "refused"):
        sys.exit("Ошибка прогрева")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "clients", "sample", "status", "seconds", "elapsed_s"])
    for clients in args.clients:
        durations, statuses = [], []
        with ThreadPoolExecutor(max_workers=clients) as pool:
            start = time.perf_counter()
            jobs = {pool.submit(send, url, image): i for i, image in enumerate(images, 1)}
            for job in as_completed(jobs):
                elapsed = time.perf_counter() - start
                status, seconds = job.result()
                writer.writerow([model, clients, jobs[job], status, round(seconds, 4), round(elapsed, 4)])
                sys.stdout.flush()
                statuses.append(status)
                if status in ("ok", "refused"):
                    durations.append(seconds)
        durations.sort()
        n = len(durations)
        if not n:
            sys.exit("Нет успешных HTTP-ответов")
        quantiles = [round(durations[math.ceil(q * n) - 1], 2) for q in (0.5, 0.9, 0.95)]
        print(
            f"{clients} clients: {n}/{args.count} HTTP 200, {statuses.count('refused')} refused, "
            f"p50/p90/p95 {quantiles} s, {60 * n / elapsed:.2f} responses/min",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
