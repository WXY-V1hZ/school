"""Offline calibration on the two pilot instances only."""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from statistics import mean

from pilot import OPT, ROOT, run

OUT = ROOT / "experiment1-results"
CONFIG = (26, 1000, 100)


def evaluate(task):
    pair, name, seed = task
    rows = run((name, seed, "grid", CONFIG), pair, observe=lambda t, n, p, *_: p)
    return (*pair, name, seed, rows[-1][7])


def screen(stage, pairs, seeds):
    path = OUT / f"{stage}.csv"
    tasks = list(product(pairs, OPT, seeds))
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with (
            tmp.open("w") as f,
            ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool,
        ):
            writer = csv.writer(f)
            writer.writerow(["pc", "pm", "name", "seed", "gap"])
            for i, row in enumerate(pool.map(evaluate, tasks), 1):
                writer.writerow(row)
                if i % 100 == 0:
                    print(stage, i, "/", len(tasks), flush=True)
        tmp.replace(path)
    with path.open() as f:
        scores = {pair: [] for pair in pairs}
        for r in csv.DictReader(f):
            scores[float(r["pc"]), float(r["pm"])].append(float(r["gap"]))
    return sorted(scores, key=lambda p: (mean(scores[p]), p))


def grid():
    OUT.mkdir(exist_ok=True)
    pairs = list(product([i / 10 for i in range(11)], repeat=2))
    top = screen("grid", pairs, range(401, 411))[:5]
    return screen("retest", top, range(411, 441))


if __name__ == "__main__":
    print(grid())
