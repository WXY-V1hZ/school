"""Select a continuous response rule using fresh pilot seeds."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from statistics import mean

from engine import simulate
from search import OPT, OUT, grid


def trial(task):
    base, rule, name, seed = task
    return simulate(name, seed, "B", base, rule)["history"][-1]["gap"]


def prepare():
    base = grid()[0]
    path = OUT / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())
    candidates = [
        {"target": target, "gain": gain, "stall": stall, "div": div}
        for target in ((0.2, 0.7), (0.7, 0.4))
        for gain, stall, div in ((1, 20, 0.05), (3, 10, 0.08), (5, 30, 0.1))
    ]
    tasks = list(product([base], candidates, OPT, range(441, 461)))
    with ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool:
        gaps = list(pool.map(trial, tasks))
    with (OUT / "rules.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "name", "seed", "gap"])
        for (_, rule, name, seed), gap in zip(tasks, gaps):
            w.writerow([candidates.index(rule), name, seed, gap])
    for rule in candidates:
        rule["mean_gap"] = mean(g for task, g in zip(tasks, gaps) if task[1] == rule)
    config = {
        "base": base,
        "rule": min(candidates, key=lambda r: r["mean_gap"]),
        "candidates": candidates,
    }
    path.write_text(json.dumps(config, indent=2))
    return config


if __name__ == "__main__":
    print(prepare())
