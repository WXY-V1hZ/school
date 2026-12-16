import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile

from ga.core import Action, run
from ga.records import RESULTS, ROOT
from ga.tsp import TSP, baseline, known_optimum

OUT = RESULTS / "calibration"
INSTANCES = ("eil51", "st70", "kroA100", "pr107")
SIZES = (11, 21, 41, 81, 161)
BUDGETS = (6400, 12000, 24000, 48000, 96000)


def measure(job):
    name, size, seed, budgets = job
    path = ROOT / "data" / f"{name}.tsp"
    problem = TSP.from_tsplib(path)
    optimum = known_optimum(path)

    checkpoints = {b // (size - 1) - 1 for b in budgets}
    end = max(checkpoints)
    action = Action(0.9, 0.2)
    rows = []
    for step in run(problem, baseline, lambda _: action, size=size,
                    generations=end, interval=end, seed=seed):
        g = step.state.generation
        if g in checkpoints:
            best = step.state.best
            rows.append((name, seed, size, g, size + g * (size - 1), best,
                         100 * (best - optimum) / optimum))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='固定交叉率和变异率，按目标函数评估次数比较不同种群规模。')
    parser.add_argument("--extended", action="store_true")
    extended = parser.parse_args().extended
    sizes = (6, 11, 16, 21) if extended else SIZES
    budgets = (12000, 24000, 48000, 96000, 144000, 192000) if extended else BUDGETS
    jobs = product(INSTANCES, sizes, range(5), [budgets])
    output = "calibration-extended" if extended else "calibration"
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=10, mp_context=get_context("spawn")) as pool:
        with NamedTemporaryFile("w", dir=OUT, newline="", delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(("instance", "seed", "size", "generation", "evaluations", "best", "gap"))
            for rows in pool.map(measure, jobs):
                writer.writerows(rows)
        Path(f.name).replace(OUT / f"{output}.csv")
