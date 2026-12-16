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

from .calibrate import INSTANCES

OUT = RESULTS / "adaptive"
FIXED = (0, 0.2)
OLD = (10, 0.4)
SELECTED = (10, 0.3)
GRID = [pair for pair in product((10, 180, 960), (0.1, 0.3, 0.4, 0.6)) if pair != OLD]


def measure(job):
    (threshold, rate), name, seed = job
    path = ROOT / "data" / f"{name}.tsp"
    problem = TSP.from_tsplib(path)
    optimal = known_optimum(path)
    normal, changed = Action(0.9, 0.2), Action(0.9, rate)
    stalls = []

    def control(state):
        if state.generation:
            stalls.append(state.stagnation)
        return changed if state.stagnation >= threshold else normal

    for step in run(problem, baseline, control, size=16, generations=9599, interval=480, seed=seed):
        best = step.state.best
    triggers = sum(s >= threshold for s in stalls) if threshold else 0
    return (name, seed, threshold, rate, best, 100 * (best - optimal) / optimal,
            triggers, *stalls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='在相同实例与随机种子上比较固定变异率和停滞触发规则。')
    parser.add_argument("phase", choices=["profile", "grid", "validation"])
    phase = parser.parse_args().phase
    names, seeds = INSTANCES, range(5)
    if phase == "profile":
        configs = [FIXED, OLD]
    elif phase == "grid":
        configs = GRID
    else:
        names, seeds = ("eil76", "kroB100", "ch130"), range(10, 15)
        configs = [FIXED, OLD, SELECTED, (0, SELECTED[1])]

    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=12, mp_context=get_context("spawn")) as pool:
        with NamedTemporaryFile("w", dir=OUT, newline="", delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(["instance", "seed", "threshold", "rate", "best", "gap", "triggers",
                             *(f"stall_{g}" for g in range(480, 9600, 480))])
            writer.writerows(pool.map(measure, product(configs, names, seeds)))
        Path(f.name).replace(OUT / f"adaptive-{phase}.csv")
