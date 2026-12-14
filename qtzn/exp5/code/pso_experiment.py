import csv
import json
from bisect import bisect_right
from math import fsum, pi, sin
from pathlib import Path
from shutil import which
from statistics import median, quantiles

from plots import plot_convergence, plot_swarm
from pso import STEPS, WEIGHTS, rastrigin_term, run_pso

DIMENSIONS = (2, 10, 20, 30)
SEEDS = range(42, 72)
SNAPSHOT_STEPS = (0, 20, STEPS)
TARGET = 1e-3
LOCAL_TOLERANCE = 1e-2
OUTPUT = Path(__file__).resolve().parents[1] / "output"


def stationary_point(left, right, *, minimum):
    # 在已知包含一个驻点的区间内对一维导数进行二分。
    for _ in range(50):
        middle = (left + right) / 2
        derivative = 2 * middle + 20 * pi * sin(2 * pi * middle)
        if (derivative > 0) == minimum:
            right = middle
        else:
            left = middle
    return (left + right) / 2


def basin_diagnostics(result, boundaries, well_minima):
    origin_step = local_step = escape_step = None
    for step, (point, value) in enumerate(zip(result.best_points, result.history)):
        basin = tuple(bisect_right(boundaries, x) - 5 for x in point)
        if not any(basin) and origin_step is None:
            origin_step = step
        if local_step is None and any(basin):
            local_minimum = fsum(well_minima[abs(well)] for well in basin)
            if value - local_minimum <= LOCAL_TOLERANCE:
                local_step, local_basin = step, basin
        if local_step is not None and escape_step is None and basin != local_basin:
            escape_step = step
    return origin_step, local_step, escape_step


def write_runs(groups):
    positive_maxima = [stationary_point(k + 0.5, k + 0.75, minimum=False) for k in range(5)]
    boundaries = [-x for x in reversed(positive_maxima)] + positive_maxima
    well_minima = [0.0] + [rastrigin_term(stationary_point(k - 0.25, k, minimum=True))
                           for k in range(1, 6)]

    with (OUTPUT / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dimension", "inertia", "seed", "initial_best", "final_best",
                         "target_step", "origin_basin_step", "near_local_minimum_step",
                         "escape_step", "best_position"])
        for (dimension, inertia), results in groups.items():
            for result in results:
                target_step = next((i for i, value in enumerate(result.history) if value <= TARGET), None)
                writer.writerow([dimension, inertia, result.seed, result.history[0], result.history[-1],
                                 target_step, *basin_diagnostics(result, boundaries, well_minima),
                                 json.dumps(result.best_points[-1])])


def write_convergence(groups):
    curves = {
        key: [quantiles(values, n=4, method="inclusive") for values in
              zip(*(result.history for result in results))]
        for key, results in groups.items()
    }
    with (OUTPUT / "convergence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dimension", "inertia", "iteration", "q1", "median", "q3"])
        for (dimension, inertia), curve in curves.items():
            for step, quartiles in enumerate(curve):
                writer.writerow([dimension, inertia, step, *quartiles])
    return curves


def main():
    magick = which("magick")
    if magick is None:
        raise SystemExit("ImageMagick 7 is required to render the PNG figures (magick).")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    groups = {}
    print("Dimension   Inertia   Median final f   Target hits")
    for dimension in DIMENSIONS:
        for inertia, weights in WEIGHTS.items():
            runs = [run_pso(dimension, seed, weights,
                            SNAPSHOT_STEPS if dimension == 2 and seed == SEEDS.start else ())
                    for seed in SEEDS]
            groups[dimension, inertia] = runs
            finals = [result.history[-1] for result in runs]
            hits = sum(value <= TARGET for value in finals)
            print(f"{dimension:9}   {inertia:7}   {median(finals):14.6g}   {hits:2}/{len(runs)}")

    write_runs(groups)
    curves = write_convergence(groups)
    plot_convergence(magick, OUTPUT, curves, DIMENSIONS[1:], len(SEEDS))
    plot_swarm(magick, OUTPUT, {inertia: groups[2, inertia][0] for inertia in WEIGHTS})
    print(f"Results saved to {OUTPUT}")


if __name__ == "__main__":
    main()
