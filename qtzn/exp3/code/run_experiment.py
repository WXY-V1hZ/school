import csv
import json
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from de import run_de
from ga_baseline import BinaryGA, RealGA

DIMENSIONS = (10, 30, 50)
SCALES = (0.3, 0.5, 0.8)
SEEDS = range(5)
POP_SIZE = 100
GENERATIONS = 200
CROSSOVER = 0.9
GA_MUTATION = 0.03
THRESHOLDS = (5, 1)
BASELINE_DE = "DE (F=0.5)"
SMALL_SCALE_DE = "DE (F=0.3)"

STYLES = {
    SMALL_SCALE_DE: ("#007d61", "--"),
    BASELINE_DE: ("#1259a4", "-"),
    "DE (F=0.8)": ("#b5470c", "-."),
    "Binary GA": ("#7b4095", "-."),
    "Real GA": ("#a35603", ":"),
}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(n, method, histories):
    finals = histories[:, -1]
    row = {
        "dimension": n,
        "method": method,
        "runs": len(histories),
        "evaluations_per_run": (GENERATIONS + 1) * POP_SIZE,
        "best_f_mean": float(finals.mean()),
        "best_f_std": float(finals.std()),
        "best_f_median": float(np.median(finals)),
        "best_f_min": float(finals.min()),
    }
    for threshold in THRESHOLDS:
        reached = histories <= threshold
        # 仅统计达到阈值的运行，未达到时将首次达到代数留空。
        first_hit = reached[reached.any(axis=1)].argmax(axis=1)
        row[f"runs_reaching_{threshold}"] = len(first_hit)
        row[f"median_generation_to_{threshold}"] = (
            float(np.median(first_hit)) if len(first_hit) else None
        )
    return row


def plot_convergence(histories, methods, title, path):
    fig, axes = plt.subplots(1, len(DIMENSIONS), figsize=(11, 4))
    generations = np.arange(GENERATIONS + 1)
    for ax, n in zip(axes, DIMENSIONS):
        for method in methods:
            lower, median, upper = np.quantile(
                histories[n, method], (0.25, 0.5, 0.75), axis=0
            )
            color, line_style = STYLES[method]
            ax.fill_between(generations, lower, upper, color=color, alpha=0.12)
            ax.plot(generations, median, line_style, color=color,
                    linewidth=2, label=method)
        ax.set(title=f"{n} dimensions", xlabel="Generation", yscale="log",
               xlim=(0, GENERATIONS), xticks=np.arange(0, GENERATIONS + 1, 50))
        ax.grid(alpha=0.22, linewidth=0.7)

    fig.supylabel("Best-so-far Ackley value", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncols=len(methods), frameon=False)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    plt.tight_layout(rect=(0, 0.10, 1, 0.98))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_experiment(output):
    output.mkdir(parents=True, exist_ok=True)
    de_methods = {
        f"DE (F={scale})": partial(run_de, pop_size=POP_SIZE,
                                   generations=GENERATIONS, scale=scale, cr=CROSSOVER)
        for scale in SCALES
    }
    ga_methods = {"Binary GA": BinaryGA, "Real GA": RealGA}
    histories = {}
    run_rows = []
    curve_rows = []
    summary_rows = []

    for n in DIMENSIONS:
        for method in (*de_methods, *ga_methods):
            group_histories = []
            for seed in SEEDS:
                if method in de_methods:
                    result = de_methods[method](n, seed)
                else:
                    ga = ga_methods[method](n, seed=seed, pop_size=POP_SIZE,
                                            pc=CROSSOVER, pm=GA_MUTATION, gens=GENERATIONS)
                    result = ga.run()

                history = result["history"]
                group_histories.append(history)
                run_rows.append({
                    "dimension": n, "method": method, "seed": seed,
                    "evaluations": result["evals"], "best_f": result["best_f"],
                    "best_x": json.dumps(result["best_x"].tolist()),
                })
                curve_rows.extend({
                    "dimension": n, "method": method, "seed": seed,
                    "generation": generation,
                    "evaluations": (generation + 1) * POP_SIZE,
                    "best_f": value,
                } for generation, value in enumerate(history))

            histories[n, method] = np.asarray(group_histories)
            row = summarize(n, method, histories[n, method])
            summary_rows.append(row)
            print(f"n={n:2d}  {method:12s}  mean={row['best_f_mean']:.6g}  "
                  f"std={row['best_f_std']:.3g}  best={row['best_f_min']:.6g}")

    write_csv(output / "runs.csv", run_rows)
    write_csv(output / "convergence.csv", curve_rows)
    write_csv(output / "summary.csv", summary_rows)
    plot_convergence(histories, tuple(de_methods), "Effect of the DE scale factor",
                     output / "de_scale_convergence.png")
    plot_convergence(histories, (SMALL_SCALE_DE, BASELINE_DE, *ga_methods),
                     "DE and GA at equal evaluation budgets", output / "de_vs_ga_convergence.png")


if __name__ == "__main__":
    run_experiment(Path(__file__).resolve().parents[1] / "output")
