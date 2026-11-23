"""读取 output/ 中的 CSV，绘制收敛曲线、参数敏感性和算法对比图。"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

OUT = Path(__file__).resolve().parent.parent / "output"
N_DIMS = (10, 30, 50)

COLORS = {
    "Binary GA": "#4C72B0",
    "Real GA": "#DD8452",
    "GD (random init)": "#C44E52",
    "GD (near-origin init)": "#55A868",
}
METHODS = ["Binary GA", "Real GA", "GD (random init)", "GD (near-origin init)"]

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 200,
})


def read_csv(name):
    with open(OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seed_curves(rows, key_fields, x_field):
    # 按 seed 整理为 {seed: (x 数组, y 数组)}，便于计算均值与标准差
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        grouped.setdefault(key, {}).setdefault(int(row["seed"]), []).append(
            (int(row[x_field]), float(row["best_f"])))
    curves = {}
    for key, per_seed in grouped.items():
        xs = sorted(next(iter(per_seed.values())), key=lambda p: p[0])
        x_vals = np.array([p[0] for p in xs], dtype=float)
        y_vals = np.array([[p[1] for p in sorted(v, key=lambda q: q[0])]
                           for v in per_seed.values()], dtype=float)
        curves[key] = (x_vals, y_vals)
    return curves


def plot_convergence():
    rows = read_csv("encoding_curves.csv")
    curves = seed_curves(rows, ("n", "encoding"), "generation")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, n in zip(axes, N_DIMS):
        for encoding, label, color in (("binary", "Binary GA", COLORS["Binary GA"]),
                                       ("real", "Real GA", COLORS["Real GA"])):
            x, y = curves[(str(n), encoding)]
            mean = y.mean(axis=0)
            std = y.std(axis=0)
            ax.plot(x, np.maximum(mean, 1e-8), color=color, label=label,
                    linewidth=1.6)
            ax.fill_between(x, np.maximum(mean - std, mean * 0.1),
                            mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"n = {n}")
        ax.set_xlabel("Generation")
        if n == N_DIMS[0]:
            ax.set_ylabel("Best objective (log scale)")
            ax.legend(frameon=False)
    fig.suptitle("Convergence of binary and real-coded GA on Ackley",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_parameter_effects():
    rows = read_csv("param_summary.csv")
    run_rows = read_csv("param_runs.csv")
    summary = {}
    for row in rows:
        summary.setdefault(row["factor"], []).append(
            (float(row["value"]), float(row["mean"]), float(row["std"])))
    points = {}
    for row in run_rows:
        key = (row["factor"], float(row["value"]))
        points.setdefault(key, []).append(float(row["final_best"]))

    specs = [
        ("population", "Population size", "Population Size"),
        ("crossover", "Crossover probability", "Crossover Probability"),
        ("mutation", "Mutation probability", "Mutation Probability"),
    ]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (factor, xlabel, title) in zip(axes, specs):
        data = sorted(summary[factor])
        pos = np.arange(len(data))
        labels = [f"{d[0]:g}" for d in data]
        mean = np.array([d[1] for d in data])
        std = np.array([d[2] for d in data])
        for i, (value, _, _) in enumerate(data):
            vals = np.array(points[(factor, value)])
            jitter = rng.uniform(-0.12, 0.12, size=vals.size)
            ax.scatter(pos[i] + jitter, vals, s=12, alpha=0.45,
                       color=COLORS["Real GA"], edgecolor="none", zorder=3)
        ax.errorbar(pos, mean, yerr=std, marker="o", color=COLORS["Real GA"],
                    capsize=3, linewidth=1.5, zorder=4)
        ax.set_xlim(-0.6, len(pos) - 0.4)
        ax.set_ylim(bottom=0)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
    axes[0].set_ylabel("Final best objective")
    fig.suptitle("Parameter sensitivity of real-coded GA (n = 30)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_param_effects.png", bbox_inches="tight")
    plt.close(fig)


def plot_generations_effect():
    rows = read_csv("param_summary.csv")
    data = sorted((float(r["value"]), float(r["mean"]), float(r["std"]))
                  for r in rows if r["factor"] == "generations")
    x = np.array([d[0] for d in data])
    mean = np.maximum(np.array([d[1] for d in data]), 1e-8)
    std = np.array([d[2] for d in data])

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.errorbar(x, mean, yerr=[np.minimum(std, 0.9 * mean), std],
                marker="o", color=COLORS["Real GA"], capsize=3,
                linewidth=1.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel("Maximum generations")
    ax.set_ylabel("Final best objective (log scale)")
    ax.set_title("Effect of Generation Budget")
    fig.tight_layout()
    fig.savefig(OUT / "fig_param_generations.png", bbox_inches="tight")
    plt.close(fig)


def plot_gd_comparison():
    rows = read_csv("comparison_runs.csv")
    grouped = {}
    for row in rows:
        grouped.setdefault((row["method"], int(row["n"])), []).append(
            float(row["final_best"]))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) 不同维数下各方法的最终最优值
    ax = axes[0]
    x = np.arange(len(N_DIMS))
    width = 0.2
    for i, method in enumerate(METHODS):
        mean = np.maximum(
            np.array([np.mean(grouped[(method, n)]) for n in N_DIMS]), 1e-8)
        std = np.array([np.std(grouped[(method, n)]) for n in N_DIMS])
        lower = np.minimum(std, 0.9 * mean)
        ax.bar(x + (i - 1.5) * width, mean, width, yerr=[lower, std],
               capsize=2, label=method, color=COLORS[method], alpha=0.9)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([f"n = {n}" for n in N_DIMS])
    ax.set_ylabel("Final best objective (log scale)")
    ax.set_title("Final Objective by Method")
    ax.legend(frameon=False, fontsize=7)

    # (b) n = 30 时按函数评估次数比较收敛过程
    ax = axes[1]
    ga_rows = [r for r in read_csv("encoding_curves.csv") if r["n"] == "30"]
    ga_curves = seed_curves(ga_rows, ("encoding",), "generation")
    for encoding, label in (("binary", "Binary GA"), ("real", "Real GA")):
        gen, y = ga_curves[(encoding,)]
        evals = (gen + 1.0) * 100.0
        ax.plot(evals, np.maximum(y.mean(axis=0), 1e-8), color=COLORS[label],
                label=label, linewidth=1.5)

    gd_rows = read_csv("gd_curves_n30.csv")
    gd_curves = seed_curves(gd_rows, ("method",), "evaluation")
    for method in ("GD (random init)", "GD (near-origin init)"):
        evals, y = gd_curves[(method,)]
        keep = np.arange(1, len(evals), max(1, len(evals) // 400))
        mean = y.mean(axis=0)[keep]
        std = y.std(axis=0)[keep]
        ax.plot(evals[keep], np.maximum(mean, 1e-8), color=COLORS[method],
                label=method, linewidth=1.5, linestyle="--")
        ax.fill_between(evals[keep], np.maximum(mean - std, mean * 0.1),
                        mean + std, color=COLORS[method], alpha=0.12,
                        linewidth=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best objective (log scale)")
    ax.set_title("Convergence (n = 30)")
    ax.legend(frameon=False, fontsize=7)

    # (c) n = 30 时各方法最终值的分布
    ax = axes[2]
    data = [grouped[(method, 30)] for method in METHODS]
    boxes = ax.boxplot(data, tick_labels=[m.replace(" (", "\n(") for m in METHODS],
                       patch_artist=True, widths=0.6)
    for patch, method in zip(boxes["boxes"], METHODS):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.75)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Final best objective (log scale)")
    ax.set_title("Distribution at n = 30")
    ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    fig.savefig(OUT / "fig_gd_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "output")
    args = parser.parse_args()

    global OUT
    OUT = args.out
    plot_convergence()
    plot_parameter_effects()
    plot_generations_effect()
    plot_gd_comparison()
    print(f"图表已保存到 {OUT}")


if __name__ == "__main__":
    main()
