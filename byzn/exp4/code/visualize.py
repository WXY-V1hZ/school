import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
_OUTPUT_DIR = _CODE_DIR.parent / "output"
_SUMMARY_PATH = _OUTPUT_DIR / "comparison_summary.json"
_CSV_PATH = _OUTPUT_DIR / "comparison_runs.csv"

# 经 dataviz 规范校验的分类色与图表底色
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

DPI = 160


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.grid": True,
        "axes.axisbelow": True,
        "legend.frameon": False,
    })


def style_ax(ax, xgrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x" if xgrid else "y", color=GRID, linewidth=0.8)
    ax.tick_params(length=0)


def load_data():
    with open(_SUMMARY_PATH, encoding="utf-8") as fr:
        summary = json.load(fr)
    rows = []
    with open(_CSV_PATH, newline="", encoding="utf-8") as fr:
        for row in csv.DictReader(fr):
            if row["kind"] != "main":
                continue
            row["success_rate"] = float(row["success_rate"])
            row["avg_latency"] = float(row["avg_latency"])
            row["seed"] = int(row["seed"])
            rows.append(row)
    return summary, rows


def plot_metric_comparison(summary, rows, out):
    labels = ["DemoRandom\n(30 seeds)", "DemoHere\n(deterministic)"]
    colors = [BLUE, ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    metrics = [
        ("success_rate", "Success rate of all tasks",
         summary["random"]["success_rate_stats"],
         summary["heuristic"]["success_rate_stats"]),
        ("avg_latency", "Average latency per task (s)",
         summary["random"]["avg_latency_stats"],
         summary["heuristic"]["avg_latency_stats"]),
    ]
    for ax, (key, ylabel, rand_stats, heur_stats) in zip(axes, metrics):
        means = [rand_stats["mean"], heur_stats["mean"]]
        stds = [rand_stats["std"], heur_stats["std"]]
        x = np.arange(2)
        bars = ax.bar(x, means, width=0.46, color=colors,
                      yerr=stds, capsize=6,
                      error_kw={"elinewidth": 1.2, "ecolor": INK_SECONDARY})
        rand_values = [row[key] for row in rows
                       if row["policy"] == "DemoRandom"]
        jitter = np.linspace(-0.05, 0.05, len(rand_values))
        ax.scatter(np.zeros(len(rand_values)) + jitter, rand_values,
                   s=12, color=INK_SECONDARY, alpha=0.45, zorder=3,
                   linewidths=0)
        heur_values = [row[key] for row in rows
                       if row["policy"] == "DemoHere"]
        ax.scatter(np.ones(len(heur_values)), heur_values,
                   s=12, color=INK_SECONDARY, alpha=0.45, zorder=3,
                   linewidths=0)
        ylim_top = 1.12 if key == "success_rate" else max(
            np.array(means) + np.array(stds)) * 1.22
        for bar, mean, std in zip(bars, means, stds):
            ax.annotate(f"{mean:.4f}",
                        (bar.get_x() + bar.get_width() / 2,
                         mean + std + ylim_top * 0.025),
                        ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, color=INK, pad=10)
        style_ax(ax)
        ax.set_ylim(0.0, ylim_top)

    fig.suptitle("Heuristic policy versus random baseline (bars: mean, whiskers: std)",
                 fontsize=12, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_per_seed(rows, out):
    random_rows = sorted([r for r in rows if r["policy"] == "DemoRandom"],
                         key=lambda r: r["seed"])
    heur_rows = sorted([r for r in rows if r["policy"] == "DemoHere"],
                       key=lambda r: r["seed"])
    seeds = [r["seed"] for r in random_rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    specs = [
        ("success_rate", "Success rate"),
        ("avg_latency", "Average latency (s)"),
    ]
    for ax, (key, ylabel) in zip(axes, specs):
        ax.plot(seeds, [r[key] for r in random_rows], color=BLUE,
                linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label="DemoRandom")
        ax.plot(seeds, [r[key] for r in heur_rows], color=ORANGE,
                linewidth=2, marker="s", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2,
                label="DemoHere")
        ax.set_xlabel("Random seed")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, color=INK, pad=10)
        ax.set_xticks(range(0, max(seeds) + 1, 5))
        style_ax(ax)
        ax.legend(loc="best", fontsize=9, labelcolor=INK_SECONDARY)
        if key == "success_rate":
            ax.set_ylim(0.70, 1.02)
        else:
            ax.set_ylim(10, 40)

    fig.suptitle("Per-seed metrics: random variability versus deterministic heuristic",
                 fontsize=12, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_latency_distribution(summary, out):
    rand_samples = np.sort(np.array(
        summary["random"]["latency_samples"], dtype=float))
    heur_samples = np.sort(np.array(
        summary["heuristic"]["latency_samples"], dtype=float))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    for samples, color, label in [
            (rand_samples, BLUE, "DemoRandom"),
            (heur_samples, ORANGE, "DemoHere")]:
        y = np.arange(1, len(samples) + 1) / len(samples)
        ax.plot(samples, y, color=color, linewidth=2, label=label)
    ax.set_xlabel("Task latency, wait + execution (s, log scale)")
    ax.set_ylabel("Cumulative fraction of successful tasks")
    ax.set_title("Latency CDF of successful tasks", fontsize=11,
                 color=INK, pad=10)
    ax.set_xscale("log")
    ax.set_xlim(1, max(rand_samples.max(), heur_samples.max()) * 1.05)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.set_ylim(0, 1.02)
    ax.axhline(0.9, color=AXIS, linewidth=0.8, zorder=0)
    stats_text = []
    for samples, label in [(rand_samples, "DemoRandom"),
                           (heur_samples, "DemoHere")]:
        p50 = float(np.quantile(samples, 0.5))
        p90 = float(np.quantile(samples, 0.9))
        stats_text.append(f"{label}: P50 = {p50:.1f}s, P90 = {p90:.1f}s")
    ax.text(0.03, 0.97, "\n".join(stats_text), transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=INK_SECONDARY,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": SURFACE,
                  "edgecolor": GRID, "linewidth": 0.8})
    style_ax(ax)
    ax.legend(loc="lower right", fontsize=9, labelcolor=INK_SECONDARY)

    # 时延分解：transmission、queue-only wait、execution
    ax = axes[1]
    rand_comp = summary["random"]["latency_components"]
    heur_comp = summary["heuristic"]["latency_components"]
    rand_queue = rand_comp["wait_time_mean"] - rand_comp["trans_time_mean"]
    heur_queue = heur_comp["wait_time_mean"] - heur_comp["trans_time_mean"]
    categories = ["DemoRandom", "DemoHere"]
    trans = [rand_comp["trans_time_mean"], heur_comp["trans_time_mean"]]
    queue = [rand_queue, heur_queue]
    exe = [rand_comp["exe_time_mean"], heur_comp["exe_time_mean"]]
    x = np.arange(2)
    width = 0.42
    b1 = ax.bar(x, trans, width, color=BLUE, label="Transmission")
    b2 = ax.bar(x, queue, width, bottom=trans, color=AQUA,
                label="Queue wait")
    b3 = ax.bar(x, exe, width, bottom=np.array(trans) + np.array(queue),
                color=ORANGE, label="Execution")
    for i in range(2):
        total = trans[i] + queue[i] + exe[i]
        ax.annotate(f"{total:.2f}s", (x[i], total),
                    textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9, color=INK)
        ax.annotate(f"{queue[i]:.2f}s", (x[i], trans[i] + queue[i] / 2),
                    ha="center", va="center", fontsize=8,
                    color="#ffffff")
    ax.set_xticks(x, categories)
    ax.set_ylabel("Mean time per successful task (s)")
    ax.set_title("Latency decomposition", fontsize=11, color=INK, pad=10)
    ax.set_ylim(0, 40)
    style_ax(ax)
    ax.legend(loc="upper right", fontsize=8, labelcolor=INK_SECONDARY)

    fig.suptitle("Latency distribution and components", fontsize=12,
                 color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_errors(summary, out):
    error_types = ["NetCongestionError", "InsufficientBufferError",
                   "TimeoutError"]
    labels = ["Net congestion", "Insufficient buffer", "Timeout"]
    colors = [BLUE, ORANGE, AQUA]
    rand = [summary["random"]["error_means_per_run"][e] for e in error_types]
    heur = [summary["heuristic"]["error_means_per_run"][e]
            for e in error_types]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(error_types))
    width = 0.36
    bars_r = ax.bar(x - width / 2, rand, width, color=BLUE,
                    label="DemoRandom")
    bars_h = ax.bar(x + width / 2, heur, width, color=ORANGE,
                    label="DemoHere")
    for bars in (bars_r, bars_h):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.1f}",
                        (bar.get_x() + bar.get_width() / 2, height),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean error count per run")
    ax.set_title("Failure composition: random versus heuristic",
                 fontsize=12, color=INK, pad=12)
    ax.set_ylim(0, max(rand) * 1.18)
    style_ax(ax)
    ax.legend(loc="upper right", fontsize=9, labelcolor=INK_SECONDARY)

    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_node_load(summary, out):
    rand_counts = summary["random"]["node_choice_totals"]
    heur_counts = summary["heuristic"]["node_choice_totals"]
    node_ids = sorted(set(rand_counts) | set(heur_counts), key=int)
    names = [f"n{i}" for i in node_ids]
    n_runs = summary["n_seeds"]
    rand_per_run = [rand_counts.get(str(i), 0) / n_runs for i in node_ids]
    heur_per_run = [heur_counts.get(str(i), 0) / n_runs for i in node_ids]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    x = np.arange(len(node_ids))
    width = 0.38
    ax.bar(x - width / 2, rand_per_run, width, color=BLUE,
           label="DemoRandom")
    ax.bar(x + width / 2, heur_per_run, width, color=ORANGE,
           label="DemoHere")
    ax.set_xticks(x, names)
    ax.set_xlabel("Compute node")
    ax.set_ylabel("Tasks assigned per run")
    ax.set_title("Task assignment load", fontsize=11, color=INK, pad=10)
    style_ax(ax)

    ax = axes[1]
    rand_outcomes = summary["random"]["node_outcome_totals"]
    heur_outcomes = summary["heuristic"]["node_outcome_totals"]
    rand_sr = [rand_outcomes.get(str(i), {}).get("success_rate", 0)
               for i in node_ids]
    heur_sr = [heur_outcomes.get(str(i), {}).get("success_rate", 0)
               for i in node_ids]
    ax.bar(x - width / 2, rand_sr, width, color=BLUE, label="DemoRandom")
    ax.bar(x + width / 2, heur_sr, width, color=ORANGE, label="DemoHere")
    ax.set_xticks(x, names)
    ax.set_xlabel("Compute node")
    ax.set_ylabel("Success rate")
    ax.set_title("Per-node success rate", fontsize=11, color=INK, pad=10)
    ax.set_ylim(0, 1.08)
    style_ax(ax)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper right", ncol=2,
               fontsize=9, labelcolor=INK_SECONDARY,
               bbox_to_anchor=(0.99, 1.0))

    fig.suptitle("Node load distribution explains the gain", fontsize=12,
                 color=INK, y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(summary, out):
    order = ["max_cpu", "latency_only", "no_guard", "no_buffer",
             "no_ddl", "full"]
    labels = ["Max CPU", "Latency only", "No guards", "No buffer",
              "No DDL", "Full"]
    ab = summary["ablation"]
    sr = [ab[m]["success_rate"] for m in order]
    lat = [ab[m]["avg_latency"] for m in order]
    # Full 变体用同一蓝色渐变中的深色强调，避免与误差类型配色冲突
    colors = [BLUE if m != "full" else "#184f95" for m in order]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    x = np.arange(len(order))
    ax.bar(x, sr, width=0.62, color=colors)
    for i, value in enumerate(sr):
        ax.annotate(f"{value:.3f}", (x[i], value),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.1)
    ax.set_title("Success rate by variant", fontsize=11, color=INK, pad=10)
    style_ax(ax)

    ax = axes[1]
    ax.bar(x, lat, width=0.62, color=colors)
    for i, value in enumerate(lat):
        ax.annotate(f"{value:.2f}", (x[i], value),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Average latency (s)")
    ax.set_ylim(0, 26)
    ax.set_title("Average latency by variant", fontsize=11, color=INK,
                 pad=10)
    style_ax(ax)

    ax = axes[2]
    bottom = np.zeros(len(order))
    error_types = ["NetCongestionError", "InsufficientBufferError",
                   "TimeoutError"]
    error_labels = ["Net congestion", "Insufficient buffer", "Timeout"]
    error_colors = [BLUE, ORANGE, AQUA]
    for etype, elabel, ecolor in zip(error_types, error_labels,
                                     error_colors):
        values = np.array([ab[m]["error_counts"][etype] for m in order])
        ax.bar(x, values, width=0.62, bottom=bottom, color=ecolor,
               label=elabel)
        bottom += values
    for i, total in enumerate(bottom):
        ax.annotate(f"{int(total)}", (x[i], total),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Failure count")
    ax.set_title("Failure composition by variant", fontsize=11,
                 color=INK, pad=10)
    ax.set_ylim(0, max(bottom) * 1.12)
    style_ax(ax)
    ax.legend(loc="upper right", fontsize=8, labelcolor=INK_SECONDARY)

    fig.suptitle("Ablation: contribution of queue, buffer and DDL guards",
                 fontsize=12, color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    summary, rows = load_data()
    plot_metric_comparison(summary, rows,
                           _OUTPUT_DIR / "metric_comparison.png")
    plot_per_seed(rows, _OUTPUT_DIR / "per_seed_metrics.png")
    plot_latency_distribution(summary,
                              _OUTPUT_DIR / "latency_distribution.png")
    plot_errors(summary, _OUTPUT_DIR / "error_comparison.png")
    plot_node_load(summary, _OUTPUT_DIR / "node_load.png")
    plot_ablation(summary, _OUTPUT_DIR / "ablation_analysis.png")
    print("Saved figures to", _OUTPUT_DIR)


if __name__ == "__main__":
    main()
