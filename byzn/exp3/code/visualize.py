import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
_OUTPUT_DIR = _CODE_DIR.parent / "output"

# 采用经过校验的浅色图表配色：表面、文字、网格与分类色
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"

ERROR_TYPES = [
    "DuplicateTaskIdError",
    "NetworkXNoPathError",
    "IsolatedWirelessNode",
    "NetCongestionError",
    "InsufficientBufferError",
    "TimeoutError",
]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 9,
    "axes.labelcolor": SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": SECONDARY,
    "ytick.labelcolor": SECONDARY,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.dpi": 160,
    "savefig.dpi": 160,
})


def load_results():
    csv_path = _OUTPUT_DIR / "random_runs.csv"
    json_path = _OUTPUT_DIR / "random_runs.json"
    runs = pd.read_csv(csv_path)
    with open(json_path, "r", encoding="utf-8") as fr:
        summary = json.load(fr)
    return runs, summary


def style_axis(ax):
    """统一去除上、右边框，并保留浅色水平网格。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.9)
    ax.grid(axis="x", visible=False)


def plot_metrics_by_run(runs, summary):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    run_index = runs["seed"] + 1

    ax = axes[0]
    ax.plot(run_index, runs["success_rate"], color=BLUE, lw=1.6,
            marker="o", markersize=5, markeredgecolor=SURFACE,
            markeredgewidth=1.0)
    mean_sr = summary["success_rate_stats"]["mean"]
    ax.axhline(mean_sr, color=MUTED, lw=1.0)
    ax.text(0.02, 0.96, f"mean = {mean_sr:.3f}", transform=ax.transAxes,
            color=SECONDARY, fontsize=8, va="top", ha="left")
    ax.set_title("Success Rate Across Runs")
    ax.set_xlabel("Run index")
    ax.set_ylabel("Success rate of all tasks")
    ax.set_ylim(0.74, 0.87)
    style_axis(ax)

    ax = axes[1]
    ax.plot(run_index, runs["avg_latency"], color=ORANGE, lw=1.6,
            marker="o", markersize=5, markeredgecolor=SURFACE,
            markeredgewidth=1.0)
    mean_lat = summary["avg_latency_stats"]["mean"]
    ax.axhline(mean_lat, color=MUTED, lw=1.0)
    ax.text(0.02, 0.96, f"mean = {mean_lat:.2f}s", transform=ax.transAxes,
            color=SECONDARY, fontsize=8, va="top", ha="left")
    ax.set_title("Average Latency Across Runs")
    ax.set_xlabel("Run index")
    ax.set_ylabel("Average latency per task (s)")
    style_axis(ax)

    ax = axes[2]
    ax.scatter(runs["success_rate"], runs["avg_latency"], s=46, color=BLUE,
               edgecolors=SURFACE, linewidths=1.4, zorder=3)
    ax.axvline(mean_sr, color=MUTED, lw=1.0, zorder=1)
    ax.axhline(mean_lat, color=MUTED, lw=1.0, zorder=1)
    corr = runs["success_rate"].corr(runs["avg_latency"])
    ax.set_title("Success Rate vs Average Latency")
    ax.set_xlabel("Success rate of all tasks")
    ax.set_ylabel("Average latency per task (s)")
    ax.text(0.03, 0.97, f"Pearson r = {corr:.2f}", transform=ax.transAxes,
            color=SECONDARY, fontsize=8, va="top", ha="left")
    style_axis(ax)
    ax.grid(axis="x", alpha=0.9)

    fig.suptitle("Random Policy: Two Evaluation Metrics over 30 Seeded Runs",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(_OUTPUT_DIR / "metrics_by_run.png", bbox_inches="tight")
    plt.close(fig)


def plot_metric_distributions(runs, summary):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax = axes[0]
    values = runs["success_rate"]
    ax.hist(values, bins=10, color=BLUE, edgecolor=SURFACE, linewidth=1.2)
    mean_sr = summary["success_rate_stats"]["mean"]
    ax.axvline(mean_sr, color=SECONDARY, lw=1.1)
    ax.text(0.03, 0.96, f"mean = {mean_sr:.3f}\nmedian = {values.median():.3f}",
            transform=ax.transAxes, color=SECONDARY, fontsize=8,
            va="top", ha="left")
    ax.set_title("Distribution of Success Rate")
    ax.set_xlabel("Success rate of all tasks")
    ax.set_ylabel("Number of runs")
    style_axis(ax)

    ax = axes[1]
    values = runs["avg_latency"]
    ax.hist(values, bins=10, color=ORANGE, edgecolor=SURFACE, linewidth=1.2)
    mean_lat = summary["avg_latency_stats"]["mean"]
    ax.axvline(mean_lat, color=SECONDARY, lw=1.1)
    ax.text(0.03, 0.96, f"mean = {mean_lat:.2f}s\nmedian = {values.median():.2f}s",
            transform=ax.transAxes, color=SECONDARY, fontsize=8,
            va="top", ha="left")
    ax.set_title("Distribution of Average Latency")
    ax.set_xlabel("Average latency per task (s)")
    ax.set_ylabel("Number of runs")
    style_axis(ax)

    fig.suptitle("Random Policy: Metric Distributions across Seeds",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(_OUTPUT_DIR / "metric_distributions.png", bbox_inches="tight")
    plt.close(fig)


def plot_errors(runs, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    totals = [summary["error_totals"][et] for et in ERROR_TYPES]
    labels = [et.replace("Error", "") for et in ERROR_TYPES]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, totals, color=BLUE, height=0.62,
            edgecolor=SURFACE, linewidth=1.0)
    for y, value in zip(y_pos, totals):
        ax.text(value + max(totals) * 0.01, y, str(value), va="center",
                color=SECONDARY, fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title("Total Error Counts by Type (30 runs)")
    ax.set_xlabel("Error count (sum over runs)")
    ax.set_xlim(0, max(totals) * 1.16)
    style_axis(ax)
    ax.grid(axis="x", alpha=0.9)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    active_types = [et for et in ERROR_TYPES if summary["error_totals"][et] > 0]
    colors = [BLUE, ORANGE, AQUA]
    bottom = np.zeros(len(runs))
    run_index = runs["seed"] + 1
    for error_type, color in zip(active_types, colors):
        values = runs[error_type].to_numpy()
        ax.bar(run_index, values, bottom=bottom, color=color, width=0.82,
               edgecolor=SURFACE, linewidth=0.9,
               label=error_type.replace("Error", ""))
        bottom += values
    ax.set_title("Error Composition per Run")
    ax.set_xlabel("Run index")
    ax.set_ylabel("Errors per run")
    ax.legend(loc="upper left", ncol=3, handlelength=1.2,
              columnspacing=1.0, bbox_to_anchor=(0.0, 1.0))
    style_axis(ax)

    fig.suptitle("Random Policy: Failure Modes across 30 Seeded Runs",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(_OUTPUT_DIR / "error_analysis.png", bbox_inches="tight")
    plt.close(fig)


def plot_node_selection(summary):
    counts = summary["node_choice_totals"]
    node_ids = sorted(counts, key=lambda item: int(item))
    values = [counts[node_id] for node_id in node_ids]
    expected = summary["n_seeds"] * summary["n_tasks_per_run"] / len(node_ids)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x_pos = np.arange(len(node_ids))
    ax.bar(x_pos, values, color=BLUE, width=0.62,
           edgecolor=SURFACE, linewidth=1.0)
    ax.axhline(expected, color=SECONDARY, lw=1.1,
               label=f"Uniform expectation = {expected:.0f}")
    for x, value in zip(x_pos, values):
        ax.text(x, value + expected * 0.01, str(value), ha="center",
                color=SECONDARY, fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"n{node_id}" for node_id in node_ids])
    ax.set_title("Destination Node Selection Frequency")
    ax.set_xlabel("Compute node")
    ax.set_ylabel("Times selected (30 runs x 400 tasks)")
    ax.set_ylim(0, max(values) * 1.18)
    ax.legend(loc="upper right", handlelength=1.4)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(_OUTPUT_DIR / "node_selection.png", bbox_inches="tight")
    plt.close(fig)


def plot_node_performance(summary):
    outcomes = summary["node_outcome_totals"]
    node_ids = sorted(outcomes, key=int)
    success_rates = [outcomes[node_id]["success_rate"] for node_id in node_ids]
    latencies = [outcomes[node_id]["avg_latency"] for node_id in node_ids]
    x_pos = np.arange(len(node_ids))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    ax = axes[0]
    ax.bar(x_pos, success_rates, color=BLUE, width=0.62,
           edgecolor=SURFACE, linewidth=1.0)
    overall_sr = summary["success_rate_stats"]["mean"]
    ax.axhline(overall_sr, color=SECONDARY, lw=1.1)
    ax.text(0.02, 0.97, f"Overall mean = {overall_sr:.3f}",
            transform=ax.transAxes, color=SECONDARY, fontsize=8,
            va="top", ha="left")
    worst_idx = int(np.argmin(success_rates))
    best_idx = int(np.argmax(success_rates))
    for idx in (worst_idx, best_idx):
        ax.text(x_pos[idx], success_rates[idx] + 0.025,
                f"{success_rates[idx]:.3f}", ha="center",
                color=SECONDARY, fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"n{node_id}" for node_id in node_ids])
    ax.set_ylim(0, 1.08)
    ax.set_title("Success Rate by Offloading Destination")
    ax.set_xlabel("Compute node")
    ax.set_ylabel("Success rate of assigned tasks")
    style_axis(ax)

    ax = axes[1]
    ax.bar(x_pos, latencies, color=ORANGE, width=0.62,
           edgecolor=SURFACE, linewidth=1.0)
    overall_lat = summary["avg_latency_stats"]["mean"]
    ax.axhline(overall_lat, color=SECONDARY, lw=1.1,
               label=f"Overall mean = {overall_lat:.2f}s")
    slow_idx = int(np.argmax(latencies))
    fast_idx = int(np.argmin(latencies))
    for idx in (slow_idx, fast_idx):
        ax.text(x_pos[idx], latencies[idx] + 2.0,
                f"{latencies[idx]:.2f}s", ha="center",
                color=SECONDARY, fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"n{node_id}" for node_id in node_ids])
    ax.set_ylim(0, max(latencies) * 1.16)
    ax.set_title("Average Latency by Offloading Destination")
    ax.set_xlabel("Compute node")
    ax.set_ylabel("Average latency of successful tasks (s)")
    ax.legend(loc="upper left", handlelength=1.4)
    style_axis(ax)

    fig.suptitle("Random Policy: Heterogeneous Node Outcomes (30 Runs)",
                 color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(_OUTPUT_DIR / "node_performance.png", bbox_inches="tight")
    plt.close(fig)


def main():
    runs, summary = load_results()
    plot_metrics_by_run(runs, summary)
    plot_metric_distributions(runs, summary)
    plot_errors(runs, summary)
    plot_node_selection(summary)
    plot_node_performance(summary)
    print("Saved figures to", _OUTPUT_DIR)


if __name__ == "__main__":
    main()
