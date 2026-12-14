"""Reports consume saved observations only, without model calls."""

import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).parent / "experiment1-results" / ".mpl")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def heatmap(folder):
    scores = pd.read_csv(folder / "grid.csv").groupby(["pm", "pc"]).gap.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(scores, origin="lower", cmap="viridis_r")
    ax.set(
        xticks=range(11),
        xticklabels=scores.columns,
        yticks=range(11),
        yticklabels=scores.index,
        xlabel="pc",
        ylabel="pm",
        title="Pilot mean gap (%)",
    )
    for i, row in enumerate(scores.values):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if image.norm(value) > 0.5 else "black",
            )
    fig.colorbar(image)
    fig.savefig(folder / "grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def report(folder):
    traces, logs, runs = [], [], []
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        key = {k: r[k] for k in ("name", "seed", "arm")}
        traces.extend(dict(**key, **row) for row in r["history"])
        logs.extend(dict(**key, **d) for d in r["decisions"])
        runs.append(dict(**key, ga_s=r["ga_s"], gap=r["history"][-1]["gap"]))
    trace, log, results = map(pd.DataFrame, (traces, logs, runs))
    trace.to_csv(folder / "history.csv", index=False)
    log.drop(columns="raw", errors="ignore").to_csv(
        folder / "decisions.csv", index=False
    )
    results.to_csv(folder / "runs.csv", index=False)
    pairs = results.pivot(index=["name", "seed"], columns="arm", values="gap")
    if pairs.isna().any().any():
        raise ValueError("配对不完整")
    for other in "ADB":
        if other in pairs:
            pairs["C-" + other] = pairs.C - pairs[other]
    pairs.to_csv(folder / "pairs.csv")
    summary = pairs.groupby(level="name").mean()
    summary.loc["Mean"] = summary.mean()
    summary.to_csv(folder / "summary.csv")
    print(summary.round(3))
    calls = log[log.arm.isin(["C", "D"])].copy()
    calls["failed"] = calls.error.ne("")
    calls["requests"] = 1
    totals = calls.groupby("arm")[
        [
            "requests",
            "failed",
            "wait_s",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
            "cny_low",
            "cny_high",
        ]
    ].sum()
    cost = results.groupby("arm")[["ga_s"]].sum().join(totals).fillna(0)
    cost.to_csv(folder / "cost.csv")
    print(cost.to_string())
    curves = trace.groupby(["evals", "arm"]).gap.mean().unstack()
    ax = curves.plot(
        marker="o", ylabel="Mean gap (%)", xlabel="Route evaluations", logy=True
    )
    ax.figure.savefig(folder / "convergence.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)
