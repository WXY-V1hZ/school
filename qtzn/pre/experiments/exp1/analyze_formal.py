import csv
from itertools import product
from statistics import mean, median, stdev

from ga.analysis import PAIRS, STRATEGIES, convergence, deltas, load_runs, wins
from ga.records import GROUPS, INSTANCES, RESULTS, SEEDS, STEPS, gap_at

OUT = RESULTS / "formal"


def write_csv(name, columns, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def summarize(runs):
    write_csv("scores", "instance seed group optimal best gap_pct last_improvement tokens seconds",
              [(n, s, g, r["optimal"], r["best"], r["gap"], r["times"][-1], r["tokens"], r["seconds"])
               for (n, s, g), r in runs.items()])
    summary = []
    for name in (*INSTANCES, "All"):
        for group in GROUPS:
            rs = [runs[n, s, group] for n, s in PAIRS if name in (n, "All")]
            gaps = [r["gap"] for r in rs]
            summary.append((name, group, mean(gaps), median(gaps), stdev(gaps),
                            mean(r["seconds"] for r in rs), sum(r["tokens"] for r in rs)))
            print(name, group, *(round(x, 3) for x in summary[-1][2:]))
    write_csv("summary", "instance group mean_gap_pct median_gap_pct sd_pp mean_seconds total_tokens", summary)
    comparisons = []
    for ref in GROUPS[:2]:
        ds = deltas(runs, ref)
        grouped = [mean(ds[i:i+len(SEEDS)]) for i in range(0, len(ds), len(SEEDS))]
        deviations = [abs(sum(s*v for s, v in zip(signs, grouped)))
                      for signs in product((-1, 1), repeat=len(grouped))]
        p = mean(x >= abs(sum(grouped))-1e-9 for x in deviations)
        comparisons.append((ref, *wins(ds), *wins(grouped), mean(ds), median(ds), p))
    write_csv("comparisons", "reference wins ties losses instance_wins instance_ties instance_losses mean_delta_pp median_delta_pp two_sided_p", comparisons)
    timeline = convergence(runs, STEPS)
    write_csv("convergence", "generation Fixed Adaptive LLM", timeline)
    print([tuple(round(x, 2) for x in row) for row in timeline[::4]])
    actions = []
    for n, s in PAIRS:
        r=runs[n, s, "LLM"]
        for p, stop in zip(r["periods"], STEPS[1:]):
            a=p["action"]
            start=p["state"]["generation"]
            actions.append((n, s, start, stop, a["strategy"], a["crossover_rate"], a["mutation_rate"],
                            gap_at(r, start), gap_at(r, stop), p["usage"]["total_tokens"], a["reason"]))
    write_csv("decisions", "instance seed start end strategy crossover mutation gap_before gap_after tokens reason", actions)
    for mode in STRATEGIES:
        rows=[a for a in actions if a[4]==mode]
        if rows:
            print(mode, len(rows), mean(a[5] for a in rows), mean(a[6] for a in rows))
    print("reasoning", sum((p["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
          for n, s in PAIRS for p in runs[n, s, "LLM"]["periods"]))


if __name__ == "__main__":
    summarize(load_runs())
