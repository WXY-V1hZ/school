import csv
from dataclasses import asdict
from itertools import product
from statistics import mean, stdev

from .control import EFFORTS, adaptive, fixed
from .core import Action, run
from .records import END, GROUPS, INSTANCES, INTERVAL, RESULTS, ROOT, SEEDS, SIZE, STEPS, effort_job, formal_job, gap, gap_at
from .tsp import TSP, baseline, known_optimum

EIL51 = ROOT / "data/eil51.tsp"
PAIRS = list(product(INSTANCES, SEEDS))
STRATEGIES = ("explore", "exploit", "maintain")
BASELINES = {"fixed": "固定参数", "adaptive": "人工规则"}


def load_runs():
    runs = {}
    for name, seed in PAIRS:
        initial = None
        for group in GROUPS:
            job, path = formal_job(name, seed, group)
            r = job.read(path)
            state = r["periods"][0]["state"]
            if initial is not None and state != initial:
                raise ValueError(f"{name} seed {seed}: 初始种群统计不一致")
            initial = state
            runs[name, seed, group] = r
    return runs


def convergence(runs, generations):
    return [
        (g, *(mean(gap_at(runs[n, s, group], g) for n, s in PAIRS) for group in GROUPS))
        for g in generations
    ]


def deltas(runs, ref):
    return [runs[n, s, "LLM"]["gap"] - runs[n, s, ref]["gap"] for n, s in PAIRS]


def wins(ds):
    return (sum(v<0 for v in ds), ds.count(0), sum(v>0 for v in ds))


def baseline_lengths(group):
    file, threshold, rate = {
        "fixed": ("profile", "0", "0.2"),
        "adaptive": ("grid", "10", "0.3"),
    }[group]
    with (RESULTS / "adaptive" / f"adaptive-{file}.csv").open() as f:
        rows = [(int(r["seed"]), int(float(r["best"]))) for r in csv.DictReader(f)
                if (r["instance"], r["threshold"], r["rate"]) == ("eil51", threshold, rate)]
    if sorted(seed for seed, _ in rows) != list(SEEDS):
        raise ValueError(f"{group}: 校准种子缺失或重复")
    return dict(rows)


def collect():
    rows = [(group, seed, length, 0, 0, None) for group in BASELINES
            for seed, length in baseline_lengths(group).items()]
    for effort, seed in product(EFFORTS, SEEDS):
        job, path = effort_job(effort, seed)
        r = job.read(path)
        reasoning = sum((p["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
                        for p in r["periods"])
        rows.append((effort, seed, int(r["best"]), r["tokens"], reasoning, r["seconds"]))
    return rows


def replay(group):
    problem = TSP.from_tsplib(EIL51)
    optimal = known_optimum(EIL51)
    if group in EFFORTS:
        job, path = effort_job(group, 0)
        record = job.read(path)
        expected = record["best"]

        def controller(state):
            p = record["periods"][state.generation // INTERVAL]
            if not p["state"].items() <= asdict(state).items():
                raise ValueError(f"{group}: 第 {state.generation} 代回放不一致")
            return Action(**p["action"])
    else:
        expected = baseline_lengths(group)[0]
        controller = {"fixed": fixed, "adaptive": adaptive}[group]

    rows = []
    interval = END if group == "fixed" else INTERVAL
    for step in run(problem, baseline, controller, size=SIZE, generations=END, seed=0, interval=interval):
        rows.append(dict(state=asdict(step.state), gap_percent=gap(step.state.best, optimal),
                         decision=asdict(step.decision) if step.decision else None))
    if step.state.best != expected or (group in EFFORTS and list(step.solution) != record["solution"]):
        raise ValueError(f"{group}: 末代回放与历史记录不一致")
    return rows


def periods(rows):
    for start, stop in zip(STEPS, STEPS[1:]):
        action = rows[start]["decision"] or rows[0]["decision"]
        yield dict(action, start=start, end=stop, before=int(rows[start]["state"]["best"]),
                   after=int(rows[stop]["state"]["best"]),
                   diversity=round(mean(r["state"]["diversity"] for r in rows[start:stop]), 3))


def summarize_effort(rows, output):
    optimal = known_optimum(EIL51)
    stats = {}
    with (output / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("group seed length total_tokens reasoning_tokens seconds gap_percent".split())
        for row in rows:
            writer.writerow([*row, gap(row[2], optimal)])
    for key in (*BASELINES, *EFFORTS):
        group = sorted(r for r in rows if r[0] == key)
        gaps = [gap(r[2], optimal) for r in group]
        times = [r[5] for r in group if r[5] is not None]
        stats[key] = dict(gaps=gaps, avg=mean(gaps), sd=stdev(gaps), best=min(gaps), worst=max(gaps),
                          tokens=mean(r[3] for r in group), reasoning=mean(r[4] for r in group),
                          seconds=mean(times) if times else None)
    with (output / "calibration.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("group mean_gap_pct sample_sd_pp min_gap_pct max_gap_pct mean_tokens mean_reasoning_tokens mean_seconds_seeds_1_4".split())
        for k, r in stats.items():
            writer.writerow([k, *(round(v, 4) if v is not None else "" for a, v in r.items() if a != "gaps")])
    return stats
