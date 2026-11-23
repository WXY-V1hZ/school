import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
_OUTPUT_DIR = _CODE_DIR.parent / "output"
sys.path.insert(0, str(_CODE_DIR))

from exp3 import main as run_simulation, ERROR_TYPES


def parse_args():
    parser = argparse.ArgumentParser(description="多种子随机策略实验")
    parser.add_argument("--n-seeds", type=int, default=30,
                        help="随机种子数量，默认 30")
    parser.add_argument("--seed-start", type=int, default=0,
                        help="起始随机种子，默认 0")
    parser.add_argument("--output-dir", type=str, default=str(_OUTPUT_DIR),
                        help="结果输出目录")
    return parser.parse_args()


def summarize(values):
    """计算均值、样本标准差、最小值、最大值与中位数。"""
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "min": None,
                "max": None, "median": None, "n": 0}
    return {
        "mean": statistics.fmean(clean),
        "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
        "median": statistics.median(clean),
        "n": len(clean),
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    overall_start = time.perf_counter()
    for seed in range(args.seed_start, args.seed_start + args.n_seeds):
        result = run_simulation(seed=seed, verbose=False)
        runs.append(result)
        print(f"[seed {seed:02d}] success_rate={result['success_rate']:.4f}, "
              f"avg_latency={result['avg_latency']:.4f}, "
              f"errors={result['n_errors']}, "
              f"time={result['wall_time_sec']:.2f}s", flush=True)

    # 保存逐次运行的 CSV
    csv_path = output_dir / "random_runs.csv"
    fieldnames = ["seed", "success_rate", "avg_latency", "n_tasks", "n_success",
                  "n_errors"] + ERROR_TYPES + ["wall_time_sec"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            row = {
                "seed": run["seed"],
                "success_rate": run["success_rate"],
                "avg_latency": run["avg_latency"],
                "n_tasks": run["n_tasks"],
                "n_success": run["n_success"],
                "n_errors": run["n_errors"],
                "wall_time_sec": run["wall_time_sec"],
            }
            for error_type in ERROR_TYPES:
                row[error_type] = run["error_counts"][error_type]
            writer.writerow(row)

    # 汇总统计
    success_stats = summarize([r["success_rate"] for r in runs])
    latency_stats = summarize([r["avg_latency"] for r in runs])

    error_totals = {et: sum(r["error_counts"][et] for r in runs)
                    for et in ERROR_TYPES}
    error_means = {et: error_totals[et] / len(runs) for et in ERROR_TYPES}

    node_choice_totals = {}
    for run in runs:
        for node_id, count in run["node_choice_count"].items():
            node_choice_totals[node_id] = node_choice_totals.get(node_id, 0) + count

    # 汇总各节点在全部运行中的尝试次数、成功率与平均时延
    node_outcome_totals = {}
    for run in runs:
        for node_id, record in run["node_outcomes"].items():
            agg = node_outcome_totals.setdefault(node_id, {
                "attempts": 0,
                "successes": 0,
                "latency_sum": 0.0,
                "error_counts": {},
            })
            agg["attempts"] += record["attempts"]
            agg["successes"] += record["successes"]
            agg["latency_sum"] += record["latency_sum"]
            for error_name, count in record["error_counts"].items():
                agg["error_counts"][error_name] = (
                    agg["error_counts"].get(error_name, 0) + count
                )
    for agg in node_outcome_totals.values():
        agg["success_rate"] = agg["successes"] / agg["attempts"]
        agg["avg_latency"] = (
            agg["latency_sum"] / agg["successes"]
            if agg["successes"] > 0 else float("nan")
        )

    # 成功任务的平均时延构成
    component_keys = ["trans_time_mean", "wait_time_mean", "exe_time_mean"]
    component_means = {
        key: statistics.fmean(run["latency_components"][key] for run in runs)
        for key in component_keys
    }

    summary = {
        "experiment": "exp3_random_policy",
        "policy": "DemoRandom",
        "n_seeds": len(runs),
        "seed_start": args.seed_start,
        "n_tasks_per_run": runs[0]["n_tasks"],
        "success_rate_stats": success_stats,
        "avg_latency_stats": latency_stats,
        "latency_component_means": component_means,
        "error_totals": error_totals,
        "error_means_per_run": error_means,
        "node_choice_totals": dict(sorted(
            node_choice_totals.items(), key=lambda item: int(item[0]))),
        "node_outcome_totals": dict(sorted(
            node_outcome_totals.items(), key=lambda item: int(item[0]))),
        "total_wall_time_sec": time.perf_counter() - overall_start,
        "runs": runs,
    }

    json_path = output_dir / "random_runs.json"
    with open(json_path, "w", encoding="utf-8") as fw:
        json.dump(summary, fw, ensure_ascii=False, indent=2)

    print("\n===============================================")
    print(f"Success rate : mean={success_stats['mean']:.4f}, "
          f"std={success_stats['std']:.4f}, "
          f"range=[{success_stats['min']:.4f}, {success_stats['max']:.4f}]")
    print(f"Avg latency  : mean={latency_stats['mean']:.4f}, "
          f"std={latency_stats['std']:.4f}, "
          f"range=[{latency_stats['min']:.4f}, {latency_stats['max']:.4f}]")
    print(f"Error totals : {error_totals}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
