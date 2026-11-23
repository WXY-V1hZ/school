import argparse
import csv
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_OUTPUT_DIR = _CODE_DIR.parent / "output"
_EXP3_POLICY = _WORKSPACE_DIR / "exp3" / "code" / "policy3.py"

sys.path.insert(0, str(_CODE_DIR))

from exp4 import run_simulation, ERROR_TYPES  # noqa: E402
from policy4 import DemoHere  # noqa: E402

ABLATION_MODES = [
    "full",
    "no_ddl",
    "no_buffer",
    "no_guard",
    "latency_only",
    "max_cpu",
]


def load_random_policy():
    """按显式文件路径导入实验三的随机策略，避免同名模块冲突。"""
    spec = importlib.util.spec_from_file_location(
        "exp3_policy3", _EXP3_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DemoRandom


def summarize(values):
    """计算均值、样本标准差、最小值、最大值与中位数。"""
    clean = [v for v in values
             if v is not None and isinstance(v, (int, float))
             and math.isfinite(v)]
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


def aggregate_runs(runs, include_samples=True):
    """把多次运行结果聚合为均值、波动范围、错误与节点统计。"""
    success_stats = summarize([r["success_rate"] for r in runs])
    latency_stats = summarize([r["avg_latency"] for r in runs])

    error_totals = {
        et: sum(r["error_counts"][et] for r in runs) for et in ERROR_TYPES}
    error_means = {et: error_totals[et] / len(runs) for et in ERROR_TYPES}

    node_choice_totals = {}
    node_outcome_totals = {}
    for run in runs:
        for node_id, count in run["node_choice_count"].items():
            node_choice_totals[node_id] = (
                node_choice_totals.get(node_id, 0) + count)
        for node_id, record in run["node_outcomes"].items():
            agg = node_outcome_totals.setdefault(node_id, {
                "attempts": 0,
                "successes": 0,
                "latency_sum": 0.0,
                "assigned_bits": 0,
                "error_counts": {},
            })
            agg["attempts"] += record["attempts"]
            agg["successes"] += record["successes"]
            agg["latency_sum"] += record["latency_sum"]
            agg["assigned_bits"] += record["assigned_bits"]
            for name, count in record["error_counts"].items():
                agg["error_counts"][name] = (
                    agg["error_counts"].get(name, 0) + count)
    for agg in node_outcome_totals.values():
        agg["success_rate"] = agg["successes"] / agg["attempts"]
        agg["avg_latency"] = (
            agg["latency_sum"] / agg["successes"]
            if agg["successes"] > 0 else float("nan"))

    # 成功任务时延构成按任务池化统计
    trans_sum = wait_sum = exe_sum = 0.0
    n_success = 0
    latency_samples = []
    for run in runs:
        for item in run["task_records"]:
            if item["success"]:
                trans_sum += item["trans_time"]
                wait_sum += item["wait_time"]
                exe_sum += item["exe_time"]
                latency_samples.append(item["latency"])
                n_success += 1
    components = {
        "trans_time_mean": trans_sum / n_success if n_success else None,
        "wait_time_mean": wait_sum / n_success if n_success else None,
        "exe_time_mean": exe_sum / n_success if n_success else None,
    }

    result = {
        "n_runs": len(runs),
        "success_rate_stats": success_stats,
        "avg_latency_stats": latency_stats,
        "error_totals": error_totals,
        "error_means_per_run": error_means,
        "latency_components": components,
        "node_choice_totals": dict(sorted(
            node_choice_totals.items(), key=lambda item: int(item[0]))),
        "node_outcome_totals": dict(sorted(
            node_outcome_totals.items(), key=lambda item: int(item[0]))),
        "n_success_total": n_success,
    }
    if include_samples:
        result["latency_samples"] = latency_samples
    return result


def compare_with_exp3(random_runs, seed_start, n_seeds):
    """与实验三已保存的随机基线逐种子核对，验证复现一致性。"""
    path = _WORKSPACE_DIR / "exp3" / "output" / "random_runs.csv"
    if not path.exists():
        return {"checked": False, "reason": "exp3 baseline csv not found"}
    baseline = {}
    with open(path, newline="", encoding="utf-8") as fr:
        for row in csv.DictReader(fr):
            baseline[int(row["seed"])] = row
    max_sr_diff = 0.0
    max_lat_diff = 0.0
    matched = 0
    for run in random_runs:
        row = baseline.get(run["seed"])
        if row is None:
            continue
        max_sr_diff = max(
            max_sr_diff, abs(run["success_rate"] - float(row["success_rate"])))
        max_lat_diff = max(
            max_lat_diff, abs(run["avg_latency"] - float(row["avg_latency"])))
        matched += 1
    return {
        "checked": True,
        "baseline_file": str(path),
        "matched_seeds": matched,
        "max_abs_success_rate_diff": max_sr_diff,
        "max_abs_avg_latency_diff": max_lat_diff,
        "consistent": max_sr_diff < 1e-9 and max_lat_diff < 1e-9,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="随机策略与启发式策略对比实验")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default=str(_OUTPUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    DemoRandom = load_random_policy()
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))

    rows = []
    random_runs = []
    heuristic_runs = []
    overall_start = time.perf_counter()

    # 同一运行器、同一任务序列与场景下依次运行两种策略
    for seed in seeds:
        random_policy = DemoRandom(seed=seed)
        # 记录种子，便于结果字典与实验三基线逐种子核对
        random_policy.seed = seed
        random_result = run_simulation(random_policy, verbose=False)
        random_runs.append(random_result)
        rows.append({
            "kind": "main", "policy": "DemoRandom", "mode": "random",
            "seed": seed, **{k: random_result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **random_result["error_counts"],
        })
        print(f"[seed {seed:02d}] random    SR={random_result['success_rate']:.4f} "
              f"lat={random_result['avg_latency']:.4f} "
              f"errors={random_result['n_errors']} "
              f"t={random_result['wall_time_sec']:.3f}s", flush=True)

        heuristic_result = run_simulation(DemoHere(mode="full"), verbose=False)
        heuristic_runs.append(heuristic_result)
        rows.append({
            "kind": "main", "policy": "DemoHere", "mode": "full",
            "seed": seed, **{k: heuristic_result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **heuristic_result["error_counts"],
        })
        print(f"[seed {seed:02d}] heuristic SR={heuristic_result['success_rate']:.4f} "
              f"lat={heuristic_result['avg_latency']:.4f} "
              f"errors={heuristic_result['n_errors']} "
              f"t={heuristic_result['wall_time_sec']:.3f}s", flush=True)

    # 确定性检查：所有种子下的启发式结果应当完全一致
    heuristic_signatures = {
        (r["success_rate"], r["avg_latency"], r["n_errors"])
        for r in heuristic_runs
    }
    heuristic_deterministic = len(heuristic_signatures) == 1

    # 消融实验：所有变体都是确定性的，各运行一次
    ablation_runs = {}
    for mode in ABLATION_MODES:
        result = run_simulation(DemoHere(mode=mode), verbose=False)
        ablation_runs[mode] = result
        rows.append({
            "kind": "ablation", "policy": "DemoHere", "mode": mode,
            "seed": None, **{k: result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **result["error_counts"],
        })
        print(f"[ablation] {mode:12s} SR={result['success_rate']:.4f} "
              f"lat={result['avg_latency']:.4f} "
              f"errors={result['n_errors']}", flush=True)

    # 再运行一次 full 验证确定性
    repeat = run_simulation(DemoHere(mode="full"), verbose=False)
    full_reproducible = (
        repeat["success_rate"] == ablation_runs["full"]["success_rate"]
        and repeat["avg_latency"] == ablation_runs["full"]["avg_latency"]
        and repeat["n_errors"] == ablation_runs["full"]["n_errors"]
        and [r["task_id"] for r in repeat["task_records"] if not r["success"]]
        == [r["task_id"] for r in ablation_runs["full"]["task_records"]
            if not r["success"]]
    )

    # 逐次运行 CSV
    csv_path = output_dir / "comparison_runs.csv"
    fieldnames = ["kind", "policy", "mode", "seed", "success_rate",
                  "avg_latency", "n_tasks", "n_success", "n_errors"] + \
                 ERROR_TYPES + ["wall_time_sec"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    random_summary = aggregate_runs(random_runs)
    heuristic_summary = aggregate_runs(heuristic_runs)

    ablation_summary = {}
    for mode, result in ablation_runs.items():
        ablation_summary[mode] = {
            "success_rate": result["success_rate"],
            "avg_latency": result["avg_latency"],
            "n_success": result["n_success"],
            "n_errors": result["n_errors"],
            "error_counts": result["error_counts"],
            "rejection_stats": result["rejection_stats"],
            "latency_components": result["latency_components"],
            "node_choice_count": result["node_choice_count"],
            "latency_samples": [
                item["latency"] for item in result["task_records"]
                if item["success"]],
            "failed_task_ids": [
                item["task_id"] for item in result["task_records"]
                if not item["success"]],
            "wall_time_sec": result["wall_time_sec"],
        }

    random_sr = random_summary["success_rate_stats"]["mean"]
    random_lat = random_summary["avg_latency_stats"]["mean"]
    heuristic_sr = heuristic_summary["success_rate_stats"]["mean"]
    heuristic_lat = heuristic_summary["avg_latency_stats"]["mean"]

    summary = {
        "experiment": "exp4_heuristic_policy",
        "n_seeds": len(seeds),
        "seed_start": args.seed_start,
        "n_tasks_per_run": random_runs[0]["n_tasks"],
        "random": random_summary,
        "heuristic": heuristic_summary,
        "heuristic_deterministic_across_seeds": heuristic_deterministic,
        "heuristic_repeat_identical": full_reproducible,
        "improvement": {
            "success_rate_abs": heuristic_sr - random_sr,
            "success_rate_pct": (heuristic_sr - random_sr) / random_sr * 100,
            "avg_latency_abs": heuristic_lat - random_lat,
            "avg_latency_pct": (heuristic_lat - random_lat) / random_lat * 100,
            "error_reduction": (
                sum(random_summary["error_means_per_run"].values())
                - sum(heuristic_summary["error_means_per_run"].values())
            ),
        },
        "ablation": ablation_summary,
        "exp3_baseline_check": compare_with_exp3(
            random_runs, args.seed_start, len(seeds)),
        "total_wall_time_sec": time.perf_counter() - overall_start,
    }

    json_path = output_dir / "comparison_summary.json"
    with open(json_path, "w", encoding="utf-8") as fw:
        json.dump(summary, fw, ensure_ascii=False, indent=2)

    print("\n===============================================")
    print(f"Random    : SR={random_sr:.4f} "
          f"(std={random_summary['success_rate_stats']['std']:.4f}), "
          f"lat={random_lat:.4f} "
          f"(std={random_summary['avg_latency_stats']['std']:.4f})")
    print(f"Heuristic : SR={heuristic_sr:.4f}, lat={heuristic_lat:.4f}")
    print(f"Deterministic across seeds: {heuristic_deterministic}; "
          f"repeat identical: {full_reproducible}")
    print(f"Improvement: SR {summary['improvement']['success_rate_abs']:+.4f} "
          f"({summary['improvement']['success_rate_pct']:+.2f}%), "
          f"latency {summary['improvement']['avg_latency_abs']:+.4f} "
          f"({summary['improvement']['avg_latency_pct']:+.2f}%)")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
