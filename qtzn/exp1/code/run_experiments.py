"""运行编码对比、参数敏感性、梯度下降对比实验，结果保存为 CSV。"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from ga import BinaryGA, RealGA, multi_start_gd

N_DIMS = (10, 30, 50)
DEFAULT = {"pop_size": 100, "pc": 0.9, "pm": 0.03, "gens": 500}
FACTORS = {
    "population": ("pop_size", [50, 100, 150, 200]),
    "crossover": ("pc", [0.8, 0.85, 0.9, 0.95]),
    "mutation": ("pm", [0.01, 0.03, 0.05, 0.1]),
    "generations": ("gens", [100, 300, 500, 1000]),
}
METHOD_NAMES = {
    "binary": "Binary GA",
    "real": "Real GA",
}


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(values, runtime):
    values = np.asarray(values, dtype=float)
    return {
        "runs": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "runtime": float(runtime),
    }


def make_ga(encoding, n, cfg, seed):
    if encoding == "binary":
        return BinaryGA(n, seed=seed, **cfg)
    return RealGA(n, seed=seed, **cfg)


def run_encoding_experiment(seeds, cfg, out_dir):
    curve_rows = []
    final_rows = []
    summary_rows = []
    finals = {}

    for n in N_DIMS:
        for encoding in ("binary", "real"):
            values = []
            runtimes = []
            curves = []
            for seed in seeds:
                start = time.perf_counter()
                res = make_ga(encoding, n, cfg, seed).run()
                runtime = time.perf_counter() - start

                values.append(res["best_f"])
                runtimes.append(runtime)
                curves.append(res["history"])
                finals[(n, encoding, seed)] = res["best_f"]
                final_rows.append({
                    "n": n, "encoding": encoding, "seed": seed,
                    "final_best": res["best_f"], "runtime": runtime,
                })
                for gen, val in enumerate(res["history"]):
                    curve_rows.append({
                        "n": n, "encoding": encoding, "seed": seed,
                        "generation": gen, "best_f": val,
                    })

            stats = summarize(values, np.sum(runtimes))
            summary_rows.append({"n": n, "encoding": encoding, **stats})
            print(f"  n={n:2d} {encoding:6s} mean={stats['mean']:.4e} "
                  f"std={stats['std']:.2e} time={stats['runtime']:.1f}s")

    write_csv(out_dir / "encoding_curves.csv",
              ["n", "encoding", "seed", "generation", "best_f"], curve_rows)
    write_csv(out_dir / "encoding_runs.csv",
              ["n", "encoding", "seed", "final_best", "runtime"], final_rows)
    write_csv(out_dir / "encoding_summary.csv",
              ["n", "encoding", "runs", "mean", "std", "median", "min",
               "max", "runtime"], summary_rows)
    return finals, summary_rows


def run_param_experiment(seeds, base_cfg, factors, out_dir):
    run_rows = []
    summary_rows = []
    default_cfg = dict(base_cfg)

    for factor, (key, values) in factors.items():
        for value in values:
            cfg = dict(default_cfg)
            cfg[key] = value
            finals = []
            runtimes = []
            for seed in seeds:
                start = time.perf_counter()
                res = RealGA(30, seed=seed, **cfg).run()
                runtime = time.perf_counter() - start
                finals.append(res["best_f"])
                runtimes.append(runtime)
                run_rows.append({
                    "factor": factor, "value": value, "seed": seed,
                    "final_best": res["best_f"], "runtime": runtime,
                    "pop_size": cfg["pop_size"], "pc": cfg["pc"],
                    "pm": cfg["pm"], "gens": cfg["gens"],
                })
            stats = summarize(finals, np.sum(runtimes))
            summary_rows.append({"factor": factor, "value": value, **stats})
            print(f"  {factor:12s}={value:<6g} mean={stats['mean']:.4e} "
                  f"std={stats['std']:.2e} time={stats['runtime']:.1f}s")

    write_csv(out_dir / "param_runs.csv",
              ["factor", "value", "seed", "final_best", "runtime", "pop_size",
               "pc", "pm", "gens"], run_rows)
    write_csv(out_dir / "param_summary.csv",
              ["factor", "value", "runs", "mean", "std", "median", "min",
               "max", "runtime"], summary_rows)
    return summary_rows


def run_gd_experiment(seeds, ga_finals, budget, out_dir):
    run_rows = []
    summary_rows = []
    curve_rows = []
    comparison_rows = []

    # GA 的结果直接用于对比
    for n in N_DIMS:
        for encoding in ("binary", "real"):
            for seed in seeds:
                comparison_rows.append({
                    "method": METHOD_NAMES[encoding], "n": n, "seed": seed,
                    "final_best": ga_finals[(n, encoding, seed)],
                })

    methods = (
        ("GD (random init)", dict(kind="gd", lr=0.01, init_scale=None)),
        ("GD (near-origin init)", dict(kind="gd", lr=0.001, init_scale=0.5)),
    )

    for n in N_DIMS:
        for method, kwargs in methods:
            start = time.perf_counter()
            res = multi_start_gd(n, seeds, budget=budget, **kwargs)
            runtime = time.perf_counter() - start

            for seed, value in zip(seeds, res["finals"]):
                run_rows.append({
                    "n": n, "method": method, "seed": seed,
                    "final_best": float(value),
                })
                comparison_rows.append({
                    "method": method, "n": n, "seed": seed,
                    "final_best": float(value),
                })
            stats = summarize(res["finals"], runtime)
            summary_rows.append({"n": n, "method": method, **stats})
            print(f"  n={n:2d} {method:22s} mean={stats['mean']:.4e} "
                  f"std={stats['std']:.2e} time={stats['runtime']:.1f}s")

            # 只保存 n=30 的收敛曲线用于绘图（每个起点的独立曲线）
            if n == 30:
                stride = max(1, res["iters"] // 1000)
                for seed, hist in zip(seeds, res["histories"]):
                    for i, val in enumerate(hist):
                        if i % stride and i != len(hist) - 1:
                            continue
                        curve_rows.append({
                            "n": n, "method": method, "seed": seed,
                            "evaluation": i,
                            "best_f": float(val) if np.isfinite(val) else 1e3,
                        })

    write_csv(out_dir / "gd_runs.csv",
              ["n", "method", "seed", "final_best"], run_rows)
    write_csv(out_dir / "gd_summary.csv",
              ["n", "method", "runs", "mean", "std", "median", "min", "max",
               "runtime"], summary_rows)
    write_csv(out_dir / "gd_curves_n30.csv",
              ["n", "method", "seed", "evaluation", "best_f"], curve_rows)
    write_csv(out_dir / "comparison_runs.csv",
              ["method", "n", "seed", "final_best"], comparison_rows)

    summary = {}
    for row in comparison_rows:
        summary.setdefault((row["method"], row["n"]), []).append(
            row["final_best"])
    comparison_summary = []
    for (method, n), values in summary.items():
        stats = summarize(values, 0.0)
        comparison_summary.append({"method": method, "n": n, **stats})
    write_csv(out_dir / "comparison_summary.csv",
              ["method", "n", "runs", "mean", "std", "median", "min", "max",
               "runtime"], comparison_summary)
    return summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="快速冒烟测试（减小规模）")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "output")
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.seeds))
    cfg = dict(DEFAULT)
    factor_values = FACTORS
    gd_budget = (DEFAULT["gens"] + 1) * DEFAULT["pop_size"]

    if args.quick:
        seeds = list(range(min(3, args.seeds)))
        cfg["gens"] = 100
        factor_values = {
            "population": ("pop_size", [50, 100, 200]),
            "crossover": ("pc", [0.8, 0.9]),
            "mutation": ("pm", [0.01, 0.05]),
            "generations": ("gens", [100, 300]),
        }
        gd_budget = 3000

    print(f"Seeds: {seeds}, GA config: {cfg}")
    print("1/3 编码方式对比")
    ga_finals, _ = run_encoding_experiment(seeds, cfg, out_dir)

    print("2/3 参数敏感性")
    run_param_experiment(seeds, cfg, factor_values, out_dir)

    print("3/3 梯度下降对比")
    run_gd_experiment(seeds, ga_finals, gd_budget, out_dir)

    print(f"结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
