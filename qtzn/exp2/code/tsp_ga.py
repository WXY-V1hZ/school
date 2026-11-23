import argparse
import csv
import json
import math
import random
import shutil
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path


# 坐标按题目图片顺序录入；内部索引从 0 开始，导出的城市编号从 1 开始。
CITIES = (
    (565, 575), (25, 185), (345, 750), (945, 685), (845, 655),
    (880, 660), (25, 230), (525, 1000), (580, 1175), (650, 1130),
    (1605, 620), (1220, 580), (1465, 200), (1530, 5), (845, 680),
    (725, 370), (145, 665), (415, 635), (510, 875), (560, 365),
    (300, 465), (520, 585), (480, 415), (835, 625), (975, 580),
    (1215, 245), (1320, 315), (1250, 400), (660, 180), (410, 250),
)
ROOT = Path(__file__).resolve().parents[1]
MUTATION_RATES = (0.05, 0.1, 0.2)


@dataclass(frozen=True)
class Config:
    population: int = 100
    generations: int = 200
    crossover: float = 0.9
    tournament: int = 3
    elites: int = 1
    distance: str = "euclidean"

    def validate(self):
        if self.population < 2 or self.generations < 1:
            raise ValueError("种群大小至少为 2，迭代次数至少为 1")
        if not 0 <= self.crossover <= 1:
            raise ValueError("交叉概率必须在 [0, 1] 内")
        if not 1 <= self.tournament <= self.population:
            raise ValueError("锦标赛大小必须在 [1, 种群大小] 内")
        if not 1 <= self.elites < self.population:
            raise ValueError("精英数量必须在 [1, 种群大小) 内")
        if self.distance not in ("euclidean", "tsplib"):
            raise ValueError("距离模式必须是 euclidean 或 tsplib")


@dataclass
class Run:
    cities: int
    mutation: float
    seed: int
    best_length: float
    route: list[int]
    best_history: list[float]
    mean_history: list[float]
    seconds: float


def distance_matrix(points, mode="euclidean"):
    # 默认采用连续欧氏距离；可选 TSPLIB EUC_2D 的逐边四舍五入距离。
    matrix = [[math.dist(a, b) for b in points] for a in points]
    if mode == "tsplib":
        matrix = [[float(math.floor(d + 0.5)) for d in row] for row in matrix]
    return matrix


def tour_length(route, distances):
    # 最后一条边回到起点，计算完整闭合路径。
    return sum(distances[route[i - 1]][route[i]] for i in range(len(route)))


def pmx(parent_a, parent_b, left, right):
    # 使用半开区间 [left, right)，沿映射链消除区间外的重复城市。
    def child(first, second):
        result = second.copy()
        result[left:right] = first[left:right]
        mapping = dict(zip(first[left:right], second[left:right]))
        for i in (*range(left), *range(right, len(first))):
            gene = second[i]
            while gene in mapping:
                gene = mapping[gene]
            result[i] = gene
        return result

    return child(parent_a, parent_b), child(parent_b, parent_a)


def swap_mutation(route, probability, rng):
    # 变异概率按个体定义，每次变异交换两个不同位置。
    if rng.random() < probability:
        i, j = rng.sample(range(len(route)), 2)
        route[i], route[j] = route[j], route[i]


def solve(n, mutation, seed, config=Config()):
    config.validate()
    if not 2 <= n <= len(CITIES) or not 0 <= mutation <= 1:
        raise ValueError("城市数量或变异概率不合法")
    started = time.perf_counter()
    rng = random.Random(seed)
    distances = distance_matrix(CITIES[:n], config.distance)
    population = [rng.sample(range(n), n) for _ in range(config.population)]
    lengths = [tour_length(route, distances) for route in population]
    best_history, mean_history = [min(lengths)], [statistics.fmean(lengths)]

    def select():
        contestants = rng.sample(range(config.population), config.tournament)
        return population[min(contestants, key=lengths.__getitem__)]

    for _ in range(config.generations):
        # 精英直接复制，保证历史最优值不会因交叉或变异而丢失。
        elite_indices = sorted(range(config.population), key=lengths.__getitem__)
        offspring = [population[i].copy() for i in elite_indices[:config.elites]]
        while len(offspring) < config.population:
            first, second = select(), select()
            if rng.random() < config.crossover:
                left, right = sorted(rng.sample(range(n + 1), 2))
                children = pmx(first, second, left, right)
            else:
                children = first.copy(), second.copy()
            for route in children:
                swap_mutation(route, mutation, rng)
                offspring.append(route)
                if len(offspring) == config.population:
                    break
        population = offspring
        lengths = [tour_length(route, distances) for route in population]
        best_history.append(min(lengths))
        mean_history.append(statistics.fmean(lengths))

    index = min(range(config.population), key=lengths.__getitem__)
    # 从城市 1 起排仅改变表示，不改变路径或长度。
    route = population[index]
    start = route.index(0)
    route = route[start:] + route[:start]
    return Run(n, mutation, seed, lengths[index], route, best_history,
               mean_history, time.perf_counter() - started)


def exact_length(points, mode="euclidean"):
    # Held–Karp 动态规划仅用于 10 城市，作为独立的最优性参照。
    n = len(points)
    if not 2 <= n <= 12:
        raise ValueError("精确求解仅支持 2 至 12 个城市")
    distances = distance_matrix(points, mode)
    dp = {}
    for mask in range(1, 1 << (n - 1)):
        for end in range(1, n):
            bit = 1 << (end - 1)
            if not mask & bit:
                continue
            previous = mask ^ bit
            dp[mask, end] = (
                min(dp[previous, k] + distances[k][end]
                    for k in range(1, n) if previous & (1 << (k - 1)))
                if previous else distances[0][end]
            )
    full = (1 << (n - 1)) - 1
    return min(dp[full, end] + distances[end][0] for end in range(1, n))


def summarize(runs, optimum):
    lengths = [run.best_length for run in runs]
    best = min(runs, key=lambda run: run.best_length)
    convergence = []
    improvements = []
    for run in runs:
        initial, final = run.best_history[0], run.best_length
        threshold = final + 0.05 * (initial - final)
        convergence.append(next(i for i, value in enumerate(run.best_history)
                                if value <= threshold + 1e-9))
        improvements.append(100 * (initial - final) / initial)
    return {
        "cities": best.cities,
        "mutation": best.mutation,
        "repeats": len(runs),
        "best_length": min(lengths),
        "mean_length": statistics.fmean(lengths),
        "std_length": statistics.stdev(lengths) if len(runs) > 1 else None,
        "worst_length": max(lengths),
        "mean_seconds": statistics.fmean(run.seconds for run in runs),
        "mean_improvement_percent": statistics.fmean(improvements),
        "mean_generation_95pct_of_observed_gain": statistics.fmean(convergence),
        "exact_optimum": optimum if best.cities == 10 else None,
        "mean_gap_to_optimum_percent": (
            100 * (statistics.fmean(lengths) / optimum - 1)
            if best.cities == 10 else None
        ),
        "best_seed": best.seed,
        "closed_route_1based": [i + 1 for i in best.route] + [best.route[0] + 1],
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_chart(directory, name, title, xlabel, ylabel, series, route=False):
    # 使用本机 GNU Plotutils，无需 Python 绘图库或网络服务。
    data = "\n\n".join("\n".join(f"{x:.10g} {y:.10g}" for x, y in points)
                         for points in series) + "\n"
    options = [
        "graph", "-L", title, "-X", xlabel, "-Y", ylabel,
        "-C", "-m", "1", "-W", "0.0018", "-F", "HersheySans",
        "--title-font-name", "HersheySans", "-f", "0.022",
        "--title-font-size", "0.025", "--bitmap-size", "1800x1400",
        "--pen-colors", "1=#2563eb:2=#e17018:3=#13916b",
    ]
    if route:
        # 1800×1400 图中绘图区实际为 1080×840；按同一比例设置坐标范围。
        options += ["-S", "3", "0.009", "-x", "-80", "1720",
                    "-y", "-100", "1300"]
    else:
        options += ["-g", "3"]
    for fmt in ("svg", "png"):
        result = subprocess.run(options + ["-T", fmt], input=data.encode(),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=True)
        destination = directory / f"{name}.{fmt}"
        if fmt == "png":
            # 设置明确的 180 DPI 元数据，PNG 原始分辨率为 1800×1400。
            subprocess.run(["magick", "png:-", "-units", "PixelsPerInch",
                            "-density", "180", str(destination)],
                           input=result.stdout, check=True, capture_output=True)
        else:
            # SVG 与 PNG 使用相同宽高比，保证路径图的横纵坐标等比例。
            ET.register_namespace("", "http://www.w3.org/2000/svg")
            svg = ET.fromstring(result.stdout)
            svg.set("width", "1800px")
            svg.set("height", "1400px")
            destination.write_bytes(ET.tostring(svg, encoding="utf-8", xml_declaration=True))


def plot_results(directory, grouped, summaries):
    def mean_curve(runs, normalized=False):
        return [(i, statistics.fmean(
            run.best_history[i] / run.best_history[0]
            if normalized else run.best_history[i] for run in runs))
            for i in range(len(runs[0].best_history))]

    for n in (10, 30):
        render_chart(directory, f"mutation_convergence_{n}",
                     f"{n} cities: p=0.05 blue | p=0.10 orange | p=0.20 green",
                     "Generation", "Mean best-so-far tour length",
                     [mean_curve(grouped[n, p]) for p in MUTATION_RATES])
        rows = [row for row in summaries if row["cities"] == n]
        render_chart(directory, f"mutation_lengths_{n}",
                     f"{n} cities: mean blue | minimum orange | maximum green",
                     "Swap mutation probability", "Final tour length",
                     [[(row["mutation"], row[field]) for row in rows]
                      for field in ("mean_length", "best_length", "worst_length")])
        baseline = grouped[n, 0.1]
        best = min(baseline, key=lambda run: run.best_length)
        render_chart(directory, f"baseline_convergence_{n}",
                     f"{n} cities, p=0.10: best blue | population mean orange",
                     "Generation", "Mean tour length across runs",
                     [mean_curve(baseline),
                      [(i, statistics.fmean(run.mean_history[i] for run in baseline))
                       for i in range(len(best.best_history))]])
        closed = best.route + [best.route[0]]
        render_chart(directory, f"best_route_{n}",
                     f"{n} cities, p=0.10: best found length {best.best_length:.2f}",
                     "X coordinate", "Y coordinate",
                     [[CITIES[i] for i in closed]], route=True)

    render_chart(directory, "city_scale_convergence",
                 "p=0.10: 10 cities blue | 30 cities orange",
                 "Generation", "Mean best-so-far length / initial best length",
                 [mean_curve(grouped[n, 0.1], normalized=True) for n in (10, 30)])
    baseline_rows = [row for row in summaries if row["mutation"] == 0.1]
    render_chart(directory, "city_scale_runtime", "p=0.10: mean GA runtime",
                 "Number of cities", "Runtime (seconds)",
                 [[(row["cities"], row["mean_seconds"]) for row in baseline_rows]])


def print_analysis(summaries, optimum):
    print("\n实验统计（标准差为样本标准差，路径均含返回起点的边）：")
    print("城市  变异概率     最短长度     均值       标准差     平均耗时(s)")
    for row in summaries:
        std = f"{row['std_length']:.2f}" if row["std_length"] is not None else "N/A"
        print(f"{row['cities']:>4}  {row['mutation']:>8.2f}  "
              f"{row['best_length']:>10.2f}  {row['mean_length']:>9.2f}  "
              f"{std:>9}  {row['mean_seconds']:>11.4f}")
    for n in (10, 30):
        rows = [row for row in summaries if row["cities"] == n]
        best_mean = min(row["mean_length"] for row in rows)
        winners = [row for row in rows
                   if math.isclose(row["mean_length"], best_mean, rel_tol=1e-10)]
        probabilities = "、".join(f"{row['mutation']:.2f}" for row in winners)
        tied = "（并列）" if len(winners) > 1 else ""
        print(f"\n{n} 城市：本批种子中均值最低的变异概率为 "
              f"{probabilities}{tied}，均值 {best_mean:.2f}。")
    small, large = [next(row for row in summaries
                        if row["cities"] == n and row["mutation"] == 0.1)
                    for n in (10, 30)]
    print(f"10 城市精确最优值：{optimum:.4f}；默认参数的平均最优性差距为 "
          f"{small['mean_gap_to_optimum_percent']:.2f}%。")
    print(f"默认参数下，10/30 城市相对初始最优路径的平均改善分别为 "
          f"{small['mean_improvement_percent']:.2f}% / "
          f"{large['mean_improvement_percent']:.2f}%。")
    print(f"达到各自本次最终改善量 95% 的平均代数分别为 "
          f"{small['mean_generation_95pct_of_observed_gain']:.1f} / "
          f"{large['mean_generation_95pct_of_observed_gain']:.1f}。")
    print("变异增加搜索扰动，也可能破坏较好的排列；影响需结合均值和波动判断。")
    print("城市增多使排列搜索空间增大；不同规模不宜只比较绝对路径长度。")
    print("上述 95% 代数相对于各次观察到的改善量，并非达到真实最优值的时间。")
    print("30 城市仅报告搜索到的最好解，未证明最优；种子数量有限，结果不代表普遍排名。")


def parse_args():
    parser = argparse.ArgumentParser(description="遗传算法求解 TSP：变异概率和城市规模对比")
    parser.add_argument("--repeats", type=int, default=5, help="每种配置重复次数，默认 5")
    parser.add_argument("--seed", type=int, default=42, help="首个随机种子")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--crossover", type=float, default=0.9)
    parser.add_argument("--tournament", type=int, default=3)
    parser.add_argument("--elites", type=int, default=1)
    parser.add_argument("--distance", choices=("euclidean", "tsplib"), default="euclidean")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--no-plots", action="store_true", help="仅生成数值结果")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("重复次数至少为 1")
    config = Config(args.population, args.generations, args.crossover,
                    args.tournament, args.elites, args.distance)
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    if not args.no_plots:
        missing = [name for name in ("graph", "magick") if not shutil.which(name)]
        if missing:
            parser.error("绘图需要 GNU Plotutils 和 ImageMagick；缺少 "
                         + ", ".join(missing) + "。可用 --no-plots 只运行算法。")
    return args, config


def main():
    args, config = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    optimum = exact_length(CITIES[:10], config.distance)
    grouped, all_runs, summaries = {}, [], []
    for n in (10, 30):
        for mutation in MUTATION_RATES:
            runs = []
            for repeat in range(args.repeats):
                # 各变异概率共享种子组，同规模下初始种群完全相同。
                run = solve(n, mutation, args.seed + repeat, config)
                runs.append(run)
                print(f"n={n}, mutation={mutation:.2f}, seed={run.seed}: "
                      f"length={run.best_length:.2f}, time={run.seconds:.3f}s", flush=True)
            grouped[n, mutation] = runs
            all_runs.extend(runs)
            summaries.append(summarize(runs, optimum))

    payload = {
        "config": asdict(config), "seeds": list(range(args.seed, args.seed + args.repeats)),
        "mutation_rates": MUTATION_RATES, "coordinates": CITIES,
        "distance_definition": ("sum of unrounded Euclidean edge lengths"
                                if config.distance == "euclidean" else
                                "sum of TSPLIB EUC_2D rounded edge lengths"),
        "summary": summaries,
        "runs": [asdict(run) for run in all_runs],
    }
    (args.output / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "runs.csv", [
        {"cities": run.cities, "mutation": run.mutation, "seed": run.seed,
         "best_length": run.best_length, "seconds": run.seconds,
         "closed_route_1based": "-".join(str(i + 1) for i in run.route + [run.route[0]])}
        for run in all_runs])
    write_csv(args.output / "history.csv", [
        {"cities": run.cities, "mutation": run.mutation, "seed": run.seed,
         "generation": i, "best_length": best, "population_mean": average}
        for run in all_runs for i, (best, average)
        in enumerate(zip(run.best_history, run.mean_history))])
    if not args.no_plots:
        plot_results(args.output, grouped, summaries)
    print_analysis(summaries, optimum)
    print(f"\n结果已保存至：{args.output.resolve()}")


if __name__ == "__main__":
    main()
