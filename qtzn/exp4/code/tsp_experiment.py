import csv
from dataclasses import dataclass
from math import dist, fsum
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from plots import plot_results

CITIES = (
    (565, 575), (25, 185), (345, 750), (945, 685), (845, 655),
    (880, 660), (25, 230), (525, 1000), (580, 1175), (650, 1130),
    (1605, 620), (1220, 580), (1465, 200), (1530, 5), (845, 680),
    (725, 370), (145, 665), (415, 635), (510, 875), (560, 365),
    (300, 465), (520, 585), (480, 415), (835, 625), (975, 580),
    (1215, 245), (1320, 315), (1250, 400), (660, 180), (410, 250),
)
DISTANCES = tuple(tuple(dist(a, b) for b in CITIES) for a in CITIES)
CITY_IDS = tuple(range(len(CITIES)))
BATCH_SIZE = 30
ROUNDS = 100
SEEDS = range(42, 52)
EVAPORATION = 0.1
DEPOSIT = 1.0
OUTPUT = Path(__file__).resolve().parents[1] / "output"


@dataclass
class Result:
    seed: int
    route: list[int]
    history: list[float]
    seconds: float

    @property
    def length(self):
        return self.history[-1]


def route_length(route):
    return fsum(DISTANCES[route[i - 1]][city] for i, city in enumerate(route))


def run_aco(seed, alpha, beta):
    started = perf_counter()
    rng = Random(seed)
    pheromone = [[1.0] * len(CITIES) for _ in CITY_IDS]
    heuristic = [[distance ** -beta if distance else 0.0 for distance in row]
                 for row in DISTANCES]
    history = []
    best_length = float("inf")
    best_route = []

    for _ in range(ROUNDS):
        # 本轮所有蚂蚁使用相同的信息素快照。
        weights = [[tau ** alpha * eta for tau, eta in zip(tau_row, eta_row)]
                   for tau_row, eta_row in zip(pheromone, heuristic)]
        tours = []
        for _ in range(BATCH_SIZE):
            unvisited = list(CITY_IDS)
            route = [unvisited.pop(rng.randrange(len(unvisited)))]
            while unvisited:
                edge_weights = weights[route[-1]]
                next_city = rng.choices(unvisited, [edge_weights[j] for j in unvisited])[0]
                unvisited.remove(next_city)
                route.append(next_city)
            length = route_length(route)
            tours.append((length, route))
            if length < best_length:
                best_length, best_route = length, route

        for row in pheromone:
            for j in CITY_IDS:
                row[j] *= 1 - EVAPORATION
        # 回程边和其他边一样参与沉积，双向边使用相同的信息素增量。
        for length, route in tours:
            delta = DEPOSIT / length
            for i, end in enumerate(route):
                start = route[i - 1]
                pheromone[start][end] += delta
                pheromone[end][start] += delta
        history.append(best_length)

    return Result(seed, best_route, history, perf_counter() - started)


def order_crossover(first, second, rng):
    left, right = sorted(rng.sample(CITY_IDS, 2))
    right += 1
    segment = first[left:right]
    kept = set(segment)
    remainder = [city for city in second[right:] + second[:right] if city not in kept]
    cut = len(CITIES) - right
    return remainder[cut:] + segment + remainder[:cut]


def run_ga(seed):
    started = perf_counter()
    rng = Random(seed)
    routes = [rng.sample(CITY_IDS, len(CITIES)) for _ in range(BATCH_SIZE)]
    population = [(route_length(route), route) for route in routes]
    best_length, best_route = min(population)
    history = [best_length]

    for _ in range(1, ROUNDS):
        offspring = []
        for _ in range(BATCH_SIZE):
            first = min(rng.sample(population, 3))[1]
            second = min(rng.sample(population, 3))[1]
            child = order_crossover(first, second, rng) if rng.random() < 0.9 else first.copy()
            if rng.random() < 0.2:
                left, right = sorted(rng.sample(CITY_IDS, 2))
                child[left:right + 1] = reversed(child[left:right + 1])
            offspring.append((route_length(child), child))

        generation_length, generation_route = min(offspring)
        if generation_length < best_length:
            best_length, best_route = generation_length, generation_route
        elif generation_length > best_length:
            # 直接复用精英已计算的长度，保持每轮 30 次路径评估。
            worst = max(range(BATCH_SIZE), key=offspring.__getitem__)
            offspring[worst] = (best_length, best_route)
        history.append(best_length)
        population = offspring

    return Result(seed, best_route, history, perf_counter() - started)


def largest_two_opt_gain(route):
    # 只诊断最终回路，2-opt 不参与搜索或修改实验结果。
    best_gain = 0.0
    for i in range(len(route) - 2):
        a, b = route[i], route[i + 1]
        for j in range(i + 2, len(route)):
            if i == 0 and j == len(route) - 1:
                continue
            c, d = route[j], route[(j + 1) % len(route)]
            gain = DISTANCES[a][b] + DISTANCES[c][d] - DISTANCES[a][c] - DISTANCES[b][d]
            best_gain = max(best_gain, gain)
    return best_gain


def first_hit(history, target):
    return next((i for i, length in enumerate(history, 1) if length <= target + 1e-9), None)


def write_results(groups, target):
    with (OUTPUT / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "seed", "length", "first_final_round", "target_round",
                         "seconds", "max_2opt_gain", "closed_route"])
        for method, results in groups.items():
            for result in results:
                route = result.route + result.route[:1]
                writer.writerow([method, result.seed, f"{result.length:.9f}",
                                 first_hit(result.history, result.length), first_hit(result.history, target),
                                 f"{result.seconds:.6f}", f"{largest_two_opt_gain(result.route):.9f}",
                                 " ".join(str(city + 1) for city in route)])

    with (OUTPUT / "convergence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "seed", "round", "evaluations", "best_so_far"])
        for method, results in groups.items():
            for result in results:
                for round_number, length in enumerate(result.history, 1):
                    writer.writerow([method, result.seed, round_number, round_number * BATCH_SIZE,
                                     f"{length:.9f}"])


def main():
    groups = {
        "ACO (1, 5)": [run_aco(seed, alpha=1, beta=5) for seed in SEEDS],
        "ACO (5, 1)": [run_aco(seed, alpha=5, beta=1) for seed in SEEDS],
        "GA": [run_ga(seed) for seed in SEEDS],
    }
    reference = min(result.length for results in groups.values() for result in results)
    target = 1.05 * reference
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_results(groups, target)
    plots = plot_results(OUTPUT, CITIES, groups, target, BATCH_SIZE)

    print(f"Best observed length: {reference:.2f}; shared target (+5%): {target:.2f}")
    for method, results in groups.items():
        champion = min(results, key=lambda result: result.length)
        lengths = [result.length for result in results]
        hits = sum(first_hit(result.history, target) is not None for result in results)
        route = " -> ".join(str(city + 1) for city in champion.route + champion.route[:1])
        print(f"{method}: best={champion.length:.2f}, mean={mean(lengths):.2f}, "
              f"sample SD={stdev(lengths):.2f}, hits={hits}/{len(results)}, seed={champion.seed}")
        print(f"  {route}")
    print("Output files:", ", ".join(["runs.csv", "convergence.csv", *plots]))


if __name__ == "__main__":
    main()
