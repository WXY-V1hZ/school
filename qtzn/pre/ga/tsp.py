import json
from collections import Counter
from collections.abc import Sequence
from math import dist, fsum
from pathlib import Path
from random import Random

from .core import Operators

Tour = tuple[int, ...]


def known_optimum(path: Path) -> int | None:
    data = Path(__file__).resolve().parents[1] / "data"
    reference = data / path.name
    if not reference.is_file() or reference.read_bytes() != path.read_bytes():
        return None
    return json.loads((data / "optimal.json").read_text()).get(path.stem)


class TSP:
    def __init__(self, points: Sequence[tuple[float, float]], *, rounded: bool = False) -> None:
        if len(points) < 3:
            raise ValueError("need at least three cities")
        self.cities = range(len(points))

        def distance(a, b):
            length = dist(a, b)
            return int(length + 0.5) if rounded else length

        self.distances = [[distance(a, b) for b in points] for a in points]

    @classmethod
    def from_tsplib(cls, path: Path) -> "TSP":
        lines = iter(path.read_text().splitlines())
        header = {}
        for line in lines:
            if line.strip() == "NODE_COORD_SECTION":
                break
            key, _, value = line.partition(":")
            header[key.strip()] = value.strip()
        if header.get("TYPE") != "TSP" or header.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
            raise ValueError("仅支持 TYPE=TSP 且 EDGE_WEIGHT_TYPE=EUC_2D 的实例")

        n = int(header.get("DIMENSION", "0"))
        points = {}
        for line in lines:
            if not line.strip():
                continue
            if line.strip() == "EOF":
                break
            node, x, y = line.split()
            index = int(node)
            if index in points:
                raise ValueError(f"重复的城市编号 {index}")
            points[index] = float(x), float(y)

        if sorted(points) != list(range(1, n + 1)):
            raise ValueError("城市编号应覆盖 1 到 DIMENSION")
        return cls([points[i] for i in sorted(points)], rounded=True)

    def sample(self, rng: Random) -> Tour:
        return tuple(rng.sample(self.cities, len(self.cities)))

    def evaluate(self, individual: Tour) -> float:
        if sorted(individual) != list(self.cities):
            raise ValueError("tour must visit each city exactly once")

        return fsum(self.distances[individual[i - 1]][city]
                   for i, city in enumerate(individual))

    def diversity(self, population: Sequence[Tour]) -> float:
        counts = Counter(
            (a, b) if a < b else (b, a)
            for tour in population
            for a, b in zip(tour, tour[1:] + tour[:1])
        )
        n = len(population)

        shared = sum(k * (k - 1) for k in counts.values())
        return 1 - shared / (n * (n - 1) * len(self.cities))


def order_crossover(a: Tour, b: Tour, rng: Random) -> Tour:
    start, end = sorted(rng.sample(range(len(a)), 2))
    stop = end + 1
    segment = a[start:stop]
    used = set(segment)

    rest = tuple(x for x in b[stop:] + b[:stop] if x not in used)

    split = len(a) - stop
    return rest[split:] + segment + rest[:split]


def invert(tour: Tour, rng: Random) -> Tour:
    start, end = sorted(rng.sample(range(len(tour)), 2))
    stop = end + 1
    return tour[:start] + tour[start:stop][::-1] + tour[stop:]


baseline = Operators(order_crossover, invert)
