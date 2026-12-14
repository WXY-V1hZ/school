from dataclasses import dataclass
from math import fsum, pi, sin
from random import Random

BOUND = 5.12
VELOCITY_LIMIT = 0.2 * (2 * BOUND)
PARTICLES = 30
STEPS = 100
C1 = C2 = 2.0
WEIGHTS = {
    "fixed": (0.5,) * STEPS,
    "linear": tuple(0.4 + 0.5 * (STEPS - step) / (STEPS - 1)
                    for step in range(1, STEPS + 1)),
}


@dataclass
class Result:
    seed: int
    history: list[float]
    best_points: list[tuple[float, ...]]
    snapshots: dict[int, tuple[tuple[float, ...], ...]]


def rastrigin_term(x):
    # 三角恒等式避免目标值接近零时发生相消。
    return x * x + 20 * sin(pi * x) ** 2


def rastrigin(point):
    return fsum(map(rastrigin_term, point))


def run_pso(dimension, seed, inertia, snapshot_steps=()):
    rng = Random(seed)
    positions = [[rng.uniform(-BOUND, BOUND) for _ in range(dimension)]
                 for _ in range(PARTICLES)]
    velocities = [[rng.uniform(-VELOCITY_LIMIT, VELOCITY_LIMIT)
                   for _ in range(dimension)] for _ in range(PARTICLES)]
    personal_points = [tuple(point) for point in positions]
    personal_values = [rastrigin(point) for point in positions]
    best_index = min(range(PARTICLES), key=personal_values.__getitem__)
    result = Result(seed, [personal_values[best_index]], [personal_points[best_index]], {})
    if 0 in snapshot_steps:
        result.snapshots[0] = tuple(personal_points)

    for step, weight in enumerate(inertia, 1):
        # 同一轮的全部粒子使用上一轮的全局最优位置。
        global_point = personal_points[best_index]
        for index, (point, velocity) in enumerate(zip(positions, velocities)):
            personal_point = personal_points[index]
            for axis, x in enumerate(point):
                updated_velocity = (weight * velocity[axis]
                                    + C1 * rng.random() * (personal_point[axis] - x)
                                    + C2 * rng.random() * (global_point[axis] - x))
                v = min(VELOCITY_LIMIT, max(-VELOCITY_LIMIT, updated_velocity))
                next_x = x + v
                point[axis] = min(BOUND, max(-BOUND, next_x))
                # 越界时将对应坐标投影到边界，并清零该轴速度。
                velocity[axis] = v if point[axis] == next_x else 0.0

            value = rastrigin(point)
            if value < personal_values[index]:
                personal_values[index] = value
                personal_points[index] = tuple(point)

        best_index = min(range(PARTICLES), key=personal_values.__getitem__)
        result.history.append(personal_values[best_index])
        result.best_points.append(personal_points[best_index])
        if step in snapshot_steps:
            result.snapshots[step] = tuple(tuple(point) for point in positions)

    return result
