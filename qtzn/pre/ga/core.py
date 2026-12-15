from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from random import Random
from statistics import fmean
from typing import Annotated, Generic, Literal, Protocol, TypeVar

from pydantic import Field
from pydantic.dataclasses import dataclass as validated_dataclass

T = TypeVar("T")


class Problem(Protocol[T]):
    def sample(self, rng: Random) -> T: ...
    def evaluate(self, individual: T) -> float: ...
    def diversity(self, population: Sequence[T]) -> float: ...


@dataclass(frozen=True)
class Operators(Generic[T]):
    crossover: Callable[[T, T, Random], T]
    mutate: Callable[[T, Random], T]


Strategy = Literal["explore", "exploit", "maintain"]
Rate = Annotated[float, Field(strict=True, ge=0, le=1)]


@validated_dataclass(frozen=True)
class Action:
    crossover_rate: Rate
    mutation_rate: Rate
    reason: Annotated[str, Field(strict=True)] = ""
    strategy: Strategy | None = None


@dataclass(frozen=True)
class State:
    generation: int
    remaining: int
    best: float
    mean: float
    diversity: float
    stagnation: int
    fitness_cv: float | None = None
    improvements: int = 0


@dataclass(frozen=True)
class Step(Generic[T]):
    state: State
    solution: T
    decision: Action | None


def run(
    problem: Problem[T],
    operators: Operators[T],
    controller: Callable[[State], Action],
    *,
    size: int = 16,
    generations: int = 9599,
    seed: int = 0,
    interval: int = 480,
) -> Iterator[Step[T]]:
    if interval < 1:
        raise ValueError("interval must be positive")
    if size < 2 or generations < 0:
        raise ValueError("need size >= 2 and generations >= 0")

    rng = Random(seed)
    population = [problem.sample(rng) for _ in range(size)]
    scores = [problem.evaluate(x) for x in population]
    best = min(scores)
    last_improvement = improvements = 0

    def select() -> T:
        contestants = rng.sample(range(size), 2)
        return population[min(contestants, key=scores.__getitem__)]

    for generation in range(generations + 1):
        elite = min(range(size), key=scores.__getitem__)
        if scores[elite] < best:
            best = scores[elite]
            last_improvement = generation
            improvements += 1

        mean = fmean(scores)
        variance = fmean((x - mean) ** 2 for x in scores)
        state = State(
            generation, generations - generation, best, mean,
            problem.diversity(population), generation - last_improvement,
            variance ** 0.5 / abs(mean) if mean else None, improvements,
        )

        decision = None
        if state.remaining and generation % interval == 0:
            action = decision = controller(state)
        yield Step(state, population[elite], decision)
        if not state.remaining:
            return

        children = [population[elite]]
        for _ in range(size - 1):
            child = select()
            if rng.random() < action.crossover_rate:
                child = operators.crossover(child, select(), rng)
            if rng.random() < action.mutation_rate:
                child = operators.mutate(child, rng)
            children.append(child)

        population = children

        scores = [best] + [problem.evaluate(x) for x in children[1:]]
