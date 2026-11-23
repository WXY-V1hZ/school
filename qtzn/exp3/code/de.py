import numpy as np

from ackley import LOWER, UPPER, ackley


def donor_indices(rng, pop_size):
    if pop_size < 4:
        raise ValueError("DE/rand/1 至少需要 4 个种群个体")

    # 拒绝含目标索引或重复索引的三元组，仅重抽无效行。
    targets = np.arange(pop_size)[:, None]
    donors = rng.integers(pop_size, size=(pop_size, 3))
    while True:
        r1, r2, r3 = donors.T
        invalid = (
            np.any(donors == targets, axis=1)
            | (r1 == r2) | (r1 == r3) | (r2 == r3)
        )
        if not np.any(invalid):
            return donors
        donors[invalid] = rng.integers(pop_size, size=(invalid.sum(), 3))


def run_de(n, seed, *, pop_size=100, generations=200, scale=0.5, cr=0.9):
    rng = np.random.default_rng(seed)
    population = rng.uniform(LOWER, UPPER, size=(pop_size, n))
    fitness = ackley(population)
    history = np.empty(generations + 1)
    history[0] = fitness.min()
    targets = np.arange(pop_size)

    for generation in range(1, generations + 1):
        # DE/rand/1 变异，每个目标从同一代种群选取三个供体。
        r1, r2, r3 = donor_indices(rng, pop_size).T
        mutants = population[r1] + scale * (population[r2] - population[r3])

        # 二项式交叉，每个试验个体至少有一维来自变异向量。
        from_mutant = rng.random((pop_size, n)) < cr
        from_mutant[targets, rng.integers(n, size=pop_size)] = True
        trials = np.where(from_mutant, mutants, population)
        np.clip(trials, LOWER, UPPER, out=trials)

        # 一对一贪婪选择，完成整代试验向量后再更新种群。
        trial_fitness = ackley(trials)
        accepted = trial_fitness <= fitness
        population[accepted] = trials[accepted]
        fitness[accepted] = trial_fitness[accepted]
        history[generation] = fitness.min()

    best_index = fitness.argmin()
    return {
        "history": history,
        "best_f": float(fitness[best_index]),
        "best_x": population[best_index].copy(),
        "evals": (generations + 1) * pop_size,
    }
