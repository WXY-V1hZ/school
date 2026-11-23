# 遗传算法基线沿用实验 1 的选择、交叉、变异和精英保留实现。

import numpy as np

from ackley import LOWER, UPPER, ackley


def rank_fitness(f):
    # 按目标值排名转换为适应度：最优个体适应度最大
    order = np.argsort(f)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(f.size, 0, -1)
    return ranks.astype(float)


def roulette_select(fitness, rng):
    # 轮盘赌选择：fitness 越大被选中的概率越高
    shifted = fitness - fitness.min() + 1e-12
    probs = shifted / shifted.sum()
    return rng.choice(fitness.size, size=fitness.size, p=probs)


class BinaryGA:
    """二进制编码遗传算法：单点交叉 + 位翻转变异 + 精英保留。"""

    def __init__(self, n, pop_size=100, pc=0.9, pm=0.03, gens=500,
                 bits=20, seed=None, lower=LOWER, upper=UPPER):
        self.n = n
        self.pop_size = pop_size
        self.pc = pc
        self.pm = pm
        self.gens = gens
        self.bits = bits
        self.lower = lower
        self.upper = upper
        self.chrom_len = n * bits
        self.rng = np.random.default_rng(seed)
        self.pop = self.rng.integers(0, 2, size=(pop_size, self.chrom_len),
                                     dtype=np.int8)

    def decode(self, pop):
        # 二进制串 -> 每个变量对应的实数值
        bits = pop.reshape(-1, self.n, self.bits)
        weights = 2.0 ** np.arange(self.bits - 1, -1, -1)
        ints = bits.astype(float) @ weights
        scale = (self.upper - self.lower) / (2 ** self.bits - 1)
        return self.lower + ints * scale

    def run(self):
        rng = self.rng
        pop = self.pop
        x = self.decode(pop)
        f = ackley(x)
        history = np.empty(self.gens + 1)
        best_i = int(np.argmin(f))
        best_f = float(f[best_i])
        best_x = x[best_i].copy()
        history[0] = best_f

        for gen in range(1, self.gens + 1):
            elite = pop[best_i].copy()

            fitness = rank_fitness(f)
            parents = pop[roulette_select(fitness, rng)]
            children = parents.copy()

            # 单点交叉（成对进行）
            n_pairs = self.pop_size // 2
            if n_pairs > 0:
                do_cross = rng.random(n_pairs) < self.pc
                cuts = rng.integers(1, self.chrom_len, size=n_pairs)
                tail = np.arange(self.chrom_len)[None, :] >= cuts[:, None]
                a = parents[0:2 * n_pairs:2]
                b = parents[1:2 * n_pairs:2]
                new_a = np.where(tail, b, a)
                new_b = np.where(tail, a, b)
                children[0:2 * n_pairs:2] = np.where(do_cross[:, None], new_a, a)
                children[1:2 * n_pairs:2] = np.where(do_cross[:, None], new_b, b)

            # 位翻转变异：每个变量以 pm 概率翻转其中一位
            gene_mask = rng.random((self.pop_size, self.n)) < self.pm
            bit_pos = rng.integers(0, self.bits, size=(self.pop_size, self.n))
            rows, cols = np.nonzero(gene_mask)
            flat = rows * self.chrom_len + cols * self.bits + bit_pos[rows, cols]
            children.reshape(-1)[flat] ^= 1

            children[0] = elite

            pop = children
            x = self.decode(pop)
            f = ackley(x)
            best_i = int(np.argmin(f))
            if f[best_i] < best_f:
                best_f = float(f[best_i])
                best_x = x[best_i].copy()
            history[gen] = best_f

        return {"history": history, "best_f": best_f, "best_x": best_x,
                "evals": (self.gens + 1) * self.pop_size}


class RealGA:
    """实数编码遗传算法：SBX 交叉 + 高斯变异 + 精英保留。"""

    def __init__(self, n, pop_size=100, pc=0.9, pm=0.03, gens=500,
                 seed=None, eta_c=15.0, sigma0=5.0, sigma_min=1e-3,
                 lower=LOWER, upper=UPPER):
        self.n = n
        self.pop_size = pop_size
        self.pc = pc
        self.pm = pm
        self.gens = gens
        self.eta_c = eta_c
        self.sigma0 = sigma0
        self.sigma_min = sigma_min
        self.lower = lower
        self.upper = upper
        self.rng = np.random.default_rng(seed)
        self.pop = self.rng.uniform(lower, upper, size=(pop_size, n))

    def run(self):
        rng = self.rng
        pop = self.pop
        f = ackley(pop)
        history = np.empty(self.gens + 1)
        best_i = int(np.argmin(f))
        best_f = float(f[best_i])
        best_x = pop[best_i].copy()
        history[0] = best_f

        for gen in range(1, self.gens + 1):
            elite = pop[best_i].copy()

            fitness = rank_fitness(f)
            parents = pop[roulette_select(fitness, rng)]
            children = parents.copy()

            # SBX 交叉
            n_pairs = self.pop_size // 2
            if n_pairs > 0:
                do_cross = rng.random(n_pairs) < self.pc
                a = parents[0:2 * n_pairs:2]
                b = parents[1:2 * n_pairs:2]
                u = rng.random((n_pairs, self.n))
                beta = np.where(
                    u <= 0.5,
                    (2.0 * u) ** (1.0 / (self.eta_c + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.eta_c + 1.0)),
                )
                c1 = 0.5 * ((1.0 + beta) * a + (1.0 - beta) * b)
                c2 = 0.5 * ((1.0 - beta) * a + (1.0 + beta) * b)
                new_c1 = np.clip(c1, self.lower, self.upper)
                new_c2 = np.clip(c2, self.lower, self.upper)
                children[0:2 * n_pairs:2] = np.where(do_cross[:, None], new_c1, a)
                children[1:2 * n_pairs:2] = np.where(do_cross[:, None], new_c2, b)

            # 高斯变异，标准差随代数线性衰减
            sigma = self.sigma0 * (1.0 - gen / self.gens) + self.sigma_min
            gene_mask = rng.random((self.pop_size, self.n)) < self.pm
            children += gene_mask * rng.normal(0.0, sigma,
                                               size=(self.pop_size, self.n))
            np.clip(children, self.lower, self.upper, out=children)

            children[0] = elite

            pop = children
            f = ackley(pop)
            best_i = int(np.argmin(f))
            if f[best_i] < best_f:
                best_f = float(f[best_i])
                best_x = pop[best_i].copy()
            history[gen] = best_f

        return {"history": history, "best_f": best_f, "best_x": best_x,
                "evals": (self.gens + 1) * self.pop_size}
