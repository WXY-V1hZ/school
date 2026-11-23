## 遗传算法求解旅行商问题实验报告

### 实验概述与问题建模

#### 实验目的与数据

本实验采用遗传算法求解旅行商问题，考察城市索引排列编码、锦标赛选择、部分映射交叉和交换变异在闭合路径优化中的作用。在种群大小与迭代预算固定的条件下，通过改变变异概率比较解的质量与收敛过程，并通过城市规模对比分析搜索难度与运行开销的变化。

实验坐标采用题目给出的 berlin52 前 30 个城市，30 城市问题使用全部给定坐标，10 城市问题使用相同顺序中的前 10 个坐标。城市位置保持不变，实验不生成随机坐标。计算内部使用从 0 开始的城市索引，结果中的城市编号统一转换为从 1 开始。对于任意两个城市，其距离定义为

$$
d_{ij}=\sqrt{(x_i-x_j)^2+(y_i-y_j)^2}.
$$

本次结果均采用未取整的欧氏距离，路径长度以坐标单位计，不赋予额外的物理单位。实现中虽然提供逐边取整的可选模式，但该模式未用于本次实验，报告中的数值不混用两种距离定义。

设一条路径的排列编码为 $\pi=(\pi_0,\pi_1,\ldots,\pi_{n-1})$，其中每座城市恰好出现一次，目标函数为

$$
\min_{\pi}L(\pi)
=\sum_{i=0}^{n-1}d_{\pi_i,\pi_{(i+1)\bmod n}}.
$$

该定义包含从末尾城市返回起点的边。由于距离对称，循环平移和逆序表示可以对应同一条无向闭合路线；报告中的路线统一以城市 1 为起点，这种循环平移不改变实际路线及长度。

#### 实验设计与运行条件

实验采用 $n\in\{10,30\}$ 与 $p_m\in\{0.05,0.10,0.20\}$ 的组合，共形成 6 组配置。每组使用随机种子 42、43、44、45、46 重复运行 5 次，共完成 30 次求解。所有配置均设置种群大小为 100、交叉概率为 0.9、迭代次数为 200，锦标赛大小为 3，每代直接保留 1 个精英个体。题设中的基准变异概率为 0.1，其余两种概率用于参数对比。

同一城市规模下，不同变异概率使用相同的种子组，因此相同种子对应相同初始种群。变异分支会改变后续随机数的消耗过程，后续交叉与选择的随机序列不保证同步。该设计控制了初始条件，并通过多次重复观察结果波动，而非把单次运行当作稳定结论。

实验使用 Python 标准库完成求解与统计。单次计时范围限定于距离矩阵构建、种群初始化、200 代进化及结果路线整理，10 城市的精确参照求解单独进行。

### 实验实现与方法

#### 数据表示与实验配置

排列编码直接以城市索引组成染色体，编码中不存在额外的坐标复制或连续变量转换。每个初始个体由无放回抽样产生，因此满足城市不重复、无遗漏的可行性约束。配置对象保存共同参数，运行对象保存最终路线、历史最优长度、种群平均长度和耗时。所用城市坐标、共同参数与运行记录结构如下。

```python
import math
import random
import statistics
import time
from dataclasses import dataclass


CITIES = (
    (565, 575), (25, 185), (345, 750), (945, 685), (845, 655),
    (880, 660), (25, 230), (525, 1000), (580, 1175), (650, 1130),
    (1605, 620), (1220, 580), (1465, 200), (1530, 5), (845, 680),
    (725, 370), (145, 665), (415, 635), (510, 875), (560, 365),
    (300, 465), (520, 585), (480, 415), (835, 625), (975, 580),
    (1215, 245), (1320, 315), (1250, 400), (660, 180), (410, 250),
)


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
```

#### 距离矩阵与闭合路径评价

坐标确定后，程序预先计算两两距离矩阵，使每次路径评价只进行矩阵查找和累加。对长度为 $n$ 的排列，评价复杂度为 $O(n)$。代码中的 `route[i - 1]` 在 $i=0$ 时指向排列末项，因而自然包含闭合边。长度越小代表个体越优，锦标赛直接比较路径长度，不另外构造倒数适应度。

```python
def distance_matrix(points, mode="euclidean"):
    # 默认采用连续欧氏距离；可选 TSPLIB EUC_2D 的逐边四舍五入距离。
    matrix = [[math.dist(a, b) for b in points] for a in points]
    if mode == "tsplib":
        matrix = [[float(math.floor(d + 0.5)) for d in row] for row in matrix]
    return matrix


def tour_length(route, distances):
    # 最后一条边回到起点，计算完整闭合路径。
    return sum(distances[route[i - 1]][route[i]] for i in range(len(route)))
```

#### 部分映射交叉与交换变异

部分映射交叉（PMX）从两个不同边界确定非空半开区间，将第一个父代在该区间内的基因复制到子代，并在区间外以第二个父代为基础填充。区间外出现重复基因时，沿两段基因之间的映射链替换，直至找到不与保留片段冲突的城市。交换两个父代的角色可得到另一个子代。该过程既保留所选片段，又保证交叉结果仍是合法排列。

交换变异以个体为单位触发。对每个非精英子代，以概率 $p_m$ 随机选择两个不同位置并交换其中的城市，而非对每个基因分别使用该概率。交换操作不改变城市集合，因此不需要额外修复。两种遗传算子的完整实现如下。

```python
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
```

#### 锦标赛选择、精英保留与进化循环

每次锦标赛从当前种群中无放回抽取 3 个候选个体，选择路径长度最小者作为父代；两次父代选择独立进行，因此同一个体可以重复参与繁殖。每代将最优个体复制到下一代，再通过选择、交叉和变异生成其余 99 个个体。交叉未触发时复制父代，避免子代变异反向修改原种群。

精英个体不参与交叉和变异，保证每次运行的历史最优长度随代数增加单调不升。程序记录初始种群作为第 0 代，随后记录 200 次更新，因此每条收敛轨迹包含 201 个观测值。主循环和结果整理的完整实现如下。

```python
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
```

```mermaid
flowchart TD
    A[固定城市规模、变异概率与随机种子] --> B[计算距离矩阵并随机初始化100条路径]
    B --> C[评价初始种群并记录第0代]
    C --> D{是否完成200代更新}
    D -->|否| E[复制1个最优个体到新种群]
    E --> F[锦标赛选择两个父代]
    F --> G[以0.9概率执行PMX交叉，否则复制父代]
    G --> H[对子代按个体概率执行交换变异]
    H --> I{新种群是否达到100个个体}
    I -->|否| F
    I -->|是| J[替换种群并记录最优长度和平均长度]
    J --> D
    D -->|是| K[整理闭合路线并记录耗时]
```

#### 10 城市问题的精确最优参照

为区分“本次找到的最好解”与“已知最优解”，实验对 10 城市实例额外使用 Held–Karp 动态规划计算精确最优值。令 $D(S,j)$ 表示从城市 0 出发，恰好访问集合 $S$ 中的非起点城市并在 $j$ 结束的最短长度，其递推关系为

$$
D(S,j)=
\begin{cases}
d_{0j}, & S=\{j\},\\
\min\limits_{k\in S\setminus\{j\}}
\left[D(S\setminus\{j\},k)+d_{kj}\right], & |S|>1.
\end{cases}
$$

在全部非起点城市均被访问后，再加上返回城市 0 的距离，即得到闭合路径的精确最优长度。该计算使用与遗传算法相同的距离定义，且不参与遗传算法的种群初始化或适应度修正。30 城市实验没有执行精确求解，因此其结果只称为搜索到的最好解。

```python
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
```

#### 多次运行统计与收敛指标

记第 $r$ 次运行在第 $t$ 代的历史最优长度为 $B_{r,t}$，其中 $t=0,\ldots,200$。对同一配置的 5 次运行，实验统计最终长度的最小值、均值、样本标准差及最大值。均值与样本标准差分别定义为

$$
\overline L=\frac{1}{R}\sum_{r=1}^{R}B_{r,200},\qquad
s_L=\sqrt{\frac{1}{R-1}\sum_{r=1}^{R}
\left(B_{r,200}-\overline L\right)^2},\qquad R=5.
$$

为减弱城市规模和初始路径长度不同对图形比较的影响，归一化收敛曲线采用每次运行相对于自身初始最优长度的比值，再对运行取平均，即

$$
\overline q_t=\frac{1}{R}\sum_{r=1}^{R}\frac{B_{r,t}}{B_{r,0}}.
$$

相应的平均改善率为 $100(1-\overline q_{200})\%$。该指标按每次运行分别计算后平均，并非用最终长度均值直接除以初始长度均值。报告还使用达到“本次最终改善量的 95%”所需代数描述收敛过程，其定义为

$$
t_{95,r}=\min\left\{t:
B_{r,t}\le B_{r,200}+0.05\left(B_{r,0}-B_{r,200}\right)
\right\}.
$$

该阈值由各次运行实际取得的终值决定，只反映本次观察到的改善过程，不能解释为达到真实最优解 95% 质量的时间。对于 10 城市问题，另由精确参照计算最终解相对于真实最优值的百分比差距。全部统计量的实现如下。

```python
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
```

### 实验结果与分析

#### 总体求解结果与闭合路线

表 1 汇总 6 组配置各 5 次运行的最终路径长度，所有数值按两位小数展示。表中的“最短”与“最长”分别指同组 5 次运行的最小值与最大值，“均值”和“标准差”反映不同随机种子下的整体结果，而非单个种群内部的分布。

表 1：不同城市规模与变异概率的最终路径长度统计。

| 城市数 | 变异概率 | 最短长度 | 平均长度 | 样本标准差 | 最长长度 |
| ------ | -------- | -------- | -------- | ---------- | -------- |
| 10     | 0.05     | 2826.50  | 2826.50  | 0.00       | 2826.50  |
| 10     | 0.10     | 2826.50  | 2826.50  | 0.00       | 2826.50  |
| 10     | 0.20     | 2826.50  | 2826.50  | 0.00       | 2826.50  |
| 30     | 0.05     | 7367.69  | 7817.97  | 544.15     | 8578.50  |
| 30     | 0.10     | 6553.06  | 7065.82  | 379.11     | 7445.50  |
| 30     | 0.20     | 6631.55  | 7206.08  | 570.56     | 7860.97  |

10 城市的精确最优长度为 2826.4984，三种变异概率下的 15 次运行全部达到该值。原始统计中约 $10^{-13}$ 量级的标准差来自等价路径求和时的浮点舍入，不代表可观测的求解质量差异。在基准变异概率 0.1 下，一条最优闭合路线的城市编号顺序为

$$
1\to2\to7\to3\to8\to9\to10\to4\to6\to5\to1.
$$

![10 城市基准配置的最优闭合路线](output/best_route_10.png)

30 城市的全批最好长度为 6553.0561，出现在变异概率 0.1、随机种子 44 的运行中。该配置的 5 次运行均值为 7065.8237，说明最好一次结果明显优于本组平均水平，不能用 6553.0561 代替典型运行质量。该次运行的闭合访问顺序为

$$
\begin{aligned}
1&\to22\to18\to3\to19\to8\to10\to9\to17\to21\to7\\
 &\to2\to30\to23\to20\to29\to16\to24\to5\to25\to12\\
 &\to28\to26\to27\to13\to14\to11\to4\to6\to15\to1.
\end{aligned}
$$

![30 城市基准配置搜索到的最好闭合路线](output/best_route_30.png)

#### 变异概率对搜索过程和最终质量的影响

30 城市三种变异概率在第 0 代的平均最优长度均为 15197.25，说明各组共享初始种群的控制实际成立。第 50 代时，变异概率 0.05、0.1、0.2 的平均最优长度分别为 8829.18、8231.35、7810.41；第 100 代时分别为 8280.76、7504.98、7347.91。这些观测表明，0.2 在上述中前期检查点取得了更低的平均路径长度。

![30 城市不同变异概率的平均最优收敛曲线](output/mutation_convergence_30.png)

以相同的平均路径长度阈值 8000 比较，0.05、0.1、0.2 三条平均曲线分别在第 181、64、41 代首次达到阈值。该结果支持 0.2 在本批实验中更快达到这一中间质量水平，但不能据此认定其终值最好。到第 150 代，0.1 的平均长度已降至 7186.08，低于 0.2 的 7233.48；到第 200 代，二者分别为 7065.82 和 7206.08，最终排序与第 50 代时不同。

0.1 的最终均值比 0.05 低 9.62%，比 0.2 低 1.95%，其最短长度 6553.06 也低于另外两组。0.1 的样本标准差为 379.11，低于 0.05 的 544.15 和 0.2 的 570.56；相应变异系数约为 5.37%、6.96% 和 7.92%。因此，0.1 在本批样本中同时取得了更低的平均长度和更小的跨种子相对波动。

![30 城市不同变异概率的最终长度统计](output/mutation_lengths_30.png)

从遗传操作的机制看，较低交换概率减少了对子代排列的扰动，也降低了借助变异离开当前排列结构的机会；较高概率增加随机交换机会，同时可能打断已经形成的较短子路径。本批数据与这种搜索扰动和结构保持之间的权衡相符，但实验没有直接统计种群多样性或子路径存留率，不能把这一解释作为已测得的中间机制。可以由结果直接支持的结论是，在相同初始条件和预算下，0.1 的终值统计优于 0.05 与 0.2，且 0.2 达到中间阈值的速度更快。

10 城市的情况与 30 城市不同。三种变异概率均在前期收敛至相同精确最优值，最终长度统计完全一致。因此，仅依据 200 代后的路径长度，不能为三种变异概率建立严格优劣排序。

![10 城市不同变异概率的平均最优收敛曲线](output/mutation_convergence_10.png)

对逐次历史记录检查首次达到精确最优值的代数，在种子 42、43、44、45、46 的固定顺序下，0.05 对应 20、13、28、9、21 代，0.1 对应 17、14、19、8、21 代，0.2 对应 13、13、11、12、12 代。三组平均首次达到代数分别为 18.2、15.8、12.2。由此可见，0.2 在这组 10 城市实例中平均更早达到最优值，但并未带来更短的最终路径。

![10 城市不同变异概率的最终长度统计](output/mutation_lengths_10.png)

#### 城市规模对收敛、运行开销与求解质量的影响

规模对比固定变异概率为 0.1，其余参数保持一致。10 城市初始种群的平均最优长度为 3515.82，第 20 代已降至 2829.19，最晚一条运行轨迹在第 21 代达到精确最优值，此后历史最优曲线保持不变。种群平均长度在搜索后期仍高于最优长度，最终跨运行平均为 2928.75，说明保留最优个体并不等同于整个种群全部变成最优路线。

![10 城市基准配置的最优与种群平均长度](output/baseline_convergence_10.png)

30 城市基准配置的平均最优长度从初始的 15197.25 降至第 50 代的 8231.35，再降至第 100 代的 7504.98 和第 200 代的 7065.82。中后期仍存在较小幅度的改进，优化过程比 10 城市持续更久。其最终种群平均长度为 7233.44，仍高于平均历史最优长度，种群平均曲线的局部波动与交换变异持续引入不同子代相一致。

![30 城市基准配置的最优与种群平均长度](output/baseline_convergence_30.png)

10 城市的平均改善率为 19.19%，30 城市为 53.41%，对应的归一化终值约为 0.8081 和 0.4659。30 城市更大的相对下降说明随机初始化路径保留了更多可被压缩的冗余，不意味着其结果离真实最优值更近。10 城市已由精确参照确认最优，30 城市则缺少对应的最优性差距证据。

![两种城市规模的归一化收敛曲线](output/city_scale_convergence.png)

达到各次最终改善量 95% 的平均代数在 10 城市中为 11.6，在 30 城市中为 106.6。该差异描述了 30 城市在给定预算内更长的改善过程，但两个阈值对应各自不同的起点和终点，不能作为跨实例精度相同的停止标准。10 城市直接达到精确最优值的平均代数为 15.8，也说明“达到最终改善量的 95%”与“达到最优值”是两个不同的观测指标。

10 城市的平均求解耗时为 0.09190 秒，30 城市为 0.12455 秒，后者约为前者的 1.36 倍。两种规模均执行相同代数和种群规模，主要计算流程相同；30 城市每条路径更长，距离矩阵和遗传操作也处理更多城市，因此本次观测中耗时增加。由于绝对耗时较短且包含 Python 控制流程等共同开销，单凭两个规模点不能据此拟合可靠的渐近复杂度或断言运行时间严格按城市数成比例增长。

![两种城市规模的平均求解耗时](output/city_scale_runtime.png)

固定起点并将逆向等价的闭合路径合并后，对称 TSP 的不同路线数量为 $(n-1)!/2$。10 城市对应 181440 条，30 城市约为 $4.42\times10^{30}$ 条，后者约为前者的 $2.44\times10^{25}$ 倍。该搜索空间差异解释了为什么城市数只增加 3 倍，却显著增加了在固定进化预算下识别全局最优解的难度；它描述的是候选路线数量，而非本程序实际枚举的路线数量或实测耗时倍率。

#### 结论的适用范围

统计结论的范围限定于给定坐标、参数预算与种子组。每组只有 5 次运行，均值、标准差和相对差值在此用于描述样本，未执行显著性检验。30 城市的三个变异概率均存在跨种子波动，报告中“0.1 表现最好”特指本批终值均值与最好长度的比较，不代表对任意实例或任意种子的普遍最优参数。10 城市的最优性结论则由独立动态规划参照支持，证据强度高于单纯观察曲线进入平台期。

### 结论

本实验实现了基于城市排列编码的遗传算法，并通过锦标赛选择、PMX 交叉、个体级交换变异和单精英保留完成 10 城市与 30 城市的闭合路径优化。在种群大小为 100、交叉概率为 0.9、迭代 200 代的共同条件下，三种变异概率各完成 5 次重复运行，结果记录包含完整路线、逐代收敛轨迹和运行统计。

10 城市的 15 次求解全部达到精确最优长度 2826.4984，三种变异概率的最终质量一致，其中 0.2 在本批样本中平均首次达到最优值的代数最少，为 12.2 代。30 城市中，0.2 更早达到平均长度 8000 的中间阈值，0.1 则取得最低最终均值 7065.8237、最低样本标准差 379.1133，以及全批最好路径长度 6553.0561。变异概率对收敛速度和终值的影响并不完全一致，参数判断需要同时检查收敛历史与重复运行统计。

固定基准变异概率 0.1 时，城市数从 10 增至 30，平均求解耗时由 0.09190 秒增至 0.12455 秒，达到各自最终改善量 95% 的平均代数由 11.6 增至 106.6。30 城市相对初始路径具有更大的改善幅度，但其全局最优性尚未得到证明；本次实验能够确认的是给定预算内的优化效果、不同参数的样本表现，以及城市规模增加后更持久的搜索过程。
