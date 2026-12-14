# PSO 粒子群优化 Rastrigin 函数

实验比较固定惯性权重和线性递减惯性权重对粒子群收敛速度、最终误差和跨势阱能力的影响。任务说明同时提出二维问题和 10、20、30 维设置。实验用二维函数观察粒子位置与局部极小值附近的行为，用 10、20、30 维设置考察高维表现。四个维度均采用配对重复实验。

目标是在 $[-5.12,5.12]^n$ 上最小化 Rastrigin 函数

$$
f(x)=\sum_{j=1}^{n}\bigl[x_j^2-10\cos(2\pi x_j)+10\bigr].
$$

每个坐标的贡献可写成 $x_j^2+20\sin^2(\pi x_j)$。由各项非负可知，原点是唯一的全局最小点，理论最小值为 0。余弦项在各坐标方向产生多个局部极小值，使算法有可能在原点以外的势阱中停滞。代码用正弦平方形式计算目标值，避免在原点附近对接近 10 的数相减。

# 实验方法

## 粒子更新与边界处理

设第 $t$ 轮更新开始时，第 $i$ 个粒子在第 $j$ 个坐标上的位置和速度分别为 $x_{ij}^{t-1}$ 与 $v_{ij}^{t-1}$。$p_{ij}^{t-1}$ 是该粒子的历史最优位置分量，$g_j^{t-1}$ 是全群的历史最优位置分量。速度计算为

$$
\widetilde v_{ij}^{t}
=w_t v_{ij}^{t-1}
+2r_{1,ij}^{t}\bigl(p_{ij}^{t-1}-x_{ij}^{t-1}\bigr)
+2r_{2,ij}^{t}\bigl(g_j^{t-1}-x_{ij}^{t-1}\bigr).
$$

右侧三项分别保留上一轮速度、将粒子拉向个体历史最优位置、将粒子拉向群体历史最优位置。随机因子 $r_{1,ij}^{t}$ 和 $r_{2,ij}^{t}$ 在每一轮、每个粒子和每个坐标上从 $[0,1)$ 独立采样。记 $\operatorname{clip}(z,a,b)=\min(b,\max(a,z))$，速度上限设为搜索区间宽度的 $20\%$，即 $v_{\max}=2.048$。钳位后的速度 $u_{ij}^t$ 用于更新位置。

$$
\begin{aligned}
u_{ij}^t &= \operatorname{clip}(\widetilde v_{ij}^t,-v_{\max},v_{\max}),\\
y_{ij}^t &= x_{ij}^{t-1}+u_{ij}^t,\\
x_{ij}^t &= \operatorname{clip}(y_{ij}^t,-5.12,5.12).
\end{aligned}
$$

若 $y_{ij}^t$ 越界，则该轴的速度 $v_{ij}^t$ 清零，否则保留 $u_{ij}^t$。每轮 30 个粒子共享上一轮的历史全局最优。评估本轮所有粒子并更新各自的历史最优后，再选出下一轮使用的历史全局最优。

```mermaid
flowchart LR
    A["初始化位置和速度"] --> B["保留上一轮的全局最优"]
    B --> C["更新速度并钳位，更新位置并处理越界"]
    C --> D["评估目标值并更新个体最优"]
    D --> E["记录新的全局最优"]
    E -->|"继续迭代"| B
    E -->|"达到 100 轮"| F["汇总结果"]
```

## 配对设计与评价指标

两种策略都使用 30 个粒子、$c_1=c_2=2$ 和 100 轮更新。固定策略在全部轮次使用 $w_t=0.5$。递减策略在第 1 轮使用 0.9，在第 100 轮使用 0.4，中间按 $w_t=0.4+0.5(100-t)/99$ 取值。初始位置在定义域内均匀采样，初速度各分量在 $[-2.048,2.048]$ 内均匀采样。同一维度、同一种子下，两种策略共享初始位置、初速度和随机因子序列。每种维度使用种子 42 至 71，共运行 $4\times2\times30=240$ 次。每次运行包含初始化时的 30 次目标函数评估和更新时的 3000 次评估。记录从初始化的第 0 轮开始。

收敛速度用历史最优值随迭代次数的变化衡量，最终精度用第 100 轮历史最优值及其四分位数衡量。定义 $f\le10^{-3}$ 为达标，并记录首次达标轮次。

## 局部最优诊断

一维 Rastrigin 函数相邻极小值之间的局部极大值用于划分势阱。例如，原点所在的一维势阱边界约为 $\pm0.50255$。由于目标函数可分离，高维势阱由各维一维区间的笛卡尔积定义，其最小值为各坐标对应极小值之和。一维驻点由导数 $2x+20\pi\sin(2\pi x)$ 的零点确定，程序用二分法求解。

当历史全局最优点位于非原点势阱内，且目标值与该势阱最小值之差不超过 $10^{-2}$ 时，记录首次接近非全局局部极小值的轮次。若后来以更低的目标值更新了历史全局最优，且新点位于另一势阱，则记录这次脱离。这个判据跟踪历史最优点的变化。粒子群可以同时分布在多个势阱，历史最优点更换势阱只要求某个粒子发现更好的点。

# 实验结果与分析

## 二维粒子收敛过程

图 1 和图 2 展示同一种子 42 在第 0、20、100 轮的粒子位置。圆点表示当前粒子，菱形表示截至当轮找到的最佳位置。两种策略从相同位置出发，初始最优值约为 11.55。第 20 轮时，固定权重下的粒子更集中，最优值约为 0.03048。递减权重下仍有多颗粒子散布在原点周围的其他势阱，最优值约为 0.05560。第 100 轮时，两种策略的历史最优点均位于原点附近。

![图 1 固定权重下的二维粒子位置](output/swarm_fixed.png)

![图 2 递减权重下的二维粒子位置](output/swarm_linear.png)

二维的两种策略都在 30 次运行中全部达标。固定权重的首次达标轮次中位数为 27.5，四分位区间为 24.0–34.5。线性递减权重的中位数为 62.5，四分位区间为 57.0–70.0。逐个种子比较，固定权重在 28 对运行中更早达标，递减权重在其余 2 对更早达标。以递减权重的轮次减去同种子固定权重的轮次，配对差值的中位数为 36 轮。

## 终值精度与高维收敛

表 1 给出第 100 轮目标值的中位数和四分位区间。表中分数表示固定权重最终目标值严格小于同种子递减权重的次数。

| 维度 | 固定权重终值中位数（Q1–Q3） | 递减权重终值中位数（Q1–Q3） | 固定权重配对占优 |
| ---: | ---: | ---: | ---: |
| 2 | $8.23\times10^{-15}$（$1.04\times10^{-15}$–$2.24\times10^{-13}$） | $2.24\times10^{-9}$（$8.93\times10^{-10}$–$1.14\times10^{-8}$） | 30/30 |
| 10 | 11.20（8.33–14.55） | 13.41（10.43–18.98） | 20/30 |
| 20 | 40.08（33.58–50.15） | 62.86（55.73–82.66） | 28/30 |
| 30 | 88.00（75.43–110.28） | 145.69（132.26–162.67） | 27/30 |

图 3 的实线为各轮历史最优值的中位数，阴影为四分位区间。第 50 轮，固定权重在 10、20、30 维的中位数分别为 19.82、78.42 和 163.39，低于递减权重的 40.28、131.89 和 241.51。进入第 80 至第 100 轮后，递减权重在三个维度的中位数分别下降约 45.6%、35.6% 和 23.6%，此时其惯性权重约从 0.50 降至 0.40。固定权重在相同区间的降幅分别约为 14.2%、17.6% 和 19.3%。递减权重在后期缩小了差距，终值中位数仍高于固定权重。10 维递减权重的最佳单次结果为 3.87，固定权重的最佳单次结果为 4.37，说明单次最优与典型表现可以给出不同的排序。三种高维设置下，两种权重均为 0/30 达标。

![图 3 三种高维设置下的收敛曲线](output/convergence.png)

较大的惯性权重保留更多上一轮速度，因此递减策略前期更容易维持较大的位移。较小的惯性权重更快削弱已有速度，使粒子更早围绕已发现的低值区域搜索。两种权重共享速度上限，实际位移也受到认知项、社会项以及边界处理的影响。本实验的 100 轮预算内，固定权重较早取得了中位数优势。

## 脱离局部最优的观测

表 2 按组统计满足局部诊断判据的运行次数。每组包含 30 次运行。脱离次数以曾经接近非全局局部极小值的次数为观察基数，进入原点势阱则按整个组统计。

| 维度 | 权重 | 接近非全局局部极小值 | 随后脱离 | 曾进入原点势阱 |
| ---: | :--- | ---: | ---: | ---: |
| 2 | 固定 | 7 | 7 | 30 |
| 2 | 递减 | 2 | 2 | 30 |
| 10 | 固定 | 3 | 0 | 0 |
| 10 | 递减 | 0 | 0 | 0 |
| 20 | 固定 | 0 | 0 | 0 |
| 20 | 递减 | 0 | 0 | 0 |
| 30 | 固定 | 0 | 0 | 0 |
| 30 | 递减 | 0 | 0 | 0 |

两种权重在二维共记录了 9 次接近非全局局部极小值的运行，这些运行随后都出现了历史最优点跨势阱的现象。以固定权重的种子 44 为例，第 17 轮的历史最优点约为 $(0.00369,-0.99060)$，目标值约为 1.00142，对应的局部极小点约为 $(0,-0.99496)$。历史最优值到第 20 轮仍为 1.00142，第 21 轮改进至 0.70658，历史最优点进入原点势阱，第 35 轮达标。递减权重的种子 51 在第 52 轮接近同一个局部极小点，第 58 轮的历史最优点进入原点势阱，第 83 轮达标。

只要群体中仍有粒子在历史最优点所在势阱之外搜索，便可能发现目标值更低的点。这类改进会把社会项的吸引目标移到新的势阱。高维实验中历史最优值也持续改善，但各坐标始终未能同时进入原点所属区间。10 维固定权重组有 3 次满足接近判据，直到第 100 轮均未记录脱离。其余高维组在该判据下没有可用于估计脱离比例的案例。基于这些少量观测，可以确认两种策略在二维均能脱离局部势阱，并把高维结果限定在本实验的参数和计算预算内。

# 结论

在 30 个配对种子、30 个粒子和 100 轮更新预算下，固定权重在四个维度均取得更低的终值中位数，并在二维的 28 对运行中更早达到目标精度。线性递减策略在高维搜索的最后 20 轮缩小了终值差距。两种策略都在二维记录到脱离非全局局部极小值附近势阱的实例，在 10、20、30 维设置下均未达到目标精度。

# 实验方法代码

## 粒子群优化

粒子更新使用上一轮的群体历史最优位置，整轮评估结束后再更新群体历史最优值。

~~~python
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
~~~

## 势阱诊断

在由一维局部极大点划分的势阱上，诊断函数记录进入原点势阱、接近非全局局部极小值和脱离相应势阱的轮次。势阱最小值使用上一节的单坐标目标函数计算。

~~~python
from bisect import bisect_right
from math import fsum, pi, sin

LOCAL_TOLERANCE = 1e-2


def stationary_point(left, right, *, minimum):
    # 在已知包含一个驻点的区间内对一维导数进行二分。
    for _ in range(50):
        middle = (left + right) / 2
        derivative = 2 * middle + 20 * pi * sin(2 * pi * middle)
        if (derivative > 0) == minimum:
            right = middle
        else:
            left = middle
    return (left + right) / 2


def basin_diagnostics(result, boundaries, well_minima):
    origin_step = local_step = escape_step = None
    for step, (point, value) in enumerate(zip(result.best_points, result.history)):
        basin = tuple(bisect_right(boundaries, x) - 5 for x in point)
        if not any(basin) and origin_step is None:
            origin_step = step
        if local_step is None and any(basin):
            local_minimum = fsum(well_minima[abs(well)] for well in basin)
            if value - local_minimum <= LOCAL_TOLERANCE:
                local_step, local_basin = step, basin
        if local_step is not None and escape_step is None and basin != local_basin:
            escape_step = step
    return origin_step, local_step, escape_step


positive_maxima = [stationary_point(k + 0.5, k + 0.75, minimum=False) for k in range(5)]
boundaries = [-x for x in reversed(positive_maxima)] + positive_maxima
well_minima = [0.0] + [rastrigin_term(stationary_point(k - 0.25, k, minimum=True))
                       for k in range(1, 6)]
~~~
