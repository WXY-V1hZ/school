# 禁忌长度与特赦准则对 0-1 背包求解的影响

## 实验概述

本实验用禁忌搜索求解容量为 30 的十物品背包问题，考察禁忌表长度如何影响搜索覆盖范围和找到全局最优解的概率。实验以单位重量价值贪婪算法为对照，用穷举确定最优值，并在相同随机序列下分别开启和关闭特赦准则，检验特赦是否改变了搜索路径。

## 实验方法

### 问题建模与对照算法

物品编号从 0 开始。令 $x_i\in\{0,1\}$ 表示是否选择物品 $i$，$w_i$ 和 $v_i$ 分别表示其重量和价值。可行解的总重量不能超过容量，目标是在所有可行解中最大化总价值。

$$
\max_x f(x)=\sum_{i=0}^{9}v_i x_i,\qquad
\sum_{i=0}^{9}w_i x_i\leq 30.
$$

| 物品编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 重量 | 5 | 6 | 7 | 4 | 3 | 8 | 2 | 9 | 10 | 1 |
| 价值 | 10 | 15 | 20 | 8 | 5 | 25 | 3 | 30 | 35 | 1 |

贪婪算法按 $v_i/w_i$ 降序考察物品，遇到无法装入的物品便跳过，继续检查剩余物品。穷举法检查全部 $2^{10}=1024$ 个选择向量，取满足容量限制的最大价值作为评估基准。禁忌搜索从空背包出发，不使用穷举结果引导移动或提前终止。

### 邻域、禁忌表与特赦

每轮从十个物品编号中独立、有放回地抽取 20 次，每次均从同一当前解出发，翻转一个物品的选择状态。单比特翻转只有十种不同结果，因此 20 表示抽样次数。重复候选按首次出现的顺序合并，再剔除超重解。

禁忌表 $T_t$ 按先进先出顺序保存最近 $L$ 个完整状态，包含当前状态。令 $B_t$ 表示截至第 $t$ 轮的历史最高价值，$N_t$ 表示本轮抽得的可行邻居。开启特赦时，允许选择的候选集合为

$$
A_t=\{y\in N_t:y\notin T_t\ \lor\ f(y)>B_t\}.
$$

关闭特赦时仅保留表外候选。算法选择允许集合中价值最高的解，即使该解使当前价值下降。价值相同时选择最先抽到的候选。集合为空时原地等待一轮，仍将当前状态写入队列。每轮结束后单独保存历史最优解，保证后续下降不会丢失已获得的最好结果。

### 比较设计与指标

基准禁忌长度为 5，对照长度为 3 和 10。各长度使用相同的 100 个随机种子（0 至 99），每次运行 100 轮。每轮固定抽取 20 个编号，保证同一种子下不同配置使用相同的物品翻转序列。每个长度与种子的组合均额外关闭特赦运行一次，逐轮比较当前状态与历史最高价值。

设第 $s$ 次运行在第 $t$ 轮结束时的历史最高价值为 $B_{s,t}$，穷举最优值为 $f^*$。最终平均价值与截至第 $t$ 轮的累计命中率分别为

$$
\overline{B}=\frac{1}{100}\sum_{s=0}^{99}B_{s,100},\qquad
P_t=\frac{1}{100}\sum_{s=0}^{99}\mathbf{1}[B_{s,t}=f^*].
$$

覆盖范围用含初始解在内的 101 个状态中不同状态的数量衡量。首次命中轮次只对成功运行取平均，未命中的运行不参与该均值。

### 核心算法与统计实现

整数的第 $i$ 位编码物品 $i$ 的选择状态，异或运算实现单次翻转。预先计算各状态的重量与价值后，搜索和对照算法使用相同的评价函数。

```python
from collections import deque
from random import Random
from statistics import mean

W = [5, 6, 7, 4, 3, 8, 2, 9, 10, 1]
V = [10, 15, 20, 8, 5, 25, 3, 30, 35, 1]
CAP = 30
LENGTHS = (3, 5, 10)
SEEDS = range(100)


def items(x):
    return [i for i in range(len(W)) if x & (1 << i)]


# 状态的第 i 位表示是否装入物品 i
states = range(1 << len(W))
weight = [sum(W[i] for i in items(x)) for x in states]
value = [sum(V[i] for i in items(x)) for x in states]


def greedy():
    x = 0
    for i in sorted(range(len(W)), key=lambda i: -V[i] / W[i]):
        if weight[x] + W[i] <= CAP:
            x |= 1 << i
    return x


def search(length, seed, aspiration=True):
    rng = Random(seed)
    x = best = 0
    recent = deque([x], maxlen=length)
    path, curve = [x], [0]
    hits = 0
    for _ in range(100):
        # 有放回地抽取 20 次，按抽样顺序去重
        neighbors = dict.fromkeys(x ^ (1 << rng.randrange(len(W))) for _ in range(20))
        allowed = []
        for y in neighbors:
            if weight[y] > CAP:
                continue
            if y in recent:
                if not aspiration or value[y] <= value[best]:
                    continue
                hits += 1
            allowed.append(y)
        # 允许下降，无可用候选时原地等待一轮
        x = max(allowed, key=value.__getitem__, default=x)
        recent.append(x)
        if value[x] > value[best]:
            best = x
        path.append(x)
        curve.append(value[best])
    return best, path, curve, hits


def experiment():
    exact = max((x for x in states if weight[x] <= CAP), key=value.__getitem__)
    target = value[exact]
    for name, x in [('Exact', exact), ('Greedy', greedy())]:
        print(name, items(x), weight[x], value[x])
    runs = {}
    for length in LENGTHS:
        group = runs[length] = [search(length, seed) for seed in SEEDS]
        for seed, run in enumerate(group):
            assert run == search(length, seed, False)
        scores = [value[r[0]] for r in group]
        times = [r[2].index(target) for r in group if target in r[2]]
        print('tenure, min, mean, max, successes, mean first hit, aspirations') 
        print(length, min(scores), mean(scores), max(scores), len(times),
              mean(times) if times else None, sum(r[3] for r in group))
        x, path, curve, _ = group[0]
        print('seed 0', items(x), weight[x], value[x], curve.index(value[x]),
              [value[y] for y in path[:21]])
    return runs, target


runs, target = experiment()
for length, group in runs.items():
    rates = [sum(r[2][t] == target for r in group) / len(group) for t in range(101)]
    coverage = mean(len(set(r[1])) for r in group)
    print(length, rates[-1], coverage)
```

## 实验结果与分析

### 贪婪解与全局最优解

穷举得到的最优物品组合为 $\{4,5,7,8\}$，总重量为 $3+8+9+10=30$，总价值为 $5+25+30+35=95$。贪婪算法依次装入物品 8、7、5，获得价值 90，剩余容量为 3。跳过重量超过剩余容量的物品后，物品 4 恰好填满背包，使价值达到 95。

基准禁忌长度为 5、种子为 0 时，搜索在第 4 轮也得到这一组合。贪婪算法在本实例中已达到全局最优，禁忌搜索没有提高最优价值。比较不同禁忌长度时，重复运行中命中最优值的频率比单次最高分更能区分结果。

### 禁忌长度与搜索覆盖范围

| 禁忌长度 | 最低历史最优值 | 平均历史最优值 | 最高历史最优值 | 最优命中率 | 平均不同状态数 | 成功运行平均首次命中轮次 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 90 | 94.74 | 95 | 87% | 42.83 | 6.11 |
| 5 | 93 | 94.84 | 95 | 90% | 49.88 | 9.33 |
| 10 | 93 | 94.91 | 95 | 95% | 61.95 | 10.72 |

![图 1 不同禁忌长度下全局最优解的累计命中率](output/success.png)

图 1 中，三组均有 77 次运行在第 4 轮达到最优值。到第 10 轮，长度 3、5、10 的累计命中率分别为 81%、77%、78%。长度 3 在这一阶段略占优势，但到第 50 轮，长度 10 已达到 90%，另外两组均为 86%。第 100 轮时，长度 10 比长度 3 多命中 8 次，平均历史最优值提高 0.17。

较长的禁忌表延后了旧状态重新成为候选的时间。长度从 3 增至 10 时，每次运行平均多访问 19.12 个不同状态，说明在相同轮数内减少了重复访问。三组早期命中率相近，长度 10 的额外成功主要来自后续搜索。这也解释了其成功运行的平均首次命中轮次较高。该均值包含更多较晚命中的样本，不能单独据此判断搜索效率。

### 局部最优与特赦准则

![图 2 禁忌长度为 5 且随机种子为 1 时的当前价值与历史最高价值](output/trajectory.png)

图 2 展示第 4 至 34 轮的一段搜索轨迹。第 5 轮选择了物品 $\{5,6,7,8,9\}$，重量为 30，价值为 94。此时增加任何物品都会超重，移除任何物品都会降低价值，因此该解是单比特翻转邻域下的严格局部最优解。

第 6 轮移除物品 6，价值降至 91。立即重新加入物品 6 会返回刚访问过的状态，受到禁忌表限制。第 7 轮又移除物品 5，当前价值降至 66，历史最高价值仍为 94。第 23 轮搜索再次到达价值 94 的原组合，此时它已退出禁忌表。随后依次移除物品 9 和 6，释放出 3 个单位的容量，第 26 轮加入物品 4，以价值 5 替换价值合计为 4 的两件物品，达到全局最优值 95。

特赦准则允许严格刷新历史记录的候选绕过禁忌限制。本实验的禁忌表只记录已经访问的完整解，且每个解的价值固定。对表内任意候选 $y$，必有

$$
y\in T_t\ \Longrightarrow\ f(y)\leq\max_{0\leq k\leq t}f(x_k)=B_t.
$$

因此，表内解无法满足严格特赦条件。三种长度共 300 组配对实验中，特赦触发次数均为零，开关特赦所得的状态序列与历史最高价值序列逐轮一致。图 2 中的脱离过程依靠允许价值暂时下降和限制立即回退完成。第 26 轮的新最优解此前从未访问，无需特赦即可入选。

## 结论

在本背包实例中，贪婪算法和三种禁忌长度的搜索均能找到总重量 30、价值 95 的全局最优解。固定 100 轮时，禁忌长度 10 的平均历史最优值为 94.91，最优命中率为 95%，在所测三组中最高。长度增加带来的主要变化是搜索覆盖范围扩大和后期命中次数增加。完整解禁忌与固定价值共同决定了严格特赦条件无法成立，配对实验也未观察到特赦对搜索路径的影响。
