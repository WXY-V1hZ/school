# 粒子群算法与网格搜索在鸢尾花分类中的支持向量机调参效果比较

## 实验概述

本实验以鸢尾花分类为任务，比较粒子群算法（PSO）与网格搜索选择支持向量机（SVM）超参数的效果。在相同参数范围、数据划分和评估次数下，分别考察两种方法能达到的最高验证准确率、所选模型在独立测试集上的表现，以及达到最高分和完成全部搜索所需的成本。

## 实验方法

### 数据划分与适应度

鸢尾花数据集包含三个类别的 150 个样本，每个样本由花萼和花瓣的长度、宽度四个特征描述。按类别分层，以 7∶3 的比例划分出 105 个训练样本和 45 个测试样本。训练集内部采用分层五折交叉验证，每折用 84 个样本拟合模型，用 21 个样本验证。两种方法共用相同的五折划分。每折仅用该折训练部分估计特征均值和标准差，避免验证数据参与标准化参数估计。

支持向量机采用径向基函数核

$$
K(x,x')=\exp\left(-\gamma\lVert x-x'\rVert_2^2\right).
$$

惩罚参数 $C$ 控制对违反分类间隔的惩罚强度，$\gamma$ 越大，单个样本的核函数值随距离衰减越快。将两者联合优化，以五折中所有验证样本的正确分类比例作为适应度

$$
F(C,\gamma)=\frac{1}{105}\sum_{k=1}^{5}\sum_{i\in V_k}
\mathbf{1}\left[\hat{y}_{i}^{(-k)}(C,\gamma)=y_i\right].
$$

其中 $V_k$ 为第 $k$ 折验证集，$\hat{y}_{i}^{(-k)}$ 为其余四折训练出的模型对样本 $i$ 的预测。由于各折样本数相同，该指标等于五折准确率的算术平均值。选参结束后，用全部训练样本重新拟合标准化器和模型，在独立测试集上计算准确率。

### 搜索空间与粒子更新

两种方法均在 $C\in[0.1,100]$、$\gamma\in[0.01,10]$ 内搜索。两个参数各跨三个数量级，因此将粒子位置表示为 $x_i=(\log_{10}C_i,\log_{10}\gamma_i)$，搜索区域为 $D=[-1,2]\times[-2,1]$。初始位置在 $D$ 内均匀随机采样，初始速度为零。数据划分、交叉验证和粒子初始化均使用随机种子 42。

每轮评估后，粒子保留自身历史最佳位置 $p_i$，群体从各粒子的历史最佳位置中选取适应度最高的位置 $g$。速度和位置按下式更新

$$
v_i^{t+1}=0.7v_i^t+1.5r_{1,i}^t\odot(p_i^t-x_i^t)
+1.5r_{2,i}^t\odot(g^t-x_i^t),
$$

$$
x_i^{t+1}=\operatorname{clip}_{D}(x_i^t+v_i^{t+1}).
$$

随机向量 $r_{1,i}^t$ 和 $r_{2,i}^t$ 的各分量独立服从 $[0,1)$ 上的均匀分布，$\odot$ 表示逐元素相乘。超出边界的位置按维度截断。每轮评估 20 个粒子，共 50 轮，含初始种群评估和后续 49 次位置更新。

网格搜索对 $C$ 和 $\gamma$ 分别取 25 个和 40 个对数等距值，按 $C$ 从小到大的顺序逐行遍历，每个 $C$ 下依次检验全部 $\gamma$。两种方法各执行 1,000 次候选评估，对应 5,000 次交叉验证模型拟合。PSO 重复访问同一位置也计入评估次数。

### 指标计算与核心实现

设第 $j$ 次评估所得适应度为 $F_j$，前 $n$ 次评估的历史最高分为 $B_n$，首次达到本次搜索最高分的评估序号为 $n^*$。两者定义为

$$
B_n=\max_{1\le j\le n}F_j,\qquad
n^*=\min\{j:F_j=B_{1000}\}.
$$

并列最高分时选择最早出现的参数。计时范围覆盖候选生成、交叉验证训练与预测、搜索状态更新，不含数据预处理、最终重训和测试。以下代码保留了适应度计算、两种搜索策略及指标统计逻辑。

```python
from itertools import product
from time import perf_counter

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
LOW, HIGH = np.array([-1., -2.]), np.array([2., 1.])


def prepare(x, y, train, valid):
    # 每折只用训练部分拟合标准化器
    scaler = StandardScaler().fit(x[train])
    return scaler.transform(x[train]), y[train], scaler.transform(x[valid]), y[valid]


def accuracy(params, folds):
    c, gamma = params
    correct = total = 0
    for x, y, xv, yv in folds:
        model = SVC(kernel="rbf", C=c, gamma=gamma).fit(x, y)
        correct += np.count_nonzero(model.predict(xv) == yv)
        total += len(yv)
    return correct / total


def pso(evaluate):
    # 两个参数均跨越三个数量级，在对数空间更新位置
    rng = np.random.default_rng(SEED)
    pos = rng.uniform(LOW, HIGH, (20, 2))
    velocity = np.zeros_like(pos)
    best = pos.copy()
    scores = np.full(len(pos), -np.inf)
    for step in range(50):
        current = np.array([evaluate(pair) for pair in 10**pos])
        improved = current > scores
        scores[improved] = current[improved]
        best[improved] = pos[improved]
        if step == 49:
            break
        leader = best[scores.argmax()]
        velocity = (0.7 * velocity
                    + 1.5 * rng.random(pos.shape) * (best - pos)
                    + 1.5 * rng.random(pos.shape) * (leader - pos))
        pos = np.clip(pos + velocity, LOW, HIGH)


def grid(evaluate):
    for pair in product(np.geomspace(0.1, 100, 25), np.geomspace(0.01, 10, 40)):
        evaluate(pair)


def main():
    x, y = load_iris(return_X_y=True)
    train, test = train_test_split(np.arange(len(y)), test_size=0.3,
                                   random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = [prepare(x, y, train[a], train[b]) for a, b in cv.split(x[train], y[train])]
    winners = {}
    for name, search in [("PSO", pso), ("Grid", grid)]:
        trials = []

        def evaluate(pair):
            score = accuracy(pair, folds)
            trials.append((score, pair))
            return score

        start = perf_counter()
        search(evaluate)
        elapsed = perf_counter() - start
        history = [score for score, _ in trials]
        # 并列时保留首次达到最高分的组合
        index = int(np.argmax(history))
        score, winners[name] = trials[index]
        c, gamma = winners[name]
        print(f"{name}: C={c:.8g}, gamma={gamma:.8g}, CV={score:.2%}, "
              f"time={elapsed:.3f}s, first best={index+1}/{len(history)}")

    held_out = [prepare(x, y, train, test)]
    for name, pair in winners.items():
        test_score = accuracy(pair, held_out)
        print(f"{name} test accuracy: {test_score:.2%}")
```

## 实验结果与分析

### 最优参数与分类表现

| 搜索方法 | 所选 $C$ | 所选 $\gamma$ | 最高验证准确率 | 测试准确率 | 首次达到最高分的评估序号 | 完整搜索耗时 |
|---|---:|---:|---:|---:|---:|---:|
| PSO | 2.139157 | 0.048053 | 98.10% | 91.11% | 8 | 3.585 秒 |
| 网格搜索 | 0.421697 | 0.242446 | 98.10% | 91.11% | 219 | 4.088 秒 |

![图 1 两种方法的验证准确率、测试准确率、搜索耗时与首次达到最高分的评估序号](output/comparison.png)

两组参数在交叉验证中均正确分类 103 个样本，在独立测试中均正确分类 41 个样本。PSO 所选的 $C$ 约为网格搜索的 5.07 倍，$\gamma$ 约为后者的五分之一。两组差异明显的参数取得相同分数，说明仅凭准确率无法确定唯一最优参数。相同的正确分类数也无法说明两个模型错分了相同的样本。

测试准确率比最高验证准确率低约 6.98 个百分点。验证分数用于从大量候选中选优，测试分数则来自独立样本。测试集只有 45 个样本，每多错分一个样本，准确率就下降约 2.22 个百分点，因此该差距需要结合样本量和选参过程理解。

### 首次达到最高分与完整搜索耗时

![图 2 两种搜索方法的历史最高验证准确率随候选评估次数的变化](output/search.png)

PSO 在第 8 次评估时达到 98.10%，此时初始种群尚未评估完毕，粒子也尚未更新位置。网格搜索的历史最高分呈阶梯式上升，到第 219 次评估时追平 PSO。此后两条曲线重合，表示两者均未找到更高分的组合。曲线记录的是历史最高分，平台期内各次评估的实际得分仍可变化。

PSO 提前 211 次评估遇到最高分组合。该差异与初始采样和网格遍历顺序有关，无法单独归因于粒子之间的信息共享。由于最高分在搜索结束后才能确定，实验未据此提前停止，两种方法实际执行的模型拟合次数相同。

图 1 所示运行中，PSO 完成全部搜索少用 0.503 秒，相对网格搜索缩短约 12.30%。在相同配置的另一次运行中，PSO 与网格搜索分别耗时 4.312 秒和 3.982 秒，耗时排序发生反转。因此，首次达到最高分较早并不意味着完整搜索的耗时具有稳定优势。

### 参数分布与搜索策略

![图 3 对数坐标下的粒子群采样分布与规则网格分布](output/parameter_space.png)

图 3 中，网格搜索在对数坐标下形成规则点阵，各区域的采样密度相同。PSO 的候选点主要聚集在 $C$ 为 1 至 10、$\gamma$ 为 0.01 至 0.1 的区域，部分点落在 $\gamma$ 下界附近。位置截断允许越界粒子落到边界，多个候选点也可能相互覆盖。

PSO 的优势在于能根据已有评分动态调整采样位置，在连续空间中细查表现较好的区域，无需预先固定网格间距。网格搜索则保留了对整个区域的均匀覆盖。结合图 2 可见，PSO 的集中搜索没有进一步提高初始种群获得的最高分。本实验观察到了两种方法在评估分配上的差异，未观察到局部加密带来的准确率增益。

## 结论

在鸢尾花数据集的固定划分和每种方法 1,000 次候选评估的条件下，PSO 与网格搜索均取得 98.10% 的最高验证准确率和 91.11% 的测试准确率。PSO 在初始种群中即找到本次最高分组合，后续搜索集中于较小核参数的区域。网格搜索经过更多次评估达到同一分数。两种方法的完整搜索耗时排序随运行变化，现有结果支持 PSO 在采样位置调整上的灵活性，尚不足以认定其在该任务上具有稳定的速度或分类性能优势。
