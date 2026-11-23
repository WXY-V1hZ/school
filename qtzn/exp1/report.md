## 1 实验概述

本实验以 Ackley 函数为优化对象，实现二进制编码与实数编码两类遗传算法，考察编码方式、种群规模、交叉概率、变异概率和迭代次数对优化结果的影响，并将遗传算法与梯度下降法进行对比。Ackley 函数是连续优化中常用的多峰测试函数，其定义为

$$
f(\mathbf{x}) = -20\exp\left(-0.2\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2}\right) - \exp\left(\frac{1}{n}\sum_{i=1}^{n}\cos(2\pi x_i)\right) + 20 + e
$$

其中 $n$ 为变量维数，定义域为 $x_i \in [-32, 32]$，全局最小值为 $f(\mathbf{0}) = 0$。函数在原点附近存在一个狭窄的全局最优盆地，外围分布着大量局部极小点，并且远离原点的大片区域接近平坦，因此既能检验算法的全局搜索能力，也能暴露局部搜索方法对初始化的依赖。实验取 $n = 10, 30, 50$，对应任务要求的三组维数。

实验在 Python 3.12 环境中完成，数值计算使用 NumPy 2.5.4，绘图使用 Matplotlib 3.11.2，依赖由 uv 管理。所有随机实验统一使用种子 0 至 4，每组配置重复 5 次，统计均值、标准差、中位数、最小值和最大值。默认配置下遗传算法每次运行评估 $(500+1)\times 100 = 50100$ 次目标函数；梯度下降在每个维数下共评估约 $5.01\times 10^4$ 次，由 5 个起点分摊，每个起点迭代 10020 次。两种梯度下降初始化方式分别为全定义域均匀分布 $U(-32, 32)$ 和原点附近均匀分布 $U(-0.5, 0.5)$。

## 2 实验方法

### 2.1 目标函数与解析梯度

目标函数的实现采用 NumPy 向量化写法，既支持单个解向量，也支持形状为 $(N, n)$ 的整个种群。令

$$
r = \sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2}, \qquad c = \frac{1}{n}\sum_{i=1}^{n}\cos(2\pi x_i)
$$

则 Ackley 函数对第 $i$ 个变量的偏导数为

$$
\frac{\partial f}{\partial x_i} = \frac{4x_i e^{-0.2r}}{nr} + \frac{2\pi}{n}e^{c}\sin(2\pi x_i)
$$

当 $r = 0$ 时第一项无定义，此时将其置零。该解析梯度在 `ackley_grad` 中实现，用于梯度下降基线，避免有限差分带来的额外函数评估和数值误差。

### 2.2 编码方式

#### 2.2.1 二进制编码

二进制编码将每个变量表示为 20 位无符号整数，因此 $n$ 维问题的染色体长度为 $20n$。解码时先把每个变量对应的 20 位串转换为整数，再线性映射到 $[-32, 32]$：

$$
x_i = -32 + \frac{64}{2^{20}-1}\sum_{k=0}^{19} b_{i,k}2^{19-k}
$$

其中 $b_{i,k}$ 表示第 $i$ 个变量的第 $k$ 位。该编码的分辨率为

$$
\Delta = \frac{64}{2^{20}-1} \approx 6.10\times 10^{-5}
$$

对于 $n = 50$，单条染色体包含 1000 位，搜索空间规模远大于实数编码，但交叉和变异都以位为单位进行，能够产生跨越较大范围的跳变。

#### 2.2.2 实数编码

实数编码直接把解向量 $\mathbf{x} \in \mathbb{R}^n$ 作为染色体，初始化时每个分量独立服从 $U(-32, 32)$。与二进制编码相比，实数编码没有解码误差，交叉和变异直接在连续空间中操作，能够产生任意精度的解，但在高维情况下更容易受到算子尺度和局部极小的影响。

### 2.3 遗传算子

#### 2.3.1 选择算子

两种编码均采用轮盘赌选择。直接以目标函数值构造适应度时，Ackley 函数在远离原点的区域取值集中在 20 左右，个体间差异很小，轮盘赌会退化为近似均匀抽样。为此，本实验先按目标值升序排名，最优个体获得排名 $N$，最差个体获得排名 1，再以排名作为适应度：

$$
p_i = \frac{\operatorname{rank}_i}{\sum_{j=1}^{N}\operatorname{rank}_j}
$$

其中 $N$ 为种群规模。排名映射保持了轮盘赌的概率选择形式，同时放大了平坦区域内个体间的微小差异。选择过程在 `rank_fitness` 和 `roulette_select` 中实现，每次生成与种群规模相同的父代。

#### 2.3.2 交叉算子

二进制编码采用单点交叉。对每一对父代以概率 $p_c$ 执行交叉，交叉点从 $[1, 20n-1]$ 中均匀选取，两个子代分别继承父代在交叉点两侧的基因片段。实数编码采用模拟二进制交叉（SBX），对每个基因独立生成随机数 $u \sim U(0, 1)$，并计算扩展因子

$$
\beta =
\begin{cases}
(2u)^{1/(\eta_c+1)}, & u \le 0.5,\\
\left[\dfrac{1}{2(1-u)}\right]^{1/(\eta_c+1)}, & u > 0.5,
\end{cases}
$$

两个子代分别为

$$
c_1 = \frac{1}{2}\left[(1+\beta)x_1 + (1-\beta)x_2\right], \qquad
c_2 = \frac{1}{2}\left[(1-\beta)x_1 + (1+\beta)x_2\right]
$$

其中分布指数取 $\eta_c = 15$。SBX 在父代附近进行局部搜索，同时通过 $\beta$ 的尾部允许子代越出父代区间，再裁剪回定义域。两种交叉算子分别在 `BinaryGA.run` 和 `RealGA.run` 中实现。

#### 2.3.3 变异算子

为了让两种编码的变异概率具有可比性，本实验把 $p_m$ 定义为每个变量发生变异的概率。二进制编码中，每个变量以 $p_m$ 被选中，若被选中则在其 20 位中随机翻转一位；实数编码中，每个变量以 $p_m$ 被选中，若被选中则叠加一个高斯扰动：

$$
x_i' = \operatorname{clip}\left(x_i + \mathcal{N}(0, \sigma(g)^2), -32, 32\right)
$$

高斯扰动的标准差随代数线性衰减：

$$
\sigma(g) = \sigma_0\left(1 - \frac{g}{G}\right) + \sigma_{\min}
$$

其中 $G$ 为总代数，$\sigma_0 = 5$，$\sigma_{\min} = 10^{-3}$。较大的初期扰动用于跳出局部区域，较小的后期扰动用于精细搜索。二进制变异中“翻转一位”的策略与实数编码的逐变量扰动在粒度上对应，避免了按位变异在 600 至 1000 位染色体上产生过多破坏。

#### 2.3.4 精英保留与算法流程

每一代在选择、交叉和变异之后，把上一代最优个体直接复制到子代种群的第 0 个位置，保证历史最优不会丢失。算法记录每一代结束时的历史最优目标值，因此收敛曲线单调不增。两种遗传算法都采用固定代数终止，不使用早停。算法主循环的流程如图 1 所示。

```mermaid
flowchart TD
    A[初始化种群] --> B[解码并评价个体]
    B --> C[按排名计算适应度]
    C --> D[轮盘赌选择父代]
    D --> E[按概率执行交叉]
    E --> F[按概率执行变异]
    F --> G[精英个体替换子代第 0 位]
    G --> H[评价子代并更新历史最优]
    H --> I{达到总代数?}
    I -- 否 --> C
    I -- 是 --> J[输出历史最优解]
```

### 2.4 梯度下降基线

梯度下降使用解析梯度进行迭代：

$$
\mathbf{x}_{t+1} = \operatorname{clip}\left(\mathbf{x}_t - \alpha \nabla f(\mathbf{x}_t), -32, 32\right)
$$

全定义域随机初始化时取学习率 $\alpha = 0.01$，原点附近初始化时取 $\alpha = 0.001$。学习率经过初步调试，取使各初始化方式在给定迭代次数内表现最好的量级。每次运行记录迭代过程中的历史最优值，并在多个起点之间取最优。实现中还提供了 Adam 选项，但本实验统一报告普通梯度下降的结果，以避免动量项掩盖初始化对局部搜索的影响。

多起点梯度下降按上述更新规则在多个起点上分别迭代。对于每个维数，5 个起点共享约 $5.01\times 10^4$ 次评估预算，每个起点执行 10020 次迭代；遗传算法则是每个种子独立运行 50100 次评估。因此梯度下降的对比体现的是“多起点总预算”，而遗传算法体现的是“单次运行预算”，这一差异在解释结果时需要保留。

### 2.5 实验设计

实验分为三组。第一组固定种群规模 100、交叉概率 0.9、变异概率 0.03、迭代 500 代，在 $n = 10, 30, 50$ 下分别运行二进制编码和实数编码遗传算法，比较最终最优值和收敛曲线。第二组固定 $n = 30$ 和实数编码，采用单因素变化方式考察种群规模、交叉概率、变异概率和迭代次数的影响，其余参数保持默认值。第三组使用第一组的遗传算法结果，与两种初始化方式的梯度下降进行对比。

参数取值范围与任务要求一致，具体设置如表 1 所示。

| 参数 | 取值范围 | 默认值 |
|---|---|---|
| 种群规模 | 50, 100, 150, 200 | 100 |
| 交叉概率 | 0.80, 0.85, 0.90, 0.95 | 0.90 |
| 变异概率 | 0.01, 0.03, 0.05, 0.10 | 0.03 |
| 迭代次数 | 100, 300, 500, 1000 | 500 |

单因素实验在每个因素 - 取值组合下重复 5 次，共 16 个组合、80 次运行，其中默认配置在四个因素中被各重复运行一次。编码对比在每个维数和每种编码下重复 5 次，共 30 次遗传算法运行。梯度下降在每个维数和每种初始化方式下使用 5 个起点。三组实验的逐次运行结果与汇总统计均以 CSV 格式保存。完整实验在普通个人计算机上约 19 秒完成。

## 3 实验结果与分析

### 3.1 编码方式对比

图 2 给出了三种维数下二进制编码和实数编码遗传算法的收敛曲线，纵轴为历史最优目标值的对数，曲线和阴影分别表示 5 个种子的均值和标准差。两种编码在初期都能把目标值从约 21 降低到 10 以下，说明选择、交叉和变异算子均有效，但后续行为差异明显。

![二进制编码与实数编码遗传算法的收敛曲线](output/fig_convergence.png)

表 2 汇总了 500 代结束时的最终最优值。$n = 10$ 时，实数编码 5 次运行全部落在 $1.7\times 10^{-4}$ 至 $3.8\times 10^{-4}$ 之间，均值 $2.36\times 10^{-4}$，标准差 $8.17\times 10^{-5}$；二进制编码则出现明显双峰，3 次运行达到 $1.22\times 10^{-4}$，另外 2 次停留在约 2.0，导致均值升至 $8.09\times 10^{-1}$，但中位数仍是 $1.22\times 10^{-4}$。这说明二进制编码在低维问题上并非不能找到高精度解，而是成功与否依赖初始种群和位翻转路径，稳定性较差。

| 维数 $n$ | 二进制 GA 均值 ± 标准差 | 二进制中位数 | 实数 GA 均值 ± 标准差 | 实数中位数 |
|---|---|---|---|---|
| 10 | $8.09\times 10^{-1} \pm 9.90\times 10^{-1}$ | $1.22\times 10^{-4}$ | $2.36\times 10^{-4} \pm 8.17\times 10^{-5}$ | $1.86\times 10^{-4}$ |
| 30 | $2.09 \pm 0.94$ | $2.50$ | $2.61\times 10^{-1} \pm 5.54\times 10^{-2}$ | $2.57\times 10^{-1}$ |
| 50 | $2.18 \pm 0.31$ | $2.29$ | $3.31 \pm 1.71$ | $2.47$ |

$n = 30$ 时实数编码优势最明显，均值 $0.261$、标准差 $0.055$，比二进制的 $2.09 \pm 0.94$ 低约 8 倍且波动小得多。图 2 中间子图显示，二进制编码在约 200 代后基本平台化在 2 附近，实数编码则持续下降；SBX 交叉在连续空间中组合父代的有效分量，高斯变异在后期缩小步长，因此能够在局部盆地内继续细化。二进制编码的单点交叉容易破坏已经积累的高位模式，20 位编码的高精度优势在有限代数内难以兑现。

$n = 50$ 时结果发生反转。实数编码均值 $3.31$、标准差 $1.71$，其中一次运行停在 $6.45$；二进制编码均值 $2.18$、标准差 $0.31$，中位数 $2.29$ 也略低于实数编码的 $2.47$。高维下实数编码的退化与固定变异尺度和 SBX 的局部性有关：$\sigma_0 = 5$ 相对于 64 宽的定义域只能产生局部扰动，SBX 产生的子代容易聚集在父代附近，种群多样性下降后陷入局部极小；二进制编码的单点交叉和位翻转能够产生更大的结构跳变，因而更稳定。结合 3.2 节中 1000 代可将 $n = 30$ 的实数编码结果降到 $0.0297$ 这一事实，$n = 50$ 时实数编码的退化也与 500 代的预算限制有关。编码方式不存在无条件占优的一方，低维和中维下实数编码精度更高，高维且预算有限时二进制编码更稳健。

### 3.2 参数敏感性

图 3 给出了 $n = 30$ 时种群规模、交叉概率和变异概率对最终最优值的影响，浅色散点为 5 次独立运行的结果，粗线和误差棒为均值和标准差。图 4 单独给出迭代次数的影响，纵轴采用对数刻度。

![种群规模、交叉概率和变异概率对最终最优值的影响](output/fig_param_effects.png)

![迭代次数对最终最优值的影响](output/fig_param_generations.png)

种群规模从 50 增至 200 时，均值由 $1.422$ 降至 $0.209$。种群规模 50 的中位数为 $0.396$，但有一次运行停在 $5.62$，标准差达到 $2.099$，说明小种群更容易因抽样随机性丢失关键基因而停滞。种群规模 100、150、200 的均值分别为 $0.261$、$0.271$、$0.209$，三者差异不大，200 略优，本实验未测试 200 以上的取值。

交叉概率在 0.80 至 0.95 之间的均值分别为 $0.255$、$0.311$、$0.261$、$0.243$，波动范围约 $0.07$，与组内标准差处于同一量级。SBX 交叉配合逐变量高斯变异已经提供了足够的搜索能力，交叉概率在该区间内不是主要影响因素，0.95 的均值略低但不足以构成明显优势。

变异概率是三个算子参数中最敏感的一个。$p_m = 0.01$ 时均值 $3.500$、标准差 $4.260$，5 次运行中最好的一次为 $0.261$，最差的一次达到 $11.804$，说明变异过少时种群难以跳出局部区域。$p_m = 0.03$ 时均值 $0.261$、标准差 $0.055$，为本组最佳。$p_m = 0.05$ 和 $p_m = 0.10$ 时均值分别升至 $0.543$ 和 $1.974$，标准差也增大，说明变异过强会破坏已经形成的优良模式。$p_m = 0.03$ 接近 $1/n$（$n = 30$ 时为 $0.033$），每个个体平均约有一个变量发生变异，兼顾了探索和保留。

迭代次数的影响最强。100 代时均值 $18.217$，300 代时均值 $5.571$ 且标准差 $4.596$，500 代时降至 $0.261$，1000 代时进一步降至 $0.0297 \pm 0.0053$。100 代和 300 代时算法尚未进入全局最优盆地，个体间差异主要来自是否偶然接近原点；500 代后实数编码的精细搜索开始发挥作用，1000 代的结果比 500 代又低约 8.8 倍。结合图 2 中 $n = 30$ 的曲线在 500 代时仍在下降，可以判断 500 代对该维数仍不是充足的预算。参数之间可能存在交互作用，本实验采用单因素方式，未覆盖这种组合效应。

### 3.3 与梯度下降对比

图 5 从最终最优值、$n = 30$ 时的收敛过程和 $n = 30$ 时的最终值分布三个角度比较了遗传算法与梯度下降。表 3 给出了三种维数下各方法的均值。

![遗传算法与梯度下降的对比](output/fig_gd_comparison.png)

| 维数 $n$ | 实数 GA | 二进制 GA | GD 随机初始化 | GD 原点附近初始化 |
|---|---|---|---|---|
| 10 | $2.36\times 10^{-4}$ | $8.09\times 10^{-1}$ | $1.96\times 10^{1}$ | $4.38\times 10^{-4}$ |
| 30 | $2.61\times 10^{-1}$ | $2.09$ | $1.95\times 10^{1}$ | $1.26\times 10^{-4}$ |
| 50 | $3.31$ | $2.18$ | $1.94\times 10^{1}$ | $7.19\times 10^{-5}$ |

全定义域随机初始化的梯度下降在三个维数下都停在 $19.4$ 至 $19.6$，几乎没有进入有效下降阶段。原因可以从梯度结构看出：随机点通常满足 $r \approx 18$，第一项的指数因子 $e^{-0.2r} \approx 0.027$，对应梯度分量只有 $10^{-2}$ 量级；第二项的梯度为 $(2\pi/n)e^{c}\sin(2\pi x_i)$，方向随各分量余弦相位快速振荡。普通梯度下降在这样的平坦且崎岖的区域只能做很小的随机游走，在 10020 次迭代内无法穿越到原点附近的全局盆地。图 5 中间子图的红色虚线也显示，随机初始化的 GD 曲线在全部评估预算内基本水平。

原点附近初始化的梯度下降表现出完全不同的行为。$n = 10, 30, 50$ 的均值分别为 $4.38\times 10^{-4}$、$1.26\times 10^{-4}$、$7.19\times 10^{-5}$，在 $n = 30$ 时比实数 GA 低约 2000 倍，在 $n = 50$ 时比二进制 GA 低约 $3\times 10^4$ 倍。图 5 中间子图的绿色虚线在约 $10^3$ 次评估内就降到 $10^{-2}$ 以下，而遗传算法需要数万次评估才达到 $10^{-1}$ 量级。梯度下降利用了解析梯度提供的局部方向信息，一旦初始点位于全局盆地的吸引域内，收敛速度和精度都远高于遗传算法。

$n = 10$ 时出现了一个例外：实数 GA 的 $2.36\times 10^{-4}$ 略优于原点附近 GD 的 $4.38\times 10^{-4}$，但两者都已接近机器精度附近的同一量级，差异不足以说明方法优劣。更重要的对比是初始化条件本身：原点附近初始化使用了“最优解位于原点”的先验知识，而随机初始化对应完全黑箱的搜索条件。遗传算法不依赖这种先验，能够在全定义域内定位盆地，但在有限预算下精度不如局部方法；梯度下降在良好初始化下精度高、样本效率高，但从随机点出发会失效。两者的差异本质上是全局搜索与局部搜索的差异。

## 4 结论

本实验实现了二进制编码和实数编码两类遗传算法，并在 Ackley 函数上完成了编码对比、参数敏感性和梯度下降对比三组实验。二进制编码采用 20 位/变量的单点交叉和逐变量位翻转，实数编码采用 SBX 交叉和标准差线性衰减的高斯变异，两者均使用排名适应度的轮盘赌选择和精英保留。

编码对比表明，实数编码在 $n = 10$ 和 $n = 30$ 时精度更高、波动更小，$n = 30$ 时均值 $0.261$，比二进制编码的 $2.09$ 低约 8 倍；二进制编码在 $n = 10$ 时出现 3 次达到 $1.22\times 10^{-4}$、2 次停滞在约 2.0 的双峰现象，但在 $n = 50$ 时反而比实数编码更稳定，均值 $2.18$ 低于实数编码的 $3.31$。实数编码并不在所有维数下占优。

参数敏感性实验表明，变异概率和迭代次数是影响最大的两个参数。变异概率 0.03 时均值 $0.261$，过低（0.01）导致均值 $3.500$ 且最差达到 $11.804$，过高（0.10）导致均值 $1.974$；种群规模从 50 增至 200 可降低均值并减小方差；交叉概率在 0.80 至 0.95 之间影响很弱；迭代次数从 100 增至 1000 使 $n = 30$ 的均值从 $18.217$ 降至 $0.0297$，是最主要的预算因素。

梯度下降对比表明，全定义域随机初始化的 GD 在三个维数下都停滞在约 $19.5$，无法进入全局盆地；原点附近初始化的 GD 则收敛到 $10^{-4}$ 至 $10^{-5}$ 量级，在 $n = 30$ 和 $n = 50$ 时优于遗传算法。遗传算法提供不依赖初始化的全局搜索，梯度下降在良好初始化下提供更高的精度和样本效率，二者的性能差异与初始化条件密切相关。

## 5 附录：完整代码

### 5.1 核心算法 ga.py

```python
"""Ackley 函数、二进制编码遗传算法、实数编码遗传算法与梯度下降基线。"""

import numpy as np

LOWER, UPPER = -32.0, 32.0


def ackley(x):
    # 支持单个解 (n,) 与种群 (pop, n)
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    r = np.sqrt(np.mean(x * x, axis=-1))
    c = np.mean(np.cos(2.0 * np.pi * x), axis=-1)
    return -20.0 * np.exp(-0.2 * r) - np.exp(c) + 20.0 + np.e


def ackley_grad(x):
    # Ackley 函数的解析梯度
    x = np.asarray(x, dtype=float)
    n = x.size
    r = np.sqrt(np.mean(x * x))
    c = np.mean(np.cos(2.0 * np.pi * x))
    grad = np.zeros_like(x)
    if r > 1e-12:
        grad += 4.0 * np.exp(-0.2 * r) * x / (n * r)
    grad += (2.0 * np.pi / n) * np.exp(c) * np.sin(2.0 * np.pi * x)
    return grad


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


def gradient_descent(x0, iters=5000, lr=0.01, kind="gd",
                     lower=LOWER, upper=UPPER):
    # kind='gd' 为普通梯度下降，kind='adam' 为 Adam
    x = np.clip(np.asarray(x0, dtype=float), lower, upper)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    best_f = float(ackley(x))
    best_x = x.copy()
    history = np.empty(iters + 1)
    history[0] = best_f

    for t in range(1, iters + 1):
        g = ackley_grad(x)
        if kind == "adam":
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            m_hat = m / (1.0 - 0.9 ** t)
            v_hat = v / (1.0 - 0.999 ** t)
            x = x - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        else:
            x = x - lr * g
        np.clip(x, lower, upper, out=x)
        f = float(ackley(x))
        if f < best_f:
            best_f = f
            best_x = x.copy()
        history[t] = best_f

    return {"history": history, "best_f": best_f, "best_x": best_x,
            "evals": iters}


def multi_start_gd(n, seeds, budget=50000, kind="gd", lr=0.01,
                   init_scale=None):
    # init_scale=None 表示在整个定义域内随机初始化，否则在 [-init_scale, init_scale] 内
    seeds = list(seeds)
    iters = max(1, budget // len(seeds))
    best_f = np.inf
    best_x = None
    curve = [np.inf]
    finals = []
    histories = []
    evals = 0

    for seed in seeds:
        rng = np.random.default_rng(seed)
        if init_scale is None:
            x0 = rng.uniform(LOWER, UPPER, size=n)
        else:
            x0 = rng.uniform(-init_scale, init_scale, size=n)
        res = gradient_descent(x0, iters=iters, kind=kind, lr=lr)
        finals.append(res["best_f"])
        histories.append(res["history"])
        for val in res["history"]:
            evals += 1
            if val < best_f:
                best_f = float(val)
                best_x = res["best_x"].copy()
            curve.append(best_f)

    return {"history": np.asarray(curve), "best_f": best_f,
            "best_x": best_x, "evals": evals, "iters": iters,
            "finals": np.asarray(finals),
            "histories": np.asarray(histories)}
```

### 5.2 实验驱动 run_experiments.py

```python
"""运行编码对比、参数敏感性、梯度下降对比实验，结果保存为 CSV。"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from ga import BinaryGA, RealGA, multi_start_gd

N_DIMS = (10, 30, 50)
DEFAULT = {"pop_size": 100, "pc": 0.9, "pm": 0.03, "gens": 500}
FACTORS = {
    "population": ("pop_size", [50, 100, 150, 200]),
    "crossover": ("pc", [0.8, 0.85, 0.9, 0.95]),
    "mutation": ("pm", [0.01, 0.03, 0.05, 0.1]),
    "generations": ("gens", [100, 300, 500, 1000]),
}
METHOD_NAMES = {
    "binary": "Binary GA",
    "real": "Real GA",
}


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(values, runtime):
    values = np.asarray(values, dtype=float)
    return {
        "runs": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "runtime": float(runtime),
    }


def make_ga(encoding, n, cfg, seed):
    if encoding == "binary":
        return BinaryGA(n, seed=seed, **cfg)
    return RealGA(n, seed=seed, **cfg)


def run_encoding_experiment(seeds, cfg, out_dir):
    curve_rows = []
    final_rows = []
    summary_rows = []
    finals = {}

    for n in N_DIMS:
        for encoding in ("binary", "real"):
            values = []
            runtimes = []
            curves = []
            for seed in seeds:
                start = time.perf_counter()
                res = make_ga(encoding, n, cfg, seed).run()
                runtime = time.perf_counter() - start

                values.append(res["best_f"])
                runtimes.append(runtime)
                curves.append(res["history"])
                finals[(n, encoding, seed)] = res["best_f"]
                final_rows.append({
                    "n": n, "encoding": encoding, "seed": seed,
                    "final_best": res["best_f"], "runtime": runtime,
                })
                for gen, val in enumerate(res["history"]):
                    curve_rows.append({
                        "n": n, "encoding": encoding, "seed": seed,
                        "generation": gen, "best_f": val,
                    })

            stats = summarize(values, np.sum(runtimes))
            summary_rows.append({"n": n, "encoding": encoding, **stats})
            print(f"  n={n:2d} {encoding:6s} mean={stats['mean']:.4e} "
                  f"std={stats['std']:.2e} time={stats['runtime']:.1f}s")

    write_csv(out_dir / "encoding_curves.csv",
              ["n", "encoding", "seed", "generation", "best_f"], curve_rows)
    write_csv(out_dir / "encoding_runs.csv",
              ["n", "encoding", "seed", "final_best", "runtime"], final_rows)
    write_csv(out_dir / "encoding_summary.csv",
              ["n", "encoding", "runs", "mean", "std", "median", "min",
               "max", "runtime"], summary_rows)
    return finals, summary_rows


def run_param_experiment(seeds, base_cfg, factors, out_dir):
    run_rows = []
    summary_rows = []
    default_cfg = dict(base_cfg)

    for factor, (key, values) in factors.items():
        for value in values:
            cfg = dict(default_cfg)
            cfg[key] = value
            finals = []
            runtimes = []
            for seed in seeds:
                start = time.perf_counter()
                res = RealGA(30, seed=seed, **cfg).run()
                runtime = time.perf_counter() - start
                finals.append(res["best_f"])
                runtimes.append(runtime)
                run_rows.append({
                    "factor": factor, "value": value, "seed": seed,
                    "final_best": res["best_f"], "runtime": runtime,
                    "pop_size": cfg["pop_size"], "pc": cfg["pc"],
                    "pm": cfg["pm"], "gens": cfg["gens"],
                })
            stats = summarize(finals, np.sum(runtimes))
            summary_rows.append({"factor": factor, "value": value, **stats})
            print(f"  {factor:12s}={value:<6g} mean={stats['mean']:.4e} "
                  f"std={stats['std']:.2e} time={stats['runtime']:.1f}s")

    write_csv(out_dir / "param_runs.csv",
              ["factor", "value", "seed", "final_best", "runtime", "pop_size",
               "pc", "pm", "gens"], run_rows)
    write_csv(out_dir / "param_summary.csv",
              ["factor", "value", "runs", "mean", "std", "median", "min",
               "max", "runtime"], summary_rows)
    return summary_rows


def run_gd_experiment(seeds, ga_finals, budget, out_dir):
    run_rows = []
    summary_rows = []
    curve_rows = []
    comparison_rows = []

    # GA 的结果直接用于对比
    for n in N_DIMS:
        for encoding in ("binary", "real"):
            for seed in seeds:
                comparison_rows.append({
                    "method": METHOD_NAMES[encoding], "n": n, "seed": seed,
                    "final_best": ga_finals[(n, encoding, seed)],
                })

    methods = (
        ("GD (random init)", dict(kind="gd", lr=0.01, init_scale=None)),
        ("GD (near-origin init)", dict(kind="gd", lr=0.001, init_scale=0.5)),
    )

    for n in N_DIMS:
        for method, kwargs in methods:
            start = time.perf_counter()
            res = multi_start_gd(n, seeds, budget=budget, **kwargs)
            runtime = time.perf_counter() - start

            for seed, value in zip(seeds, res["finals"]):
                run_rows.append({
                    "n": n, "method": method, "seed": seed,
                    "final_best": float(value),
                })
                comparison_rows.append({
                    "method": method, "n": n, "seed": seed,
                    "final_best": float(value),
                })
            stats = summarize(res["finals"], runtime)
            summary_rows.append({"n": n, "method": method, **stats})
            print(f"  n={n:2d} {method:22s} mean={stats['mean']:.4e} "
                  f"std={stats['std']:.2e} time={stats['runtime']:.1f}s")

            # 只保存 n=30 的收敛曲线用于绘图（每个起点的独立曲线）
            if n == 30:
                stride = max(1, res["iters"] // 1000)
                for seed, hist in zip(seeds, res["histories"]):
                    for i, val in enumerate(hist):
                        if i % stride and i != len(hist) - 1:
                            continue
                        curve_rows.append({
                            "n": n, "method": method, "seed": seed,
                            "evaluation": i,
                            "best_f": float(val) if np.isfinite(val) else 1e3,
                        })

    write_csv(out_dir / "gd_runs.csv",
              ["n", "method", "seed", "final_best"], run_rows)
    write_csv(out_dir / "gd_summary.csv",
              ["n", "method", "runs", "mean", "std", "median", "min", "max",
               "runtime"], summary_rows)
    write_csv(out_dir / "gd_curves_n30.csv",
              ["n", "method", "seed", "evaluation", "best_f"], curve_rows)
    write_csv(out_dir / "comparison_runs.csv",
              ["method", "n", "seed", "final_best"], comparison_rows)

    summary = {}
    for row in comparison_rows:
        summary.setdefault((row["method"], row["n"]), []).append(
            row["final_best"])
    comparison_summary = []
    for (method, n), values in summary.items():
        stats = summarize(values, 0.0)
        comparison_summary.append({"method": method, "n": n, **stats})
    write_csv(out_dir / "comparison_summary.csv",
              ["method", "n", "runs", "mean", "std", "median", "min", "max",
               "runtime"], comparison_summary)
    return summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="快速冒烟测试（减小规模）")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "output")
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.seeds))
    cfg = dict(DEFAULT)
    factor_values = FACTORS
    gd_budget = (DEFAULT["gens"] + 1) * DEFAULT["pop_size"]

    if args.quick:
        seeds = list(range(min(3, args.seeds)))
        cfg["gens"] = 100
        factor_values = {
            "population": ("pop_size", [50, 100, 200]),
            "crossover": ("pc", [0.8, 0.9]),
            "mutation": ("pm", [0.01, 0.05]),
            "generations": ("gens", [100, 300]),
        }
        gd_budget = 3000

    print(f"Seeds: {seeds}, GA config: {cfg}")
    print("1/3 编码方式对比")
    ga_finals, _ = run_encoding_experiment(seeds, cfg, out_dir)

    print("2/3 参数敏感性")
    run_param_experiment(seeds, cfg, factor_values, out_dir)

    print("3/3 梯度下降对比")
    run_gd_experiment(seeds, ga_finals, gd_budget, out_dir)

    print(f"结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()
```

### 5.3 绘图脚本 plot_results.py

```python
"""读取 output/ 中的 CSV，绘制收敛曲线、参数敏感性和算法对比图。"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

OUT = Path(__file__).resolve().parent.parent / "output"
N_DIMS = (10, 30, 50)

COLORS = {
    "Binary GA": "#4C72B0",
    "Real GA": "#DD8452",
    "GD (random init)": "#C44E52",
    "GD (near-origin init)": "#55A868",
}
METHODS = ["Binary GA", "Real GA", "GD (random init)", "GD (near-origin init)"]

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 200,
})


def read_csv(name):
    with open(OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seed_curves(rows, key_fields, x_field):
    # 按 seed 整理为 {seed: (x 数组, y 数组)}，便于计算均值与标准差
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        grouped.setdefault(key, {}).setdefault(int(row["seed"]), []).append(
            (int(row[x_field]), float(row["best_f"])))
    curves = {}
    for key, per_seed in grouped.items():
        xs = sorted(next(iter(per_seed.values())), key=lambda p: p[0])
        x_vals = np.array([p[0] for p in xs], dtype=float)
        y_vals = np.array([[p[1] for p in sorted(v, key=lambda q: q[0])]
                           for v in per_seed.values()], dtype=float)
        curves[key] = (x_vals, y_vals)
    return curves


def plot_convergence():
    rows = read_csv("encoding_curves.csv")
    curves = seed_curves(rows, ("n", "encoding"), "generation")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, n in zip(axes, N_DIMS):
        for encoding, label, color in (("binary", "Binary GA", COLORS["Binary GA"]),
                                       ("real", "Real GA", COLORS["Real GA"])):
            x, y = curves[(str(n), encoding)]
            mean = y.mean(axis=0)
            std = y.std(axis=0)
            ax.plot(x, np.maximum(mean, 1e-8), color=color, label=label,
                    linewidth=1.6)
            ax.fill_between(x, np.maximum(mean - std, mean * 0.1),
                            mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"n = {n}")
        ax.set_xlabel("Generation")
        if n == N_DIMS[0]:
            ax.set_ylabel("Best objective (log scale)")
            ax.legend(frameon=False)
    fig.suptitle("Convergence of binary and real-coded GA on Ackley",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_parameter_effects():
    rows = read_csv("param_summary.csv")
    run_rows = read_csv("param_runs.csv")
    summary = {}
    for row in rows:
        summary.setdefault(row["factor"], []).append(
            (float(row["value"]), float(row["mean"]), float(row["std"])))
    points = {}
    for row in run_rows:
        key = (row["factor"], float(row["value"]))
        points.setdefault(key, []).append(float(row["final_best"]))

    specs = [
        ("population", "Population size", "Population Size"),
        ("crossover", "Crossover probability", "Crossover Probability"),
        ("mutation", "Mutation probability", "Mutation Probability"),
    ]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (factor, xlabel, title) in zip(axes, specs):
        data = sorted(summary[factor])
        pos = np.arange(len(data))
        labels = [f"{d[0]:g}" for d in data]
        mean = np.array([d[1] for d in data])
        std = np.array([d[2] for d in data])
        for i, (value, _, _) in enumerate(data):
            vals = np.array(points[(factor, value)])
            jitter = rng.uniform(-0.12, 0.12, size=vals.size)
            ax.scatter(pos[i] + jitter, vals, s=12, alpha=0.45,
                       color=COLORS["Real GA"], edgecolor="none", zorder=3)
        ax.errorbar(pos, mean, yerr=std, marker="o", color=COLORS["Real GA"],
                    capsize=3, linewidth=1.5, zorder=4)
        ax.set_xlim(-0.6, len(pos) - 0.4)
        ax.set_ylim(bottom=0)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
    axes[0].set_ylabel("Final best objective")
    fig.suptitle("Parameter sensitivity of real-coded GA (n = 30)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_param_effects.png", bbox_inches="tight")
    plt.close(fig)


def plot_generations_effect():
    rows = read_csv("param_summary.csv")
    data = sorted((float(r["value"]), float(r["mean"]), float(r["std"]))
                  for r in rows if r["factor"] == "generations")
    x = np.array([d[0] for d in data])
    mean = np.maximum(np.array([d[1] for d in data]), 1e-8)
    std = np.array([d[2] for d in data])

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.errorbar(x, mean, yerr=[np.minimum(std, 0.9 * mean), std],
                marker="o", color=COLORS["Real GA"], capsize=3,
                linewidth=1.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel("Maximum generations")
    ax.set_ylabel("Final best objective (log scale)")
    ax.set_title("Effect of Generation Budget")
    fig.tight_layout()
    fig.savefig(OUT / "fig_param_generations.png", bbox_inches="tight")
    plt.close(fig)


def plot_gd_comparison():
    rows = read_csv("comparison_runs.csv")
    grouped = {}
    for row in rows:
        grouped.setdefault((row["method"], int(row["n"])), []).append(
            float(row["final_best"]))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) 不同维数下各方法的最终最优值
    ax = axes[0]
    x = np.arange(len(N_DIMS))
    width = 0.2
    for i, method in enumerate(METHODS):
        mean = np.maximum(
            np.array([np.mean(grouped[(method, n)]) for n in N_DIMS]), 1e-8)
        std = np.array([np.std(grouped[(method, n)]) for n in N_DIMS])
        lower = np.minimum(std, 0.9 * mean)
        ax.bar(x + (i - 1.5) * width, mean, width, yerr=[lower, std],
               capsize=2, label=method, color=COLORS[method], alpha=0.9)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([f"n = {n}" for n in N_DIMS])
    ax.set_ylabel("Final best objective (log scale)")
    ax.set_title("Final Objective by Method")
    ax.legend(frameon=False, fontsize=7)

    # (b) n = 30 时按函数评估次数比较收敛过程
    ax = axes[1]
    ga_rows = [r for r in read_csv("encoding_curves.csv") if r["n"] == "30"]
    ga_curves = seed_curves(ga_rows, ("encoding",), "generation")
    for encoding, label in (("binary", "Binary GA"), ("real", "Real GA")):
        gen, y = ga_curves[(encoding,)]
        evals = (gen + 1.0) * 100.0
        ax.plot(evals, np.maximum(y.mean(axis=0), 1e-8), color=COLORS[label],
                label=label, linewidth=1.5)

    gd_rows = read_csv("gd_curves_n30.csv")
    gd_curves = seed_curves(gd_rows, ("method",), "evaluation")
    for method in ("GD (random init)", "GD (near-origin init)"):
        evals, y = gd_curves[(method,)]
        keep = np.arange(1, len(evals), max(1, len(evals) // 400))
        mean = y.mean(axis=0)[keep]
        std = y.std(axis=0)[keep]
        ax.plot(evals[keep], np.maximum(mean, 1e-8), color=COLORS[method],
                label=method, linewidth=1.5, linestyle="--")
        ax.fill_between(evals[keep], np.maximum(mean - std, mean * 0.1),
                        mean + std, color=COLORS[method], alpha=0.12,
                        linewidth=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best objective (log scale)")
    ax.set_title("Convergence (n = 30)")
    ax.legend(frameon=False, fontsize=7)

    # (c) n = 30 时各方法最终值的分布
    ax = axes[2]
    data = [grouped[(method, 30)] for method in METHODS]
    boxes = ax.boxplot(data, tick_labels=[m.replace(" (", "\n(") for m in METHODS],
                       patch_artist=True, widths=0.6)
    for patch, method in zip(boxes["boxes"], METHODS):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.75)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Final best objective (log scale)")
    ax.set_title("Distribution at n = 30")
    ax.tick_params(axis="x", labelsize=7)

    fig.tight_layout()
    fig.savefig(OUT / "fig_gd_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent.parent / "output")
    args = parser.parse_args()

    global OUT
    OUT = args.out
    plot_convergence()
    plot_parameter_effects()
    plot_generations_effect()
    plot_gd_comparison()
    print(f"图表已保存到 {OUT}")


if __name__ == "__main__":
    main()
```
