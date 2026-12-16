# 实验图表索引

课堂展示可直接打开 [正式实验 PDF](exp1/formal/formal.pdf) 或 [思考强度校准 PDF](exp1/effort/effort.pdf)。PNG 适合插入幻灯片，SVG 可无损放大。Gap 为相对已知最优路线长度的偏差，越低越好。

## 正式实验

7 个 TSPLIB 实例各用 5 个相同种子，对比 Fixed、Adaptive 与 LLM High。[实验报告](../results/exp1/formal/report.md) · [逐次得分](../results/exp1/formal/scores.csv)

| 图 | 用途 | 文件 |
|---|---|---|
| 最终 Gap | 比较每个实例的五次均值及全部 35 组的均值 | [PNG](exp1/formal/gap.png) · [SVG](exp1/formal/gap.svg) |
| 配对差值 | 查看同一实例、同一种子下 LLM 相对两条基线的胜负和差距，负值表示 LLM 更优 | [PNG](exp1/formal/paired.png) · [SVG](exp1/formal/paired.svg) |
| 收敛曲线 | 比较平均 Gap 的下降速度，前 2400 代用对数变换，后段用线性刻度 | [PNG](exp1/formal/convergence.png) · [SVG](exp1/formal/convergence.svg) |
| 调参轨迹 | 对照 20 个周期的平均交叉概率、变异概率和模型自述策略占比 | [PNG](exp1/formal/behavior.png) · [SVG](exp1/formal/behavior.svg) |

## 思考强度校准

仅使用 eil51 选档。[五种子统计](../results/exp1/effort/calibration.csv)

| 图 | 用途 | 文件 |
|---|---|---|
| 四档概览 | 比较各档的最终 Gap、种子间波动和平均 Token 用量 | [PNG](exp1/effort/overview.png) · [SVG](exp1/effort/overview.svg) |
| 用量与效果 | 查看平均用量与 Gap 的关系，并按种子对照两条基线和四档模型 | [PNG](exp1/effort/tradeoff.png) · [SVG](exp1/effort/tradeoff.svg) |

### 种子 0 的逐代回放

每张图都将对应档位与 Fixed、Adaptive 对齐。查看 Gap 停滞前后的多样性、交叉概率、变异概率和策略标签，可用交互版查阅单个周期的理由。

| 档位 | 交互版 | 静态图 | 周期数据 |
|---|---|---|---|
| None | [HTML](exp1/effort/none/eil51.html) | [PNG](exp1/effort/none/eil51.png) · [SVG](exp1/effort/none/eil51.svg) | [CSV](../results/exp1/effort/none/eil51-periods.csv) |
| Low | [HTML](exp1/effort/low/eil51.html) | [PNG](exp1/effort/low/eil51.png) · [SVG](exp1/effort/low/eil51.svg) | [CSV](../results/exp1/effort/low/eil51-periods.csv) |
| High | [HTML](exp1/effort/high/eil51.html) | [PNG](exp1/effort/high/eil51.png) · [SVG](exp1/effort/high/eil51.svg) | [CSV](../results/exp1/effort/high/eil51-periods.csv) |
| Max | [HTML](exp1/effort/max/eil51.html) | [PNG](exp1/effort/max/eil51.png) · [SVG](exp1/effort/max/eil51.svg) | [CSV](../results/exp1/effort/max/eil51-periods.csv) |

## 历史试跑

以下图表仅供回顾，不纳入校准或正式实验，也不由当前脚本重新生成。

| 图 | 用途 | 文件 |
|---|---|---|
| Basic 与 Guided | 对照早期两种提示词下的调参行为 | [HTML](exp1/archive/pilot-guided/eil51.html) · [PNG](exp1/archive/pilot-guided/eil51.png) · [SVG](exp1/archive/pilot-guided/eil51.svg) |
| Low 首次试跑 | 查看首次开启 Low 的搜索过程，末代长度为 430，后续校准的 Low 种子 0 为 444 | [HTML](exp1/archive/pilot-low/eil51.html) · [PNG](exp1/archive/pilot-low/eil51.png) · [SVG](exp1/archive/pilot-low/eil51.svg) |
