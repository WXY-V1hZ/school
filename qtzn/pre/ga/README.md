# 遗传算法实验框架

在 `qtzn/pre` 使用 Python 3.10+，使用 uv 管理 OpenAI Python SDK、Pydantic 和 python-dotenv。首次运行时 uv 会按锁文件安装依赖。

```bash
uv run python -m ga --cities 50 --instance-seed 42 --seed 0 --size 16 --generations 9599 > run.jsonl
uv run python -m unittest -v
```

实例种子控制单位正方形中的城市坐标，搜索种子控制 GA。比较不同方法时保持两者一致。每行记录一代的统计量、最优解和本代新决策。第 0 代是初始种群，最后一代只记录结果。建议保留运行命令和 Python 版本以便复现。

## 替换控制器

```python
from ga.core import Action, State, run
from ga.tsp import TSP, baseline

def adaptive(state: State) -> Action:
    if state.stagnation >= 10:
        return Action(0.9, 0.3, "连续十代未改进，提高变异率")
    return Action(0.9, 0.2, "保持基线参数")

problem = TSP([(0, 0), (1, 0), (1, 1), (0, 1)])
for step in run(problem, baseline, adaptive, generations=30, interval=10):
    if step.decision:
        print(step.state.generation, step.decision)
```

控制器在第 0 代首次调用。决策立即生效，每隔 `interval` 代再次调用，最后一代只记录结果。接入模型时可用有状态的可调用对象保存历史，用 Pydantic 校验工具参数后构造 `Action`。需要逐代历史时可在遍历过程中收集 `step.state`。

## 替换问题与算子

- 问题实现 `sample`、`evaluate`、`diversity` 即可，无需继承。个体应不可变，目标值越小越好。评价函数负责检查合法性。
- 传入 `Operators(crossover, mutate)` 替换算子。交叉产生一个子代，变异作用于单个子代。使用传入的随机数生成器，需要问题信息时可用绑定方法。
- 引擎采用二元锦标赛和单精英保留。每代复用精英得分，目标函数调用总数为 `size + generations * (size - 1)`，不含算子内部计算。适用于静态确定性目标。
- TSP 基线使用顺序交叉、片段逆转，概率分别为 0.9 和 0.2。多样性为两两路线不共享的无向边比例的均值。随机实例的距离采用未取整的欧氏距离，不能直接与 TSPLIB 的 EUC_2D 最优值比较。

## 实验一

提示词集中在 `ga/prompts.py`。固定参数组 `fixed` 只在第 0 代设置参数。人工规则组 `adaptive` 和模型组 `llm-basic` 由引擎按相同的 `--interval` 调度。模型只返回交叉率、变异率、策略和理由。

默认调用 deepseek-flash，通过 `--effort none|low|high|max` 指定思考强度，默认 low。none 关闭思考。每次输出上限 8192 tokens。完整工具对话只在内存中维护。密钥读取自环境变量 DEEPSEEK_API_KEY 或本目录 .env。

```bash
uv run python -m ga --tsplib data/eil51.tsp --controller adaptive > adaptive.jsonl
uv run python -m ga --tsplib data/eil51.tsp --controller llm-basic --effort high --budget 20 > high.jsonl
```

决策日志中 strategy 表示模型声明的探索、开发或维持意图，只执行交叉率与变异率。模型收到当前预算进度、路径长度变异系数和上周期的最优值及均值相对降幅、多样性变化、刷新最优值次数。初次调用省略周期变化，分母为零的比率记为 null。日志中 improvements 是累计刷新次数。

模型调用次数为总代数除以间隔后向上取整。超过 `--budget` 时在发起请求前退出。日志仅在决策代记录 API 用量。

## 使用 TSPLIB

```bash
uv run python -m ga --tsplib data/berlin52.tsp --controller fixed > berlin52.jsonl
```

支持含 NODE_COORD_SECTION 的对称 EUC_2D 实例，每条边分别四舍五入。输出路线从 0 编号，加 1 即文件中的城市编号。使用文件时无需指定城市数和实例种子，搜索种子仍通过 `--seed` 指定。

### 已知最优值与 Gap

[data/optimal.json](../data/optimal.json) 以实例名为键，保存 14 个实例的最优闭合路径长度，已与[表 5.8 的最优值列](https://pure.tue.nl/ws/portalfiles/portal/192514354/20220203_Oliveria_hf.pdf#page=135)核对。

对与内置文件同名、内容一致的实例，每代日志提供 `optimal` 和 `gap_percent = 100 × (state.best - optimal) / optimal`。例如 5 表示比最优路径长 5%。取最后一行即可比较最终 Gap。随机实例和未匹配的文件省略这两个字段。

## 传统 GA 校准

运行 `uv run python calibrate.py` 和 `uv run python calibrate.py --extended` 重建两轮 CSV。详见[校准记录](../results/calibration.md)。默认 16 个体、9599 代、每 480 代调参一次，共 20 个决策点。短试跑请同时缩短间隔，例如 50 代使用 `--interval 10`。

人工规则采用停滞阈值 10 代、正常变异率 0.2、触发变异率 0.3。见[校准与独立验证](../results/adaptive.md)。

## 思考强度对照

[课堂图表](../figures/effort/effort.pdf) · [统计汇总](../results/effort/calibration.csv) · [逐种子结果](../results/effort/scores.csv)

在 `qtzn/pre` 下运行 `uv run python calibrate_effort.py` 仅补齐缺失的模型运行，已有结果保存在 `results/effort/runs/`。该脚本固定使用 eil51 和种子 0–4，改变实验配置时需另设输出目录。运行 `uv run python plot_effort.py` 从决策记录和两份传统基线校准 CSV 重建统计表和两张 SVG。运行 `uv run python plot_eil51.py --effort high` 离线重放种子 0 的指定档位，重建逐周期对照图。

每档 5 次，按平均最终 Gap 选档，误差线为样本标准差。种子 0 复用原实验，无计时信息，耗时只统计种子 1–4 的并发运行墙钟时间。Token 统计包含全部 5 次。Fixed 和 Adaptive 复用原校准结果，未参与模型档位选择。测试集应独立于 eil51。

## 批量运行与离线分析

[图表索引](../figures/README.md) · [实验数据](../results/README.md) · [术语](../GLOSSARY.md)

在 `qtzn/pre` 下运行 `uv run python experiment.py baselines` 或 `uv run python experiment.py llm` 补齐正式实验。后者和思考强度校准可能产生 API 费用。两个入口都会校验现有记录，配置冲突时停止，保留原文件。旧记录缺少完整配置，`results/legacy.json` 按原文件摘要绑定整理时的实验配置。更改搜索算法或基线规则时应同步更新 `Job.identity` 的算法版本。

LLM 每次有效决策后保存同名 `.partial`。中断后重跑同一命令即可。程序从相同种子重放并核对已保存的状态，用历史观测和动作恢复对话，不保存密钥或模型内部推理。后续输出可能与连续运行不同，`resumes` 记录续跑位置。计时包含回放耗时，不含中断等待时间。

以下命令只读取本地运行记录，会更新对应统计表或图表。最后一步使用装有 Pycairo、PyGObject 和 librsvg 的系统 Python 导出 PNG 和 PDF。

```bash
uv run python analyze_formal.py
uv run python plot_formal.py
uv run python plot_effort.py
for effort in none low high max; do
    uv run python plot_eil51.py --effort "$effort"
done
python export_figures.py
```
