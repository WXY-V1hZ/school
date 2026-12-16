# 遗传算法实验框架

在 `qtzn/pre` 使用 Python 3.10+，使用 uv 管理 OpenAI Python SDK、Pydantic 和 python-dotenv。首次运行时 uv 会按锁文件安装依赖。

```bash
uv run python -m ga --cities 50 --instance-seed 42 --seed 0 --size 16 --generations 9599 > run.jsonl
uv run python -m unittest discover -s tests -v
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

## 使用 TSPLIB

```bash
uv run python -m ga --tsplib data/berlin52.tsp --controller fixed > berlin52.jsonl
```

支持含 NODE_COORD_SECTION 的对称 EUC_2D 实例，每条边分别四舍五入。输出路线从 0 编号，加 1 即文件中的城市编号。使用文件时无需指定城市数和实例种子，搜索种子仍通过 `--seed` 指定。

### 已知最优值与 Gap

[data/optimal.json](../data/optimal.json) 以实例名为键，保存 14 个实例的最优闭合路径长度，已与[表 5.8 的最优值列](https://pure.tue.nl/ws/portalfiles/portal/192514354/20220203_Oliveria_hf.pdf#page=135)核对。

对与内置文件同名、内容一致的实例，每代日志提供 `optimal` 和 `gap_percent = 100 × (state.best - optimal) / optimal`。例如 5 表示比最优路径长 5%。取最后一行即可比较最终 Gap。随机实例和未匹配的文件省略这两个字段。

[实验一的控制器配置、校准与运行命令](../experiments/exp1/README.md)
