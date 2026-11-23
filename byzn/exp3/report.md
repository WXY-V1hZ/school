# 1 实验概述

## 1.1 实验目标与任务

本实验围绕边缘智能计算中的任务卸载问题展开，目标是在 RayCloudSim 仿真环境中实现一个随机卸载策略，并从所有任务的成功率与每个任务的平均时延两个角度评价该策略的行为。随机策略不利用任务特征、节点负载或网络状态，而是在每一步从系统的计算节点集合中等概率地选择一个目标节点，因此它可以作为后续启发式策略与学习型策略的对照基线。实验使用 `scenario_3` 给出的边缘计算网络和 400 条模拟任务，策略实现位于 [policy3.py](code/policy3.py)，实验驱动代码位于 [exp3.py](code/exp3.py)，多种子批量运行代码位于 [run_experiments.py](code/run_experiments.py)。

实验需要回答的核心问题并非随机策略能否取得最优性能，而是随机决策会在成功率与平均时延上产生怎样的统计规律，以及这种规律由哪些系统资源约束和失败类型所支配。为此，实验在固定拓扑、固定任务序列的条件下，仅改变策略的随机种子，重复运行 30 次，共产生 $30 \times 400 = 12000$ 次卸载决策。每次运行记录所有任务的成功率、成功任务的平均时延、六类错误的计数以及各目标节点的任务归属与执行结果，并据此分析随机策略的机理。

## 1.2 实验环境与数据

实验在已配置好的 uv 虚拟环境中完成，Python 依赖包括 RayCloudSim、SimPy、pandas、NumPy 与 Matplotlib。仿真场景由 `examples/scenarios/configs/config_3.json` 定义，包含 10 个计算节点与 25 条双向连接边。各节点的最大 CPU 频率在 5 至 28 之间，缓冲区容量在 55 至 361 之间，节点资源呈现出明显的异构性。任务数据来自 `examples/dataset/demo3_dataset.csv`，包含 400 条任务，任务生成时刻分布在 0 至 985 之间，截止时间分布在 50 至 100 之间，传输比特率分布在 20 至 80 之间。仿真使用 `core/configs/env_config_null.json`，关闭可视化帧记录，从而把计算集中在任务调度与指标统计上。

场景中的 10 个节点全部为可执行计算任务的节点，没有仅支持无线传输的接入点或终端节点。尽管如此，策略实现仍然显式排除了 `flag_only_wireless` 为真的节点以及最大 CPU 频率不大于零的节点，以避免在更一般的场景配置中把非计算节点误选为目标。这样的处理使随机策略的候选集合与实际具备计算能力的节点集合保持一致，也为边界情况提供了明确的异常处理路径。

# 2 实验方法

## 2.1 系统模型与随机策略的形式化

设场景中的计算节点集合为 $\mathcal{C}$，其基数为 $|\mathcal{C}|$。在任务 $i$ 到达时，随机策略 $\pi$ 为每个候选节点赋予相同的选择概率，即

$$
\pi(a = c \mid s) = \frac{1}{|\mathcal{C}|}, \quad \forall c \in \mathcal{C}
$$

其中 $a$ 表示卸载目标节点，$s$ 表示当前系统状态。策略的输出是目标节点的编号，仿真环境再通过 `env.scenario.node_id2name` 把编号转换为节点名称，并调用 `env.process` 启动任务的传输、排队与执行过程。随机策略完全不读取节点的空闲 CPU、缓冲区余量、链路带宽或任务自身的计算量与截止时间，因此其决策与系统状态相互独立。

实验采用的两个评价指标直接来自 RayCloudSim 的 `eval/metrics/metrics.py`。所有任务的成功率定义为

$$
\mathrm{SR} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\left[\text{任务 } i \text{ 成功完成}\right]
$$

其中 $N$ 为任务总数。平均时延只在成功任务上计算，其定义为

$$
\bar{L} = \frac{1}{N_s}\sum_{i \in \mathcal{S}}\left(w_i + e_i\right)
$$

其中 $\mathcal{S}$ 为成功任务集合，$N_s = |\mathcal{S}|$，$w_i$ 为任务 $i$ 的排队等待时间，$e_i$ 为执行时间。需要特别指出，RayCloudSim 的 `AvgLatency` 实现只累加 `wait_time` 与 `exe_time`，并不把传输时间计入平均时延；这一口径直接影响对结果的解释，后文会结合时延构成进一步说明。由于平均时延以成功任务为条件，成功率与平均时延必须联合解读，单独比较时延可能引入生存偏差。

## 2.2 随机策略的实现

### 2.2.1 计算节点的识别与边界处理

策略在每次 `act` 调用时重新读取 `env.scenario.get_nodes()` 返回的节点字典，并逐个检查节点属性。若节点的 `flag_only_wireless` 为真，说明该节点只允许无线传输，通常对应接入点或终端设备，不应作为计算卸载目标；若节点的 `max_cpu_freq` 不大于零，说明该节点没有可用的计算能力。只有同时满足两个条件的节点才会进入候选集合。每次重新收集节点集合而不是在初始化时缓存，可以兼容场景在运行过程中动态变化的情况，也使策略不依赖特定拓扑的节点数量。

当候选集合为空时，策略抛出带有中文说明的 `RuntimeError`，而不是返回一个无效编号。这样可以避免把错误推迟到环境侧才暴露，并使失败原因更清晰。策略使用实例级的 `random.Random(seed)` 生成随机数，而不是全局的 `random` 模块函数，因此不同随机种子之间相互独立，同一随机种子可以完全复现。除返回目标节点编号外，策略还记录每个节点被选中的次数以及每个任务的目标节点，用于后续统计节点选择频率和按目标节点归因执行结果。这些记录不参与决策，不会改变随机策略的行为。

### 2.2.2 随机策略的完整代码

随机策略的完整实现如下，代码中的注释说明了候选节点筛选、随机选择与结果记录的细节。

```python
from policies.base_policy import BasePolicy

import random


class DemoRandom(BasePolicy):
    """随机卸载策略：从场景中的全部计算节点里等概率选择一个目标节点。"""

    def __init__(self, seed=None):
        super().__init__()
        # 使用独立的随机数生成器，保证多种子实验可复现
        self.rng = random.Random(seed)
        # 记录每个节点被选中的次数，便于实验分析
        self.node_choice_count = {}
        # 记录每个任务的卸载目标，便于后续将任务结果按节点归因
        self.decision_log = []

    @staticmethod
    def _get_compute_nodes(env):
        """筛选真正的计算节点，排除仅支持无线的 AP/终端节点和没有 CPU 的节点。"""
        compute_nodes = []
        for node in env.scenario.get_nodes().values():
            if getattr(node, "flag_only_wireless", False):
                continue
            if getattr(node, "max_cpu_freq", 0) <= 0:
                continue
            compute_nodes.append(node)
        return compute_nodes

    def act(self, env, task):
        # 每一步重新获取节点集合，兼容场景动态变化的情况
        compute_nodes = self._get_compute_nodes(env)
        if not compute_nodes:
            raise RuntimeError("场景中不存在可用的计算节点，无法执行随机卸载")

        # 在所有计算节点中等概率随机选取一个
        dst_node = self.rng.choice(compute_nodes)
        self.node_choice_count[dst_node.node_id] = (
            self.node_choice_count.get(dst_node.node_id, 0) + 1
        )
        self.decision_log.append((task.task_id, dst_node.node_id))
        # 返回节点 id，由 Env 通过 node_id2name 转换为节点名
        return dst_node.node_id
```

随机策略的执行流程可以概括为下图。任务到达后，策略先构造计算节点候选集合，再检查集合是否为空，随后用独立随机数生成器等概率抽取一个节点，最后把节点编号交给环境完成名称转换与任务派发。

```mermaid
flowchart TD
    A["任务到达 act(env, task)"] --> B["读取 env.scenario.get_nodes()"]
    B --> C{"节点是计算节点"}
    C -->|否：仅无线或无 CPU| D["跳过该节点"]
    C -->|是| E["加入候选集合 C"]
    D --> F["检查候选集合"]
    E --> F
    F --> G{"候选集合为空"}
    G -->|是| H["抛出 RuntimeError"]
    G -->|否| I["独立 RNG 等概率抽取节点"]
    I --> J["返回 node_id"]
    J --> K["Env 经 node_id2name 转换节点名"]
    K --> L["传输、排队与执行"]
```

## 2.3 仿真驱动与指标计算

### 2.3.1 exp3.py 的适配

原始 `exp3.py` 依赖当前工作目录为 RayCloudSim 根目录，因为场景配置、数据集和环境配置都使用相对路径；同时 `from policy3 import DemoRandom` 需要把本实验的 `code` 目录加入模块搜索路径。适配后的脚本根据自身文件位置推导出 RayCloudSim 根目录，并在导入核心模块之前切换工作目录，从而既支持从工作区根目录直接运行，也支持任务说明中给出的 `cd RayCloudSim-main` 运行方式。路径插入顺序被显式控制为实验代码目录优先于 RayCloudSim 根目录，避免导入到仓库根目录下的同名 `policy3.py` 模板。

脚本把一次仿真的结果封装为字典返回，字段包括随机种子、任务数、成功任务数、成功率、平均时延、时延构成、错误计数、节点选择次数与按节点归因的执行结果。批量实验因此可以直接调用 `main(seed=...)`，而不需要解析标准输出。为了区分两种错误统计口径，脚本同时保留 `caught_error_counts` 与 `error_counts`：前者统计驱动循环从 `env.run` 捕获到的异常数量，后者直接来自 `env.logger.task_info` 中每个任务的失败记录。仿真中同一时刻可能有多个任务失败，SimPy 在一次 `run` 中只会把其中一个未处理异常抛给驱动循环，另外的失败已经写入 logger 但没有再次向驱动循环抛出，因此以 logger 为准的 `error_counts` 更完整，且满足成功率与错误数之和等于任务总数的守恒关系。30 次运行中，捕获口径共记录 756 次超时，而 logger 口径记录 788 次，差异正来自这一调度细节。

### 2.3.2 仿真驱动的完整代码

实验驱动代码的完整实现如下，包含路径适配、任务注入、异常处理、指标计算、时延构成统计与节点归因。

```python
import os
import sys
import time
from pathlib import Path

# 让脚本无论从哪个目录启动，都能按 RayCloudSim 的相对路径读取数据与配置
_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_RAY_ROOT = _WORKSPACE_DIR / "RayCloudSim-main"
# 注意顺序：先加入 RayCloudSim 根目录，再加入本实验代码目录，
# 确保 policy3 导入的是 exp3/code/policy3.py 而不是仓库根目录的同名模板
for _path in (str(_CODE_DIR), str(_RAY_ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
sys.path.insert(0, str(_RAY_ROOT))
sys.path.insert(0, str(_CODE_DIR))
os.chdir(_RAY_ROOT)

import pandas as pd

from core.env import Env
from core.task import Task
from eval.metrics.metrics import SuccessRate, AvgLatency

from examples.scenarios.scenario_3 import Scenario
from policy3 import DemoRandom

# 错误类型与 CSV/JSON 字段的对应关系
ERROR_TYPES = [
    "DuplicateTaskIdError",
    "NetworkXNoPathError",
    "IsolatedWirelessNode",
    "NetCongestionError",
    "InsufficientBufferError",
    "TimeoutError",
]


def make_error_handler(error_lists):
    """构造带本地错误计数列表的错误处理器，避免多次运行时统计串扰。"""

    def error_handler(error: Exception):
        message = error.args[0]
        if message[0] == "DuplicateTaskIdError":
            error_lists["dup_task_id_error"].append(message[2])
        elif message[0] == "NetworkXNoPathError":
            error_lists["net_no_path_error"].append(message[2])
        elif message[0] == "IsolatedWirelessNode":
            error_lists["isolated_wireless_node_error"].append(message[2])
        elif message[0] == "NetCongestionError":
            error_lists["net_cong_error"].append(message[2])
        elif message[0] == "InsufficientBufferError":
            error_lists["insufficient_buffer_error"].append(message[2])
        elif message[0] == "TimeoutError":
            error_lists["timeout_error"].append(message[2])
        else:
            raise NotImplementedError(error)

    return error_handler


def main(seed=None, verbose=False,
         config_file="examples/scenarios/configs/config_3.json",
         dataset_file="examples/dataset/demo3_dataset.csv"):
    """运行一次完整仿真，返回两个评估指标、错误计数与节点选择分布。"""
    started_at = time.perf_counter()

    error_lists = {
        "dup_task_id_error": [],
        "net_no_path_error": [],
        "isolated_wireless_node_error": [],
        "net_cong_error": [],
        "insufficient_buffer_error": [],
        "timeout_error": [],
    }
    error_handler = make_error_handler(error_lists)

    # 创建场景与仿真环境
    scenario = Scenario(config_file=config_file)
    env = Env(scenario, config_file="core/configs/env_config_null.json")
    # 批量实验时关闭逐条日志打印，只保留指标统计
    env.logger.is_open = verbose

    # 读取模拟任务
    data = pd.read_csv(dataset_file)
    simulated_tasks = list(data.iloc[:].values)
    n_tasks = len(simulated_tasks)

    # 初始化随机策略
    policy = DemoRandom(seed=seed)

    # 按任务的生成时刻依次注入仿真
    until = 1
    for task_info in simulated_tasks:
        generated_time = task_info[1]
        task = Task(task_id=task_info[2],
                    task_size=task_info[3],
                    cycles_per_bit=task_info[4],
                    trans_bit_rate=task_info[5],
                    ddl=task_info[6],
                    src_name=task_info[7],
                    task_name=task_info[0])

        while True:
            # 取出已完成任务的信息，避免缓冲区堆积
            while env.done_task_info:
                env.done_task_info.pop(0)

            if env.now == generated_time:
                dst_id = policy.act(env, task)  # 卸载决策
                dst_name = env.scenario.node_id2name[dst_id]
                env.process(task=task, dst_name=dst_name)
                break

            try:
                env.run(until=until)
            except Exception as e:
                error_handler(e)

            until += 1

    # 继续推进仿真，直到全部任务成功或失败
    while env.process_task_cnt < len(simulated_tasks):
        until += 1
        try:
            env.run(until=until)
        except Exception as e:
            error_handler(e)

    # 评估两个指标
    task_info = env.logger.task_info
    if len(task_info) == 0:
        success_rate = 0.0
        avg_latency = float("nan")
        n_success = 0
    else:
        success_rate = SuccessRate().eval(task_info)
        n_success = sum(1 for val in task_info.values() if val[0] == 0)
        avg_latency = AvgLatency().eval(task_info) if n_success > 0 else float("nan")

    caught_error_counts = {
        "DuplicateTaskIdError": len(error_lists["dup_task_id_error"]),
        "NetworkXNoPathError": len(error_lists["net_no_path_error"]),
        "IsolatedWirelessNode": len(error_lists["isolated_wireless_node_error"]),
        "NetCongestionError": len(error_lists["net_cong_error"]),
        "InsufficientBufferError": len(error_lists["insufficient_buffer_error"]),
        "TimeoutError": len(error_lists["timeout_error"]),
    }

    # 统计成功任务的时延构成：传输、排队等待与执行时间
    success_info = [val[1] for val in task_info.values() if val[0] == 0]
    logged_failure_counts = {}
    for val in task_info.values():
        if val[0] != 0:
            error_name = val[1][0]
            logged_failure_counts[error_name] = (
                logged_failure_counts.get(error_name, 0) + 1
            )
    # 以 logger 中逐任务的记录为准统计错误，避免同一仿真时刻多个失败事件
    # 只有部分异常被驱动循环捕获而造成的漏计
    error_counts = {
        error_type: logged_failure_counts.get(error_type, 0)
        for error_type in ERROR_TYPES
    }
    if success_info:
        latency_components = {
            "trans_time_mean": sum(v[0] for v in success_info) / len(success_info),
            "wait_time_mean": sum(v[1] for v in success_info) / len(success_info),
            "exe_time_mean": sum(v[2] for v in success_info) / len(success_info),
        }
    else:
        latency_components = {
            "trans_time_mean": float("nan"),
            "wait_time_mean": float("nan"),
            "exe_time_mean": float("nan"),
        }

    # 把每个任务的执行结果按随机选中的目标节点归因，用于分析节点差异
    node_outcomes = {}
    for task_id, node_id in policy.decision_log:
        key = str(node_id)
        record = node_outcomes.setdefault(key, {
            "attempts": 0,
            "successes": 0,
            "latency_sum": 0.0,
            "error_counts": {},
        })
        record["attempts"] += 1
        info = task_info.get(task_id)
        if info is None:
            continue
        if info[0] == 0:
            record["successes"] += 1
            record["latency_sum"] += info[1][1] + info[1][2]
        else:
            error_name = info[1][0]
            record["error_counts"][error_name] = (
                record["error_counts"].get(error_name, 0) + 1
            )
    for record in node_outcomes.values():
        record["success_rate"] = record["successes"] / record["attempts"]
        record["avg_latency"] = (
            record["latency_sum"] / record["successes"]
            if record["successes"] > 0 else float("nan")
        )

    result = {
        "seed": seed,
        "n_tasks": n_tasks,
        "n_logged": len(task_info),
        "n_success": n_success,
        "success_rate": success_rate,
        "avg_latency": avg_latency,
        "latency_components": latency_components,
        "error_counts": error_counts,
        "caught_error_counts": caught_error_counts,
        "logged_failure_counts": logged_failure_counts,
        "n_errors": sum(error_counts.values()),
        "node_choice_count": {
            str(k): v for k, v in sorted(policy.node_choice_count.items())
        },
        "node_outcomes": node_outcomes,
        "wall_time_sec": time.perf_counter() - started_at,
    }

    if verbose:
        print("\n===============================================")
        print("Evaluation:")
        print("===============================================\n")
        print("-----------------------------------------------")
        print(f"Done simulation with {n_tasks} tasks!\n\n"
              f"DuplicateTaskIdError   : {error_counts['DuplicateTaskIdError']}\n"
              f"NetworkXNoPathError    : {error_counts['NetworkXNoPathError']}\n"
              f"IsolatedWirelessNode   : {error_counts['IsolatedWirelessNode']}\n"
              f"NetCongestionError     : {error_counts['NetCongestionError']}\n"
              f"InsufficientBufferError: {error_counts['InsufficientBufferError']}\n"
              f"TimeoutError           : {error_counts['TimeoutError']}")
        print("-----------------------------------------------\n")
        print("-----------------------------------------------")
        print(f"The success rate of all tasks: {success_rate:.4f}")
        print(f"The average latency per task: {avg_latency:.4f}")
        print("-----------------------------------------------\n")

    env.close()
    return result


if __name__ == "__main__":
    main(seed=0, verbose=True)
```

## 2.4 多种子实验与可视化流程

由于随机策略的行为由随机数序列决定，单次运行只能给出一个样本，无法区分策略的系统性表现与随机波动。实验固定场景、任务序列与仿真配置，仅让随机种子从 0 变化到 29，共运行 30 次。每次运行结束后，批量脚本把随机种子、成功率、平均时延、成功任务数、六类错误计数与单次耗时写入 `output/random_runs.csv`，同时把完整结果、汇总统计、时延构成、节点选择总数与节点归因结果写入 `output/random_runs.json`。汇总统计使用样本标准差，并记录最小值、最大值与中位数，以便同时描述集中趋势与波动范围。

多种子批量运行代码的完整实现如下，它负责逐种子调用仿真、写出一致性检查所需的逐次记录，并生成汇总统计。

```python
import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
_OUTPUT_DIR = _CODE_DIR.parent / "output"
sys.path.insert(0, str(_CODE_DIR))

from exp3 import main as run_simulation, ERROR_TYPES


def parse_args():
    parser = argparse.ArgumentParser(description="多种子随机策略实验")
    parser.add_argument("--n-seeds", type=int, default=30,
                        help="随机种子数量，默认 30")
    parser.add_argument("--seed-start", type=int, default=0,
                        help="起始随机种子，默认 0")
    parser.add_argument("--output-dir", type=str, default=str(_OUTPUT_DIR),
                        help="结果输出目录")
    return parser.parse_args()


def summarize(values):
    """计算均值、样本标准差、最小值、最大值与中位数。"""
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "min": None,
                "max": None, "median": None, "n": 0}
    return {
        "mean": statistics.fmean(clean),
        "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
        "median": statistics.median(clean),
        "n": len(clean),
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    overall_start = time.perf_counter()
    for seed in range(args.seed_start, args.seed_start + args.n_seeds):
        result = run_simulation(seed=seed, verbose=False)
        runs.append(result)
        print(f"[seed {seed:02d}] success_rate={result['success_rate']:.4f}, "
              f"avg_latency={result['avg_latency']:.4f}, "
              f"errors={result['n_errors']}, "
              f"time={result['wall_time_sec']:.2f}s", flush=True)

    # 保存逐次运行的 CSV
    csv_path = output_dir / "random_runs.csv"
    fieldnames = ["seed", "success_rate", "avg_latency", "n_tasks", "n_success",
                  "n_errors"] + ERROR_TYPES + ["wall_time_sec"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            row = {
                "seed": run["seed"],
                "success_rate": run["success_rate"],
                "avg_latency": run["avg_latency"],
                "n_tasks": run["n_tasks"],
                "n_success": run["n_success"],
                "n_errors": run["n_errors"],
                "wall_time_sec": run["wall_time_sec"],
            }
            for error_type in ERROR_TYPES:
                row[error_type] = run["error_counts"][error_type]
            writer.writerow(row)

    # 汇总统计
    success_stats = summarize([r["success_rate"] for r in runs])
    latency_stats = summarize([r["avg_latency"] for r in runs])

    error_totals = {et: sum(r["error_counts"][et] for r in runs)
                    for et in ERROR_TYPES}
    error_means = {et: error_totals[et] / len(runs) for et in ERROR_TYPES}

    node_choice_totals = {}
    for run in runs:
        for node_id, count in run["node_choice_count"].items():
            node_choice_totals[node_id] = node_choice_totals.get(node_id, 0) + count

    # 汇总各节点在全部运行中的尝试次数、成功率与平均时延
    node_outcome_totals = {}
    for run in runs:
        for node_id, record in run["node_outcomes"].items():
            agg = node_outcome_totals.setdefault(node_id, {
                "attempts": 0,
                "successes": 0,
                "latency_sum": 0.0,
                "error_counts": {},
            })
            agg["attempts"] += record["attempts"]
            agg["successes"] += record["successes"]
            agg["latency_sum"] += record["latency_sum"]
            for error_name, count in record["error_counts"].items():
                agg["error_counts"][error_name] = (
                    agg["error_counts"].get(error_name, 0) + count
                )
    for agg in node_outcome_totals.values():
        agg["success_rate"] = agg["successes"] / agg["attempts"]
        agg["avg_latency"] = (
            agg["latency_sum"] / agg["successes"]
            if agg["successes"] > 0 else float("nan")
        )

    # 成功任务的平均时延构成
    component_keys = ["trans_time_mean", "wait_time_mean", "exe_time_mean"]
    component_means = {
        key: statistics.fmean(run["latency_components"][key] for run in runs)
        for key in component_keys
    }

    summary = {
        "experiment": "exp3_random_policy",
        "policy": "DemoRandom",
        "n_seeds": len(runs),
        "seed_start": args.seed_start,
        "n_tasks_per_run": runs[0]["n_tasks"],
        "success_rate_stats": success_stats,
        "avg_latency_stats": latency_stats,
        "latency_component_means": component_means,
        "error_totals": error_totals,
        "error_means_per_run": error_means,
        "node_choice_totals": dict(sorted(
            node_choice_totals.items(), key=lambda item: int(item[0]))),
        "node_outcome_totals": dict(sorted(
            node_outcome_totals.items(), key=lambda item: int(item[0]))),
        "total_wall_time_sec": time.perf_counter() - overall_start,
        "runs": runs,
    }

    json_path = output_dir / "random_runs.json"
    with open(json_path, "w", encoding="utf-8") as fw:
        json.dump(summary, fw, ensure_ascii=False, indent=2)

    print("\n===============================================")
    print(f"Success rate : mean={success_stats['mean']:.4f}, "
          f"std={success_stats['std']:.4f}, "
          f"range=[{success_stats['min']:.4f}, {success_stats['max']:.4f}]")
    print(f"Avg latency  : mean={latency_stats['mean']:.4f}, "
          f"std={latency_stats['std']:.4f}, "
          f"range=[{latency_stats['min']:.4f}, {latency_stats['max']:.4f}]")
    print(f"Error totals : {error_totals}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
```

可视化由 [visualize.py](code/visualize.py) 完成，它读取上述 CSV 与 JSON，生成论文要求的全部图片。所有图片使用英文标题、轴标签与图例，采用经校验的蓝、橙、青三色分类配色与浅色背景，网格线和坐标轴使用细实线，单个 PNG 最多包含三个子图，并以 160 dpi 保存到 `output/`。实验流程可以概括为下图，随机种子驱动策略，仿真结果同时进入逐次指标记录、错误统计与节点归因，最后汇入 CSV、JSON 和可视化。

```mermaid
flowchart LR
    S["随机种子 s = 0..29"] --> P["DemoRandom(seed=s)"]
    P --> E["Scenario_3 + Env"]
    E --> T["注入 400 条任务"]
    T --> R["SimPy 推进仿真"]
    R --> L["env.logger.task_info"]
    R --> X["异常捕获与节点归因"]
    L --> M["SuccessRate / AvgLatency"]
    X --> C["错误计数 / 节点结果"]
    M --> CSV["random_runs.csv"]
    C --> JSON["random_runs.json"]
    M --> JSON
    CSV --> V["visualize.py"]
    JSON --> V
    V --> PNG["5 张 PNG 结果图"]
```

# 3 实验结果与分析

## 3.1 成功率与平均时延的总体波动

30 次独立运行的结果显示，随机策略的成功率均值为 0.8130，样本标准差为 0.0212，最小值 0.7650、最大值 0.8500，中位数 0.8150；换算成任务数，每次运行成功 306 至 340 条任务。平均时延的均值为 33.7507 秒，样本标准差为 1.8524 秒，最小值 29.6979 秒、最大值 37.0449 秒，中位数 33.9654 秒。以标准误衡量，成功率均值的标准误约为 0.0039，平均时延均值的标准误约为 0.338 秒，说明 30 个种子已经足以把均值的抽样误差控制在较小范围内，但单次运行之间仍存在不可忽略的波动。种子 0 取得最高的 0.8500 成功率，种子 18 取得最低的 0.7650；种子 11 取得最低的平均时延 29.6979 秒，种子 8 取得最高的 37.0449 秒。30 次运行总耗时约 0.72 秒，单次仿真约 0.02 至 0.03 秒，这一速度使得多种子重复实验的成本很低。

![Metrics across runs](output/metrics_by_run.png)

上图左侧与中间分别给出成功率、平均时延随运行序号的变化。两条曲线都呈现明显的逐次跳动，且跳动的方向并不总是一致；右图把两个指标放在同一平面上，显示出一种较弱的负相关关系。随机策略没有记忆，也没有状态反馈，每个任务的卸载目标只由当前随机数决定，因此不同种子会得到不同的任务到节点映射。任务到达时刻、任务大小与截止时间是固定的，真正变化的是每个节点在任意时刻承接了哪些任务以及这些任务如何排队。某些种子恰好把更多任务分配给资源较充足的节点，成功率就上升；另一些种子把连续到达的任务集中到同一弱节点，缓冲区溢出和超时就增多，成功率随之下降。这种由随机指派造成的负载分布在每次运行中重新洗牌，构成了曲线波动的主要来源。

## 3.2 两个指标的分布特征与相关性

成功率的分布并不围绕单一峰值对称展开，而是在 0.78 至 0.79 附近和 0.81 至 0.835 附近形成两个较明显的聚集区域，最高一组达到 0.85。平均时延的分布更宽，30 次运行覆盖约 29.7 至 37.0 秒，其中 34.5 至 35.0 秒附近出现 6 次运行，是样本中最密集的区间。成功率与平均时延的 Pearson 相关系数为 $-0.285$，绝对值不大，但方向表明成功率较高的运行往往伴随略低的平均时延。这一关系不应被解释为“提高成功率会直接降低时延”，因为两个指标共享同一个随机指派这一外生原因：当随机结果把任务更多分配给计算能力强、缓冲充足的节点时，成功任务增多，成功任务的等待与执行时间也倾向于缩短；当随机结果把任务集中到弱节点时，失败增多，而少数仍然成功的任务往往经历了更长的排队或执行过程，平均时延反而上升。

![Metric distributions](output/metric_distributions.png)

平均时延的口径需要结合时延构成理解。对全部成功任务做合并统计，传输时间均值为 1.5236 秒，排队等待时间均值为 14.2321 秒，执行时间均值为 19.5053 秒；由于 `AvgLatency` 只累加等待与执行时间，成功任务的等待加执行约为 33.7374 秒，其中等待占约 42.19%，执行占约 57.81%，传输时间若按等待加执行为基准约占 4.52%，但并未进入指标。也就是说，随机策略下的平均时延主要不是由链路传输造成，而是由节点执行能力和排队过程共同决定。等待时间约占四成，说明节点一次只能执行一个任务、其余任务进入缓冲区的资源模型对时延有实质影响；执行时间约占六成，说明 CPU 频率差异直接放大了弱节点上的任务时延。

## 3.3 错误类型与失败机理

30 次运行共产生 2244 次失败，平均每次运行 74.8 次。按失败类型统计，`InsufficientBufferError` 为 1312 次，占全部失败的 58.47%，平均每次运行 43.73 次；`TimeoutError` 为 788 次，占 35.12%，平均每次运行 26.27 次；`NetCongestionError` 为 144 次，占 6.42%，平均每次运行 4.8 次；`DuplicateTaskIdError`、`NetworkXNoPathError` 与 `IsolatedWirelessNode` 均为 0 次。错误计数与成功率满足严格的守恒关系，即成功率等于 $1 - n_{\mathrm{errors}}/400$，这说明以 logger 记录为准的统计口径覆盖了全部失败任务。每次运行的失败总数在 56 至 94 之间，种子 19 的失败最少，种子 18 的失败最多，与成功率的最小值和最大值相对应。

![Error analysis](output/error_analysis.png)

三类非零错误对应三种不同的资源瓶颈。`InsufficientBufferError` 发生在目标节点当前没有空闲 CPU、且节点缓冲区的剩余容量小于任务大小时，随机策略把小缓冲节点当作普通节点使用，连续到达的任务很容易把缓冲区填满。`TimeoutError` 发生在任务在截止时间之前未能完成时，弱 CPU 节点上的执行时间较长，排队又会进一步推迟开始执行时刻，因此慢节点同时承受执行超时与排队超时。`NetCongestionError` 发生在最短路径上某条链路的剩余带宽小于任务的传输比特率时，本场景链路带宽为 100，而任务传输比特率在 20 至 80 之间，只有多个数据流在同一链路上重叠时才可能触发，因此其数量远小于前两类错误。场景中任务编号唯一、拓扑连通且没有仅无线的孤立节点，所以重复编号、无路径与孤立无线节点三类错误自然为 0。

从逐次运行的角度看，失败类型的构成相当稳定：`InsufficientBufferError` 与 `TimeoutError` 在每次运行中都占主导，`NetCongestionError` 始终只占很小一部分。成功率与各类错误的相关系数进一步反映了这种结构，成功率与缓冲错误的相关系数为 $-0.760$，与超时错误的相关系数为 $-0.521$，与网络拥塞错误的相关系数仅为 $-0.058$。缓冲错误与成功率的强负相关说明，随机指派造成的缓冲区溢出是运行间成功率差异的主要来源；超时错误与成功率的中等负相关说明，慢节点上的长执行与长排队同样会系统性地拉低成功率；拥塞错误与成功率几乎不相关，说明在本场景的带宽条件下，网络拥塞不是决定随机策略表现的主要矛盾。

## 3.4 目标节点异质性与随机策略的机理

随机策略在 30 次运行中一共做出 12000 次选择，每个节点的理论期望被选次数为 1200。实际统计中，n0 至 n9 的被选次数分别为 1208、1241、1177、1207、1216、1167、1186、1206、1201 与 1191，最大相对偏差为 3.42%，卡方统计量为 3.318，远低于自由度为 9 时 0.05 显著性水平的临界值 16.92。也就是说，从长期频率看，随机策略确实近似均匀地使用全部计算节点，没有对某个节点产生系统性偏好。正是这种“选择频率均匀”与“节点能力不均衡”的组合，造成了随机策略的性能上限与运行间波动。

![Node selection frequency](output/node_selection.png)

把任务结果按随机选中的目标节点归因后，节点之间的差异非常明显。n8 的最大 CPU 频率仅为 5，虽然缓冲区有 322，但其成功率只有 0.4521，成功任务的平均时延高达 93.32 秒，失败中包括 504 次超时与 140 次缓冲错误；n3 的最大 CPU 频率为 9、缓冲区只有 66，其成功率为 0.6413，失败中缓冲错误高达 404 次；n5 的最大 CPU 频率为 9、缓冲区为 143，成功率为 0.7104，平均时延 54.87 秒，同时出现 227 次缓冲错误与 103 次超时。相反，n1 与 n6 的成功率分别达到 0.9750 与 0.9772，n4 的成功率为 0.9523，n0 的成功率为 0.9015 且成功任务平均时延仅 14.44 秒。n7 的资源组合较为特殊，CPU 频率为 20 而缓冲区只有 55，因此成功率只有 0.7703，失败几乎全部来自 267 次缓冲错误，但由于成功任务执行较快，其成功任务平均时延只有 18.23 秒。n2 与 n9 的成功率分别为 0.9159 与 0.8287，平均时延分别为 39.67 秒与 47.68 秒，主要受 CPU 频率偏低与排队影响。

![Node performance](output/node_performance.png)

这些节点级结果揭示了随机策略的作用机理。策略给每个节点分配约十分之一的任务，但节点并不是同质的：CPU 频率决定了单个任务的执行时间，缓冲区容量决定了一个节点在忙时能容纳多少等待任务，二者共同决定了该节点在随机负载下的成功率。弱节点并不会因为“随机”而免于过载，恰恰相反，均匀选择意味着弱节点会持续接收到与其能力不匹配的任务量；当连续到达的任务恰好落在同一个弱节点上时，该节点的缓冲区迅速耗尽或任务在队列中超过截止时间，失败便集中出现。强节点也不会因为“随机”而自动获得更多任务，其空闲能力没有被针对性利用，因而整体成功率停留在约 81% 的水平。由于每次运行的任务到达序列固定，随机性的作用体现在任务与节点、任务与任务之间的配对关系上，这就是相同策略在不同种子下成功率相差 8.5 个百分点、平均时延相差约 7.3 秒的根本原因。

## 3.5 两个评估指标与随机策略的定位

从所有任务的成功率看，随机策略给出的是一个稳定的基线：均值 0.8130、标准差 0.0212，说明在不利用任何系统信息的情况下，约五分之一的任务会因为目标节点资源不足、排队过长或链路拥塞而失败。成功率的分母是全部 400 条任务，失败任务不会被剔除，因此它直接反映了策略完成卸载任务的能力，也直接对应上文三类非零错误的总和。由于失败主要由缓冲与超时构成，成功率的运行间差异实际上度量了随机指派在“把小任务放到小缓冲节点、把长任务放到慢节点”方面的运气成分。

从每个任务的平均时延看，随机策略的均值 33.7507 秒只统计成功任务，且只包含等待与执行时间。这个指标描述的是“被成功服务的那部分任务经历了多长的服务过程”，其数值同时受节点执行能力和排队长度影响。平均时延低于成功率较高时的表现并不意味着策略更优，因为失败任务被排除在时延统计之外，一个把大量任务分配到慢节点并让它们超时失败的策略，可能在剩余成功任务上得到看似不差的平均时延。实验中的负相关 $-0.285$ 正说明两个指标并非简单的此消彼长，而是共同受随机指派质量支配。综合来看，成功率回答“有多少任务被完成”，平均时延回答“被完成的任务付出了多少等待与执行代价”，只有把两者放在一起，才能对随机策略形成完整评价。随机策略不读取任务特征与节点状态，其决策分布与系统状态独立，因而它在两个指标上的表现完全由场景资源分布和随机配对的统计性质决定，这也是它适合作为后续策略对照基线的原因。

# 4 结论

本实验在 RayCloudSim 的 10 节点边缘计算场景中实现了随机卸载策略 `DemoRandom`，该策略从排除仅无线节点与无 CPU 节点后的计算节点集合中等概率选择目标节点，并通过独立随机数生成器保证多种子实验的可复现性。适配后的仿真驱动保留了原有的任务注入、异常处理与两个评估指标，同时增加了时延构成统计、logger 口径的错误计数与按目标节点的结果归因。30 个随机种子、每个种子 400 条任务的实验表明，随机策略的成功率均值为 0.8130、标准差为 0.0212、范围为 0.7650 至 0.8500，平均时延均值为 33.7507 秒、标准差为 1.8524 秒、范围为 29.6979 至 37.0449 秒。失败以缓冲错误和超时为主，分别占全部失败的 58.47% 与 35.12%，网络拥塞仅占 6.42%，重复编号、无路径与孤立无线节点错误均为零。节点选择频率与均匀分布的偏差很小，但节点结果差异显著，n8、n3 与 n5 等弱节点的成功率明显低于 n1、n6 与 n4，说明随机策略的波动与性能上限由节点资源异构性和随机指派造成的排队分布共同决定。成功率与平均时延分别刻画任务完成数量与成功任务的服务代价，二者的联合分析构成了对随机策略的完整评价。
