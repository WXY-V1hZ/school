# 异构边缘节点上的随机任务卸载

## 实验概述

等概率卸载使各节点接收的任务数在期望上相同。实验通过固定网络和任务序列、改变随机种子，检验这种分配方式下的任务成功率与平均时延，并考察节点间的性能差异和主要失败原因。

## 实验方法

### 候选节点与随机决策

RayCloudSim 场景包含 10 个计算节点，最大计算频率从 5 到 28，缓冲容量从 55 到 361。每轮使用同一批 400 个任务，种子取 0 至 29。各轮使用独立初始化的伪随机数生成器，任务属性与到达顺序保持不变。

排除仅支持无线通信和最大计算频率非正的节点后，得到候选集合 $\mathcal C$。对每个任务 $i$，目标节点 $A_i$ 满足

$$
\Pr(A_i=j)=\frac{1}{|\mathcal C|},\qquad j\in\mathcal C.
$$

本场景中每个节点的选择概率为 0.1。策略记录任务编号和目标节点，使传输途中失败的任务也能计入相应节点的分配次数。

<details>
<summary>随机卸载决策的分段实现</summary>

```python
from policies.base_policy import BasePolicy

import random

class DemoRandom(BasePolicy):
    """随机卸载策略：从场景中的全部计算节点里等概率选择一个目标节点。"""

    def __init__(self, seed=None):
        super().__init__()
        self.rng = random.Random(seed)
        self.node_choice_count = {}
        self.decision_log = []
```

筛选条件只涉及通信类型和计算能力，节点忙闲状态不改变入选概率。

```python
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
```

随机抽样后同时更新节点计数和任务去向，以便按任务编号关联结果。

```python
    def act(self, env, task):
        compute_nodes = self._get_compute_nodes(env)
        if not compute_nodes:
            raise RuntimeError("场景中不存在可用的计算节点，无法执行随机卸载")

        dst_node = self.rng.choice(compute_nodes)
        self.node_choice_count[dst_node.node_id] = (
            self.node_choice_count.get(dst_node.node_id, 0) + 1
        )
        self.decision_log.append((task.task_id, dst_node.node_id))
        return dst_node.node_id
```

</details>

### 成功率与时延

每轮按生成时刻提交全部任务，直至每个任务都有最终状态。设 $N$ 为日志中的任务数，$S$ 为状态码等于零的任务集合，$W_i$ 为从生成到开始执行的时间，$X_i$ 为执行时间。成功率和成功任务的平均时延为

$$
P=\frac{|S|}{N},\qquad \bar T=\frac{1}{|S|}\sum_{i\in S}(W_i+X_i).
$$

日志中的 $W_i$ 已包含传输时间 $U_i$，纯排队时间为 $W_i-U_i$。失败任务计入成功率的分母，不参与时延平均。各轮指标等权汇总，波动用样本标准差表示。失败类型按逐任务日志计数，避免同一时刻出现多个失败时遗漏异常。

<details>
<summary>单轮指标与节点归因的分段实现</summary>

```python
class SuccessRate(object):
    def __init__(self) -> None:
        pass

    def eval(self, info) -> float:
        n = 0
        m = len(info)
        for _, val in info.items():
            if val[0] == 0:
                n += 1
        return n / m
```

平均时延只累加成功任务的等待时间和执行时间。

```python
class AvgLatency(object):
    def __init__(self) -> None:
        pass

    def eval(self, info) -> float:
        latencies = []
        for _, val in info.items():
            if val[0] == 0:
                task_wait_time, task_exe_time = val[1][1], val[1][2]
                latencies.append(task_wait_time + task_exe_time)
        return sum(latencies) / len(latencies)
```

六类错误使用固定名称，便于比较不同轮次。

```python
ERROR_TYPES = [
    "DuplicateTaskIdError",
    "NetworkXNoPathError",
    "IsolatedWirelessNode",
    "NetCongestionError",
    "InsufficientBufferError",
    "TimeoutError",
]

task_info = env.logger.task_info
if len(task_info) == 0:
    success_rate = 0.0
    avg_latency = float("nan")
    n_success = 0
else:
    success_rate = SuccessRate().eval(task_info)
    n_success = sum(1 for val in task_info.values() if val[0] == 0)
    avg_latency = AvgLatency().eval(task_info) if n_success > 0 else float("nan")
```

成功记录用于分解时延，失败记录按错误名称计数。

```python
success_info = [val[1] for val in task_info.values() if val[0] == 0]
logged_failure_counts = {}
for val in task_info.values():
    if val[0] != 0:
        error_name = val[1][0]
        logged_failure_counts[error_name] = (
            logged_failure_counts.get(error_name, 0) + 1
        )
error_counts = {
    error_type: logged_failure_counts.get(error_type, 0)
    for error_type in ERROR_TYPES
}
```

没有成功样本时，各时延分量均记为缺失值。

```python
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
```

分配次数在查询执行结果之前累计，因此包含失败任务。

```python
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
```

节点成功率以分配次数为分母，平均时延以成功次数为分母。

```python
for record in node_outcomes.values():
    record["success_rate"] = record["successes"] / record["attempts"]
    record["avg_latency"] = (
        record["latency_sum"] / record["successes"]
        if record["successes"] > 0 else float("nan")
    )
```

</details>

### 节点统计与跨轮汇总

节点成功率以该节点累计成功次数除以累计分配次数。节点时延按该节点成功任务数加权。全网时延分量则先在每轮成功任务内求均值，再对 30 轮取算术平均。

<details>
<summary>多轮统计的分段实现</summary>

```python
import math
import statistics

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
```

各轮成功率与时延分别汇总，错误次数同时保留总量与每轮均值。

```python
success_stats = summarize([r["success_rate"] for r in runs])
latency_stats = summarize([r["avg_latency"] for r in runs])

error_totals = {et: sum(r["error_counts"][et] for r in runs)
                for et in ERROR_TYPES}
error_means = {et: error_totals[et] / len(runs) for et in ERROR_TYPES}

node_choice_totals = {}
for run in runs:
    for node_id, count in run["node_choice_count"].items():
        node_choice_totals[node_id] = node_choice_totals.get(node_id, 0) + count
```

同一节点的成功数和时延总和跨轮累加，避免小样本轮次获得过高权重。

```python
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
```

节点指标由累计值计算，全网时延分量则对各轮均值等权平均。

```python
for agg in node_outcome_totals.values():
    agg["success_rate"] = agg["successes"] / agg["attempts"]
    agg["avg_latency"] = (
        agg["latency_sum"] / agg["successes"]
        if agg["successes"] > 0 else float("nan")
    )

component_keys = ["trans_time_mean", "wait_time_mean", "exe_time_mean"]
component_means = {
    key: statistics.fmean(run["latency_components"][key] for run in runs)
    for key in component_keys
}
```

</details>

## 实验结果与分析

### 随机决策造成的波动

| 指标 | 均值 | 样本标准差 | 中位数 | 最小值 | 最大值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 成功率（%） | 81.30 | 2.12 | 81.50 | 76.50 | 85.00 |
| 成功任务平均时延（秒） | 33.7507 | 1.8524 | 33.9654 | 29.6979 | 37.0449 |

![图 1 各随机种子下的成功率与平均时延](output/metrics_by_run.png)

在相同的 400 个任务中，成功数最少为 306，最多为 340，相差 34 个。各轮平均时延的极差为 7.3471 秒。种子编号仅标识不同的分配序列，曲线的起伏反映抽样差异。

![图 2 成功率和平均时延的分布及两者的联合散点](output/metric_distributions.png)

成功任务平均经历 1.5234 秒传输、12.7125 秒纯排队和 19.5149 秒执行。排队与执行合计约占总时延的 95.5%。散点图中成功率接近的运行仍有不同的平均时延，因为完成任务的数量相近时，其目标节点和排队时间仍可能不同。

### 失败集中在哪些环节

![图 3 各类失败总量和每轮构成](output/error_analysis.png)

| 失败类型 | 累计次数 | 每轮均值 | 占全部失败的比例 |
| --- | ---: | ---: | ---: |
| 缓冲不足 | 1312 | 43.73 | 58.47% |
| 超时 | 788 | 26.27 | 35.12% |
| 网络拥塞 | 144 | 4.80 | 6.42% |

共记录 12000 次卸载，其中 9756 次成功、2244 次失败。缓冲不足与超时合计 2100 次，占全部失败的 93.58%。重复任务编号、路径不可达与无线节点孤立均未出现。该负载下，随机策略的主要损失集中于任务接纳和等待环节。

### 分配次数与节点性能

![图 4 各节点累计分配次数及均匀选择期望值](output/node_selection.png)

每个节点的期望分配次数为 1200，实测范围为 1167 至 1241，最大相对偏差为 3.42%。分配次数接近并不意味着计算负荷与节点处理能力匹配。

![图 5 按目标节点统计的成功率和成功任务平均时延](output/node_performance.png)

| 节点 | 分配次数 | 成功次数 | 成功率 | 平均时延（秒） |
| --- | ---: | ---: | ---: | ---: |
| n0 | 1208 | 1089 | 90.15% | 14.44 |
| n1 | 1241 | 1210 | 97.50% | 27.52 |
| n2 | 1177 | 1078 | 91.59% | 39.67 |
| n3 | 1207 | 774 | 64.13% | 39.43 |
| n4 | 1216 | 1158 | 95.23% | 19.57 |
| n5 | 1167 | 829 | 71.04% | 54.87 |
| n6 | 1186 | 1159 | 97.72% | 20.72 |
| n7 | 1206 | 929 | 77.03% | 18.23 |
| n8 | 1201 | 543 | 45.21% | 93.32 |
| n9 | 1191 | 987 | 82.87% | 47.68 |

n0 与 n8 的分配次数仅相差 7 次，n0 却多完成 546 个任务。n8 的缓冲容量为 322，高于 n0 的 87，但其最大计算频率只有 5，成功任务的平均时延约为 n0 的 6.46 倍。n1 的成功率高于 n0，平均时延也更长。节点之间同时存在算力、缓冲和路径差异，不能将这些差距全部归因于单一资源。

## 结论

固定任务序列下，随机卸载的平均成功率为 81.30%，成功任务平均时延为 33.7507 秒。各节点获得的任务数接近均匀分配，但成功率与时延差异明显。缓冲不足和超时占失败总数的 93.58%，说明仅均衡任务数量不足以控制异构节点上的排队和接纳损失。
