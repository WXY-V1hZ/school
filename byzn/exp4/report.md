# 1 实验概述

## 1.1 实验目标与任务

本实验是《边缘智能计算》实验四，目标是在 RayCloudSim 的离散事件仿真环境中实现一个继承 `policies.base_policy.BasePolicy` 的启发式卸载策略 `DemoHere`，并在与实验三随机策略完全相同的场景、数据集和随机种子下比较任务成功率与平均响应时延。实验三的随机策略从 10 个计算节点中均匀抽取目标节点，其 30 次运行的平均成功率为 0.8130，平均时延为 33.7507 秒；本实验要求在这两个指标上同时超过该基线。原始模板见 [RayCloudSim-main/exp4.py](../RayCloudSim-main/exp4.py) 与 [RayCloudSim-main/policy4.py](../RayCloudSim-main/policy4.py)，实验任务说明见 [TASK.md](TASK.md)。

## 1.2 场景、数据与评价口径

场景文件 [config_3.json](../RayCloudSim-main/examples/scenarios/configs/config_3.json) 包含 10 个计算节点和 25 条双向链路，链路带宽统一为 100，基础时延为 0；节点 CPU 频率分别为 28、20、15、9、25、9、24、20、5、12，任务缓冲大小为 87、285、361、66、139、143、215、55、322、196 比特。任务数据 [demo3_dataset.csv](../RayCloudSim-main/examples/dataset/demo3_dataset.csv) 共 400 条，生成时刻覆盖 0 到 985，任务大小为 10 到 100 比特，每比特周期数为 1 到 10，传输速率为 20 到 80，DDL 为 50 到 100，其中 31 条任务的源节点与目的节点相同。评价口径沿用 RayCloudSim 的 `SuccessRate` 与 `AvgLatency`，前者是成功任务数除以全部任务数，后者是所有成功任务的 `wait_time + exe_time` 均值。需要特别指出，`Task.allocate` 中的 `wait_time` 已经包含传输时间，因此响应时延可以分解为传输时间、纯排队等待和执行时间三部分，后续分析按这一口径展开。相关实现见 [task.py](../RayCloudSim-main/core/task.py) 与 [metrics.py](../RayCloudSim-main/eval/metrics/metrics.py)。

## 1.3 对比协议与可复现性

为了避免环境差异，随机策略与启发式策略在同一个运行器 [run_experiments.py](code/run_experiments.py) 中依次执行，使用同一份场景、同一份任务文件和同一组种子 0 到 29。随机策略通过 `importlib.util.spec_from_file_location` 从 [exp3/code/policy3.py](../exp3/code/policy3.py) 显式加载，避免与 RayCloudSim 根目录的同名模板冲突。运行器把每次运行的 `success_rate`、`avg_latency`、六类错误计数和墙钟时间写入 [comparison_runs.csv](output/comparison_runs.csv)，把聚合结果、确定性标记、消融结果与实验三基线的逐种子核对写入 [comparison_summary.json](output/comparison_summary.json)。实验三的随机基线文件为 [random_runs.csv](../exp3/output/random_runs.csv)。复现命令为在 `/home/v1hz/Projects/school/byzn` 下依次执行 `uv run python exp4/code/exp4.py`、`uv run python exp4/code/run_experiments.py` 和 `uv run python exp4/code/visualize.py`。本次 30 个随机种子与实验三基线逐种子完全一致，成功率与时延的最大绝对差均为 0；启发式策略在 30 个种子下的结果签名完全一致，重复运行也逐任务一致，因此后文把启发式结果作为确定值报告，而随机策略报告均值、标准差与范围。

# 2 实验方法

## 2.1 系统模型与决策目标

设可执行任务的计算节点集合为 $V$，任务 $t$ 的大小为 $s_t$ 比特，每比特周期数为 $c_t$，传输速率为 $r_t$，截止期为 $d_t$，节点 $j$ 的 CPU 频率为 $f_j$。任务从源节点 $i$ 到节点 $j$ 的传输时间为

$$
T_{ij}=\sum_{e\in path(i,j)} L_e+\frac{|path(i,j)|\,s_t}{r_t},
$$

其中 $L_e$ 是链路基础时延，$|path(i,j)|$ 是跳数。当前场景的基础时延为 0，链路带宽为 100，因此传输时间主要由跳数与任务传输速率决定。任务在节点 $j$ 上的执行时间为

$$
E_{ij}=\left\lceil \frac{s_t c_t}{f_j}\right\rceil .
$$

若节点已被占用，任务按到达顺序进入 FIFO 队列，设其排队等待为 $Q_{ij}$，则完成时延为 $C_{ij}=T_{ij}+Q_{ij}+E_{ij}$。策略的决策目标是先最大化成功任务数，再最小化成功任务的平均 $C_{ij}$。约束来自两处：任务在排队期间必须放入节点缓冲区，若剩余缓冲小于任务大小则触发 `InsufficientBufferError`；任务在排队期间的 `wait_time` 等于排队时长加传输时间，若超过 DDL 则触发 `TimeoutError`。仿真器的 `free_cpu_freq` 只有 0 与最大频率两种取值，同一节点一次只执行一个任务，因此节点状态本身只反映当前任务，无法直接看到已经分配但尚未到达或仍在排队的任务，这正是启发式需要用预约时间线补足的信息。另一个关键细节是完成监控进程按整数时刻轮询，CPU 的实际释放时刻是 `floor(finish) + 1` 而不是任务完成时刻本身，若忽略这一点会系统性低估排队时间。相关实现见 [env.py](../RayCloudSim-main/core/env.py) 与 [infrastructure.py](../RayCloudSim-main/core/infrastructure.py)。

## 2.2 启发式策略设计

### 2.2.1 总体流程与设计原则

策略在每个任务到达时枚举全部可用计算节点，对每个候选节点估计传输时间、排队等待、执行时间、缓冲余量与 DDL 可行性，先剔除不可行候选，再在可行候选中选择预计完成时延最小者。若所有候选都不可行，则退化为在全体候选中按完成时延选择，保证策略始终能返回一个合法节点。所有比较都使用确定性键，不使用随机数，因此同一任务序列下的决策完全可复现。总体流程如下。

```mermaid
flowchart TD
    A[任务到达，读取源节点、大小、周期数、速率与 DDL] --> B[枚举可用计算节点]
    B --> C[计算最短路跳数与传输时延]
    C --> D[根据预约记录重建该节点的时间线]
    D --> E[计算排队等待、完成时延与缓冲余量]
    E --> F{当前任务缓冲与 DDL 可行?}
    F -- 否 --> G[剔除候选并记录拒绝原因]
    F -- 是 --> H{新增预约是否造成附带溢出或超时?}
    H -- 是 --> G
    H -- 否 --> I[保留为可行候选]
    G --> J{还有候选?}
    I --> J
    J -- 是 --> C
    J -- 否 --> K{存在可行候选?}
    K -- 是 --> L[按完成时延、CPU、缓冲、节点号确定性选择]
    K -- 否 --> M[退化为全体候选中按完成时延选择]
    L --> N[登记预约并返回节点]
    M --> N
```

### 2.2.2 预约时间线与时延估计

策略为每个节点维护一组尚未完成的预约记录，每条记录包含任务编号、预计到达时刻、任务大小、执行时间、传输时间与 DDL。任务完成与否以 `env.logger.task_info` 为准，`_purge_finished` 在每次决策前清理已经记录完成的任务，避免预约表随时间漂移。对于当前正在执行的任务，策略用该任务的真实 `wait_time` 与决策时刻反推开始时刻，再计算完成时刻，并按 `floor(finish) + 1` 得到 CPU 释放时刻。对于排队中的预约，策略按 `(arrival, task_id)` 排序，而不是按决策顺序排序，因为后决策但传输更短的任务可能先到达，SimPy 的 FIFO 队列按到达顺序服务；同一到达时刻再用任务编号打破平局，保证确定性。随后以释放时刻为游标依次推进，得到每个预约的预计开始与完成时刻。核心代码如下。

```python
def _node_schedule(self, env, node, now, extra=None):
    """根据本节点尚未完成的预约，推算当前执行任务与排队时间线。"""
    info = env.logger.task_info
    records = [r for r in self._reservations.get(node.node_id, [])
               if r["task_id"] not in info]
    if extra is not None:
        records.append(extra)

    active = None
    if node.free_cpu_freq <= 0 and node.active_tasks:
        active = node.active_tasks[0]

    # Env 的 monitor 进程按整数时刻轮询完成任务，因此 CPU 实际释放时刻为
    # floor(完成时刻) + 1，而不是任务本身的完成时刻。
    if active is None:
        base_free_at = now
    else:
        decision_time = self._task_meta.get(active.task_id, now)
        start_time = decision_time + max(active.wait_time, 0.0)
        finish = start_time + active.exe_time
        base_free_at = max(now, math.floor(finish) + 1)

    pending = [r for r in records
               if active is None or r["task_id"] != active.task_id]
    # FIFO 顺序由到达时刻决定，同一时刻到达按任务编号保持确定性
    pending.sort(key=lambda r: (r["arrival"], r["task_id"]))

    cursor = base_free_at
    schedule = []
    for record in pending:
        start = max(cursor, record["arrival"])
        finish = start + record["exe"]
        schedule.append((record, start, finish))
        cursor = math.floor(finish) + 1

    return active, base_free_at, schedule
```

### 2.2.3 缓冲、DDL 与附带影响过滤

对当前任务，策略先判断它是否真的需要排队。若预计开始时刻等于到达时刻，任务会立即执行，仿真器不会检查 DDL，也不会在缓冲区中停留，因此缓冲与 DDL 约束都不构成阻塞；若任务需要排队，则要求节点在任务到达前的剩余缓冲不小于任务大小，并要求传输时间加排队等待不超过 DDL。更关键的是附带影响检查：新增一条预约可能占用缓冲，使已经预约但尚未到达的后续任务溢出，或把它们的开始时刻推后到超过 DDL。`_check_collateral` 会遍历新增预约之后的全部未来记录，按到达顺序累计尚未开始执行的预约所占缓冲，并重新检查每个未来记录的 DDL。只有当前任务与所有未来记录都可行时，候选才被保留。核心代码如下。

```python
@staticmethod
def _check_collateral(schedule, now, max_buffer_size,
                      check_buffer=True, check_ddl=True):
    """检查新增预约是否会让尚未到达的任务缓冲溢出或超时。"""
    for idx, (record, start, finish) in enumerate(schedule):
        # 已经到达并进入缓冲区的任务不受后续新任务影响
        if record["arrival"] < now - 1e-9:
            continue
        if check_buffer:
            occupied = 0
            for prev, prev_start, _ in schedule[:idx]:
                if prev["arrival"] < record["arrival"] - 1e-9 or (
                        abs(prev["arrival"] - record["arrival"]) <= 1e-9
                        and prev["task_id"] < record["task_id"]):
                    if prev_start > record["arrival"] + 1e-9:
                        occupied += prev["size"]
            if occupied + record["size"] > max_buffer_size + 1e-9:
                return False
        if check_ddl and start > record["arrival"] + 1e-9:
            if record["trans"] + (start - record["arrival"]) > record["ddl"]:
                return False
    return True
```

在候选评估阶段，策略同时计算当前任务的 `buffer_free`、`queued`、`buffer_ok`、`ddl_ok` 与 `collateral_ok`，并把结果传给选择函数。关键评估与选择代码如下，完整实现见 [policy4.py](code/policy4.py)。

```python
def _evaluate_node(self, env, node, task, now, trans_time):
    """估计候选节点的排队、缓冲与完成时延。"""
    arrival = now + trans_time
    exe_time = self._exe_time(task, node)
    record = {
        "task_id": task.task_id, "node_id": node.node_id,
        "arrival": arrival, "size": task.task_size, "exe": exe_time,
        "trans": trans_time, "ddl": task.ddl,
    }
    _, base_free_at, schedule = self._node_schedule(
        env, node, now, extra=record)

    chosen = None
    for item in schedule:
        if item[0]["task_id"] == task.task_id:
            chosen = item
            break
    record, start, _ = chosen
    queue_wait = max(0.0, start - arrival)

    occupied = 0
    for prev, prev_start, _ in schedule:
        if prev is record:
            break
        if prev_start > arrival + 1e-9:
            occupied += prev["size"]
    buffer_free = node.task_buffer.max_size - occupied
    queued = queue_wait > 1e-9

    buffer_ok = (not queued) or (buffer_free >= task.task_size)
    ddl_ok = (not queued) or (trans_time + queue_wait <= task.ddl)
    collateral_ok = self._check_collateral(
        schedule, now, node.task_buffer.max_size,
        check_buffer=self.mode in ("full", "no_ddl"),
        check_ddl=self.mode in ("full", "no_buffer"),
    )

    return {
        "node_id": node.node_id, "node": node,
        "trans_time": trans_time, "arrival": arrival,
        "queue_wait": queue_wait, "exe_time": exe_time,
        "completion": trans_time + queue_wait + exe_time,
        "raw_completion": trans_time + exe_time,
        "buffer_free": buffer_free, "queued": queued,
        "buffer_ok": buffer_ok, "ddl_ok": ddl_ok,
        "collateral_ok": collateral_ok,
    }


def _choose_latency_aware(self, candidates, task):
    """按预计完成时延最小选择，按模式加入缓冲与 DDL 可行性过滤。"""
    check_buffer = self.mode in ("full", "no_ddl")
    check_ddl = self.mode in ("full", "no_buffer")
    feasible = []
    for cand in candidates:
        if check_buffer and not cand["buffer_ok"]:
            self.rejection_stats["buffer_reject"] += 1
            continue
        if check_ddl and not cand["ddl_ok"]:
            self.rejection_stats["ddl_reject"] += 1
            continue
        if not cand["collateral_ok"]:
            self.rejection_stats["collateral_reject"] += 1
            continue
        feasible.append(cand)

    pool = feasible if feasible else candidates
    use_raw = self.mode == "latency_only"

    def key(cand):
        completion = (cand["raw_completion"] if use_raw
                      else cand["completion"])
        return (completion, -cand["node"].max_cpu_freq,
                -cand["buffer_free"], cand["node_id"])

    return min(pool, key=key)


def act(self, env, task):
    now = env.now
    self._purge_finished(env)
    compute_nodes = self._get_compute_nodes(env)
    candidates = []
    for node in compute_nodes:
        trans_time = self._trans_time(env, task.src_name, node.name, task)
        candidates.append(
            self._evaluate_node(env, node, task, now, trans_time))

    if self.mode == "max_cpu":
        chosen = self._choose_max_cpu(candidates, task)
    else:
        chosen = self._choose_latency_aware(candidates, task)

    node = chosen["node"]
    self.node_choice_count[node.node_id] = (
        self.node_choice_count.get(node.node_id, 0) + 1)
    record = {
        "task_id": task.task_id, "node_id": node.node_id,
        "arrival": chosen["arrival"], "size": task.task_size,
        "exe": chosen["exe_time"], "trans": chosen["trans_time"],
        "ddl": task.ddl,
    }
    self._reservations.setdefault(node.node_id, []).append(record)
    self._task_meta[task.task_id] = now
    self.decision_log.append((task.task_id, node.node_id))
    self.decisions.append({
        "task_id": task.task_id, "node_id": node.node_id,
        "trans_time": chosen["trans_time"],
        "queue_wait": chosen["queue_wait"],
        "exe_time": chosen["exe_time"],
        "completion_est": chosen["completion"],
        "buffer_free": chosen["buffer_free"],
        "queued": chosen["queued"],
    })
    return node.node_id
```

### 2.2.4 选择规则与确定性

在可行候选中，策略按 `(completion, -max_cpu_freq, -buffer_free, node_id)` 取最小。完成时延是主键，CPU 频率、缓冲余量与节点编号只用于同分时的确定性打破平局，因此不存在随机抽样。`latency_only` 模式改用不含排队的 `raw_completion`，用于观察“只看传输与执行”会带来什么后果；`max_cpu` 模式只按最大 CPU 频率选择，用于观察容量贪心的上限。`full` 模式同时启用缓冲与 DDL 过滤，并始终执行附带影响检查。该选择规则把“快”和“稳”放在同一个可比的时间尺度上：完成时延反映快慢，过滤条件反映稳不稳，平局规则保证可复现。

### 2.2.5 启发式策略完整实现

```python
import math

from policies.base_policy import BasePolicy


class DemoHere(BasePolicy):
    """时延感知的负载均衡启发式卸载策略。

    mode 用于消融实验：
      - "full"      : 传输时延 + 队列等待 + 执行时间 + 缓冲可行性 + DDL 可行性
      - "no_guard"  : 保留队列感知，但去掉缓冲与 DDL 可行性过滤
      - "no_ddl"    : 去掉 DDL 可行性过滤
      - "no_buffer" : 去掉缓冲余量过滤
      - "latency_only": 只估计传输与执行时间，忽略队列、缓冲与 DDL
      - "max_cpu"   : 仅选择最大 CPU 频率节点（最大 CPU 贪心基线）
    """

    def __init__(self, mode="full"):
        super().__init__()
        self.mode = mode

        # 决策与统计记录，便于实验分析
        self.node_choice_count = {}
        self.decision_log = []
        self.decisions = []

        # 每个节点上由本策略分配、尚未完成的预约记录
        self._reservations = {}
        # 任务决策时刻，用于反推正在执行任务的已运行时间
        self._task_meta = {}
        # 拓扑最短路的跳数与基础时延缓存
        self._path_cache = {}
        # 消融分析：各可行性过滤的拒绝次数
        self.rejection_stats = {
            "buffer_reject": 0,
            "ddl_reject": 0,
            "collateral_reject": 0,
        }

    @staticmethod
    def _get_compute_nodes(env):
        """筛选可执行任务的计算节点，排除仅无线节点与无 CPU 节点。"""
        nodes = []
        for node in env.scenario.get_nodes().values():
            if getattr(node, "flag_only_wireless", False):
                continue
            if getattr(node, "max_cpu_freq", 0) <= 0:
                continue
            nodes.append(node)
        return nodes

    def _path_info(self, env, src_name, dst_name):
        """返回最短路上的链路数与基础时延，结果按节点对缓存。"""
        key = (src_name, dst_name)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached
        if src_name == dst_name:
            info = (0, 0.0)
        else:
            links = env.scenario.infrastructure.get_shortest_links(
                src_name, dst_name)
            hops = 0
            base_latency = 0.0
            for link in links:
                hops += 1
                # 无线跳以元组表示，其基础时延在当前模型中为 0
                if not isinstance(link, tuple):
                    base_latency += link.base_latency
            info = (hops, base_latency)
        self._path_cache[key] = info
        return info

    def _trans_time(self, env, src_name, dst_name, task):
        """按 Env 的传输模型估计传输时间。"""
        hops, base_latency = self._path_info(env, src_name, dst_name)
        return base_latency + hops * task.task_size / task.trans_bit_rate

    @staticmethod
    def _exe_time(task, node):
        """按 Env 的执行模型估计执行时间。"""
        return math.ceil(
            task.task_size * task.cycles_per_bit / node.max_cpu_freq)

    def _purge_finished(self, env):
        """用 logger 的逐任务完成记录清理已经结束的预约，抑制模型漂移。"""
        finished = env.logger.task_info
        if not finished:
            return
        for node_id, records in self._reservations.items():
            self._reservations[node_id] = [
                r for r in records if r["task_id"] not in finished
            ]

    def _node_schedule(self, env, node, now, extra=None):
        """根据本节点尚未完成的预约，推算当前执行任务与排队时间线。

        extra 为待评估任务构造的临时预约记录。
        返回 (active_task, base_free_at, schedule)。
        schedule 中每一项为 (预约记录, 预计开始时刻, 预计完成时刻)。
        """
        info = env.logger.task_info
        records = [r for r in self._reservations.get(node.node_id, [])
                   if r["task_id"] not in info]
        if extra is not None:
            records.append(extra)

        active = None
        if node.free_cpu_freq <= 0 and node.active_tasks:
            active = node.active_tasks[0]

        # 正在执行的任务用真实 wait_time 与决策时刻锚定其释放时刻。
        # Env 的 monitor 进程按整数时刻轮询完成任务，因此 CPU 实际释放时刻为
        # floor(完成时刻) + 1，而不是任务本身的完成时刻。
        if active is None:
            base_free_at = now
        else:
            decision_time = self._task_meta.get(active.task_id, now)
            start_time = decision_time + max(active.wait_time, 0.0)
            finish = start_time + active.exe_time
            base_free_at = max(now, math.floor(finish) + 1)

        pending = [r for r in records
                   if active is None or r["task_id"] != active.task_id]
        # FIFO 顺序由到达时刻决定，同一时刻到达按任务编号保持确定性
        pending.sort(key=lambda r: (r["arrival"], r["task_id"]))

        cursor = base_free_at
        schedule = []
        for record in pending:
            start = max(cursor, record["arrival"])
            finish = start + record["exe"]
            schedule.append((record, start, finish))
            cursor = math.floor(finish) + 1

        return active, base_free_at, schedule

    @staticmethod
    def _check_collateral(schedule, now, max_buffer_size,
                          check_buffer=True, check_ddl=True):
        """检查新增预约是否会让尚未到达的任务缓冲溢出或超时。"""
        for idx, (record, start, finish) in enumerate(schedule):
            # 已经到达并进入缓冲区的任务不受后续新任务影响
            if record["arrival"] < now - 1e-9:
                continue
            if check_buffer:
                occupied = 0
                for prev, prev_start, _ in schedule[:idx]:
                    if prev["arrival"] < record["arrival"] - 1e-9 or (
                            abs(prev["arrival"] - record["arrival"]) <= 1e-9
                            and prev["task_id"] < record["task_id"]):
                        if prev_start > record["arrival"] + 1e-9:
                            occupied += prev["size"]
                if occupied + record["size"] > max_buffer_size + 1e-9:
                    return False
            if check_ddl and start > record["arrival"] + 1e-9:
                if record["trans"] + (start - record["arrival"]) > record["ddl"]:
                    return False
        return True

    def _evaluate_node(self, env, node, task, now, trans_time):
        """估计候选节点的排队、缓冲与完成时延。"""
        arrival = now + trans_time
        exe_time = self._exe_time(task, node)
        record = {
            "task_id": task.task_id,
            "node_id": node.node_id,
            "arrival": arrival,
            "size": task.task_size,
            "exe": exe_time,
            "trans": trans_time,
            "ddl": task.ddl,
        }
        _, base_free_at, schedule = self._node_schedule(
            env, node, now, extra=record)

        # 找到当前任务在时间线中的位置
        chosen = None
        for item in schedule:
            if item[0]["task_id"] == task.task_id:
                chosen = item
                break
        record, start, _ = chosen
        queue_wait = max(0.0, start - arrival)

        # 当前任务到达前的缓冲占用
        occupied = 0
        for prev, prev_start, _ in schedule:
            if prev is record:
                break
            if prev_start > arrival + 1e-9:
                occupied += prev["size"]
        buffer_free = node.task_buffer.max_size - occupied
        queued = queue_wait > 1e-9

        buffer_ok = (not queued) or (buffer_free >= task.task_size)
        ddl_ok = (not queued) or (trans_time + queue_wait <= task.ddl)
        collateral_ok = self._check_collateral(
            schedule, now, node.task_buffer.max_size,
            check_buffer=self.mode in ("full", "no_ddl"),
            check_ddl=self.mode in ("full", "no_buffer"),
        )

        return {
            "node_id": node.node_id,
            "node": node,
            "trans_time": trans_time,
            "arrival": arrival,
            "queue_wait": queue_wait,
            "exe_time": exe_time,
            "completion": trans_time + queue_wait + exe_time,
            "raw_completion": trans_time + exe_time,
            "buffer_free": buffer_free,
            "queued": queued,
            "buffer_ok": buffer_ok,
            "ddl_ok": ddl_ok,
            "collateral_ok": collateral_ok,
        }

    def _choose_max_cpu(self, candidates, task):
        """最大 CPU 贪心基线：只按 CPU 频率选择，容量相同时比较缓冲余量。"""
        return min(
            candidates,
            key=lambda c: (
                -c["node"].max_cpu_freq,
                -c["node"].task_buffer.free_size,
                c["node_id"],
            ),
        )

    def _choose_latency_aware(self, candidates, task):
        """按预计完成时延最小选择，按模式加入缓冲与 DDL 可行性过滤。"""
        check_buffer = self.mode in ("full", "no_ddl")
        check_ddl = self.mode in ("full", "no_buffer")

        feasible = []
        for cand in candidates:
            if check_buffer and not cand["buffer_ok"]:
                self.rejection_stats["buffer_reject"] += 1
                continue
            if check_ddl and not cand["ddl_ok"]:
                self.rejection_stats["ddl_reject"] += 1
                continue
            if not cand["collateral_ok"]:
                self.rejection_stats["collateral_reject"] += 1
                continue
            feasible.append(cand)

        # 全部候选都不可行时退化为按完成时延与缓冲余量选择
        pool = feasible if feasible else candidates
        use_raw = self.mode == "latency_only"

        def key(cand):
            # 完成时延最小优先；同分时偏向 CPU 更强、缓冲更充裕、编号更小的节点
            completion = (cand["raw_completion"] if use_raw
                          else cand["completion"])
            return (
                completion,
                -cand["node"].max_cpu_freq,
                -cand["buffer_free"],
                cand["node_id"],
            )

        return min(pool, key=key)

    def act(self, env, task):
        now = env.now
        self._purge_finished(env)

        compute_nodes = self._get_compute_nodes(env)
        if not compute_nodes:
            raise RuntimeError("场景中不存在可用的计算节点，无法执行启发式卸载")

        candidates = []
        for node in compute_nodes:
            trans_time = self._trans_time(
                env, task.src_name, node.name, task)
            candidates.append(
                self._evaluate_node(env, node, task, now, trans_time))

        if self.mode == "max_cpu":
            chosen = self._choose_max_cpu(candidates, task)
        else:
            chosen = self._choose_latency_aware(candidates, task)

        node = chosen["node"]
        self.node_choice_count[node.node_id] = (
            self.node_choice_count.get(node.node_id, 0) + 1)

        # 登记预约，供后续决策估计队列与缓冲占用
        record = {
            "task_id": task.task_id,
            "node_id": node.node_id,
            "arrival": chosen["arrival"],
            "size": task.task_size,
            "exe": chosen["exe_time"],
            "trans": chosen["trans_time"],
            "ddl": task.ddl,
        }
        self._reservations.setdefault(node.node_id, []).append(record)
        self._task_meta[task.task_id] = now

        self.decision_log.append((task.task_id, node.node_id))
        self.decisions.append({
            "task_id": task.task_id,
            "node_id": node.node_id,
            "trans_time": chosen["trans_time"],
            "queue_wait": chosen["queue_wait"],
            "exe_time": chosen["exe_time"],
            "completion_est": chosen["completion"],
            "buffer_free": chosen["buffer_free"],
            "queued": chosen["queued"],
        })

        return node.node_id
```

## 2.3 仿真驱动与指标采集

### 2.3.1 路径适配与原始模板改造

RayCloudSim 使用顶层绝对导入，并且内部按相对路径读取配置与数据，因此实验代码必须先把 RayCloudSim 根目录和本实验代码目录放进 `sys.path`，再把工作目录切换到 RayCloudSim 根目录。顺序上先插入 RayCloudSim 根目录，再插入 `exp4/code`，这样 `policy4` 解析到本实验的实现，而不是仓库根目录的同名模板。完整文件见 [exp4.py](code/exp4.py)，关键路径适配代码如下。

```python
import os
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_RAY_ROOT = _WORKSPACE_DIR / "RayCloudSim-main"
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
from policy4 import DemoHere
```

### 2.3.2 指标、错误与逐任务记录

仿真驱动沿用原始模板的任务注入方式：按数据文件中的生成时刻逐个构造 `Task`，在 `env.now == generated_time` 时调用策略的 `act` 得到目的节点并启动 `env.process`，其余时刻以 `env.run(until=until)` 推进。异常通过 `make_error_handler` 分类收集，六类错误分别是重复任务编号、无权路径、孤立无线节点、网络拥塞、缓冲不足与超时。仿真结束后以 `env.logger.task_info` 为准计算 `SuccessRate` 与 `AvgLatency`，并以同一份逐任务记录统计错误类型，保证“成功数加失败数等于 400”，避免异常捕获与 logger 记录不一致导致口径漂移。逐任务记录还保存传输时间、等待时间、执行时间与响应时延，节点结果按目标节点归因尝试次数、成功数、成功任务时延、分配比特数与错误构成，供后续分布与负载分析使用。关键代码如下。

```python
def run_simulation(policy, verbose=False,
                   config_file="examples/scenarios/configs/config_3.json",
                   dataset_file="examples/dataset/demo3_dataset.csv"):
    """运行一次完整仿真，返回指标、错误计数、逐任务记录与节点负载。"""
    started_at = time.perf_counter()
    error_lists = {
        "dup_task_id_error": [], "net_no_path_error": [],
        "isolated_wireless_node_error": [], "net_cong_error": [],
        "insufficient_buffer_error": [], "timeout_error": [],
    }
    error_handler = make_error_handler(error_lists)

    scenario = Scenario(config_file=config_file)
    env = Env(scenario, config_file="core/configs/env_config_null.json")
    env.logger.is_open = verbose

    data = pd.read_csv(dataset_file)
    simulated_tasks = list(data.iloc[:].values)
    n_tasks = len(simulated_tasks)

    until = 1
    for task_info in simulated_tasks:
        generated_time = task_info[1]
        task = Task(task_id=task_info[2], task_size=task_info[3],
                    cycles_per_bit=task_info[4], trans_bit_rate=task_info[5],
                    ddl=task_info[6], src_name=task_info[7],
                    task_name=task_info[0])
        while True:
            while env.done_task_info:
                env.done_task_info.pop(0)
            if env.now == generated_time:
                dst_id = policy.act(env, task)
                dst_name = env.scenario.node_id2name[dst_id]
                env.process(task=task, dst_name=dst_name)
                break
            try:
                env.run(until=until)
            except Exception as e:
                error_handler(e)
            until += 1

    while env.process_task_cnt < len(simulated_tasks):
        until += 1
        try:
            env.run(until=until)
        except Exception as e:
            error_handler(e)

    task_info = env.logger.task_info
    if len(task_info) == 0:
        success_rate, avg_latency, n_success = 0.0, float("nan"), 0
    else:
        success_rate = SuccessRate().eval(task_info)
        n_success = sum(1 for val in task_info.values() if val[0] == 0)
        avg_latency = (AvgLatency().eval(task_info)
                       if n_success > 0 else float("nan"))

    logged_failure_counts = {}
    for val in task_info.values():
        if val[0] != 0:
            error_name = val[1][0]
            logged_failure_counts[error_name] = (
                logged_failure_counts.get(error_name, 0) + 1)
    error_counts = {error_type: logged_failure_counts.get(error_type, 0)
                    for error_type in ERROR_TYPES}

    task_to_node = {task_id: node_id
                    for task_id, node_id in policy.decision_log}
    task_records = []
    for task_id, val in task_info.items():
        node_id = task_to_node.get(task_id)
        if val[0] == 0:
            trans_time, wait_time, exe_time = val[1]
            task_records.append({
                "task_id": task_id, "node_id": node_id, "success": True,
                "trans_time": trans_time, "wait_time": wait_time,
                "exe_time": exe_time, "latency": wait_time + exe_time,
            })
        else:
            task_records.append({
                "task_id": task_id, "node_id": node_id, "success": False,
                "error": val[1][0], "trans_time": None,
                "wait_time": None, "exe_time": None, "latency": None,
            })
```

### 2.3.3 仿真驱动完整实现

```python
import os
import sys
import time
from pathlib import Path

# 路径适配：先 RayCloudSim 根目录，再本实验代码目录，
# 确保导入的是 exp4/code/policy4.py 而不是仓库根目录的同名模板
_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_RAY_ROOT = _WORKSPACE_DIR / "RayCloudSim-main"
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
from policy4 import DemoHere

ERROR_TYPES = [
    "DuplicateTaskIdError",
    "NetworkXNoPathError",
    "IsolatedWirelessNode",
    "NetCongestionError",
    "InsufficientBufferError",
    "TimeoutError",
]


def make_error_handler(error_lists):
    """构造带本地错误计数列表的错误处理器，避免多次运行统计串扰。"""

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


def run_simulation(policy, verbose=False,
                   config_file="examples/scenarios/configs/config_3.json",
                   dataset_file="examples/dataset/demo3_dataset.csv"):
    """运行一次完整仿真，返回指标、错误计数、逐任务记录与节点负载。"""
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
    env.logger.is_open = verbose

    # 读取与实验三完全相同的任务数据
    data = pd.read_csv(dataset_file)
    simulated_tasks = list(data.iloc[:].values)
    n_tasks = len(simulated_tasks)

    # 按任务生成时刻依次注入仿真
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

    # 推进仿真直到全部任务成功或失败
    while env.process_task_cnt < len(simulated_tasks):
        until += 1
        try:
            env.run(until=until)
        except Exception as e:
            error_handler(e)

    # 两个核心指标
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

    # 以 logger 的逐任务记录为准统计错误，保证成功率与错误数守恒
    logged_failure_counts = {}
    for val in task_info.values():
        if val[0] != 0:
            error_name = val[1][0]
            logged_failure_counts[error_name] = (
                logged_failure_counts.get(error_name, 0) + 1)
    error_counts = {
        error_type: logged_failure_counts.get(error_type, 0)
        for error_type in ERROR_TYPES
    }

    # 逐任务记录：用于时延分布与节点负载分析
    task_to_node = {task_id: node_id for task_id, node_id in policy.decision_log}
    task_records = []
    for task_id, val in task_info.items():
        node_id = task_to_node.get(task_id)
        if val[0] == 0:
            trans_time, wait_time, exe_time = val[1]
            task_records.append({
                "task_id": task_id,
                "node_id": node_id,
                "success": True,
                "error": None,
                "trans_time": trans_time,
                "wait_time": wait_time,
                "exe_time": exe_time,
                "latency": wait_time + exe_time,
            })
        else:
            task_records.append({
                "task_id": task_id,
                "node_id": node_id,
                "success": False,
                "error": val[1][0],
                "trans_time": None,
                "wait_time": None,
                "exe_time": None,
                "latency": None,
            })

    success_info = [val[1] for val in task_info.values() if val[0] == 0]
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

    # 按目标节点归因：尝试次数、成功数、成功任务时延、错误构成与分配比特数
    node_outcomes = {}
    task_size_by_id = {row[2]: row[3] for row in simulated_tasks}
    for task_id, node_id in policy.decision_log:
        key = str(node_id)
        record = node_outcomes.setdefault(key, {
            "attempts": 0,
            "successes": 0,
            "latency_sum": 0.0,
            "assigned_bits": 0,
            "error_counts": {},
        })
        record["attempts"] += 1
        record["assigned_bits"] += task_size_by_id.get(task_id, 0)
        info = task_info.get(task_id)
        if info is None:
            continue
        if info[0] == 0:
            record["successes"] += 1
            record["latency_sum"] += info[1][1] + info[1][2]
        else:
            error_name = info[1][0]
            record["error_counts"][error_name] = (
                record["error_counts"].get(error_name, 0) + 1)
    for record in node_outcomes.values():
        record["success_rate"] = record["successes"] / record["attempts"]
        record["avg_latency"] = (
            record["latency_sum"] / record["successes"]
            if record["successes"] > 0 else float("nan"))

    result = {
        "policy": type(policy).__name__,
        "mode": getattr(policy, "mode", None),
        "seed": getattr(policy, "seed", None),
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
            str(k): v for k, v in sorted(policy.node_choice_count.items())},
        "node_outcomes": node_outcomes,
        "task_records": task_records,
        "decisions": getattr(policy, "decisions", []),
        "rejection_stats": getattr(policy, "rejection_stats", {}),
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


def main():
    policy = DemoHere()
    run_simulation(policy=policy, verbose=True)


if __name__ == "__main__":
    main()
```

## 2.4 统一对比运行器与可视化

### 2.4.1 随机策略导入与同协议主循环

运行器用 `importlib.util.spec_from_file_location` 按绝对路径加载实验三的 `DemoRandom`，模块名设为 `exp3_policy3`，避免与 RayCloudSim 根目录的 `policy3` 模板混淆。实验三的 `DemoRandom` 在构造时接收种子但没有把种子写回实例属性，因此运行器在创建后显式设置 `random_policy.seed = seed`，以便结果字典、CSV 与实验三基线逐种子核对。主循环对每个种子先运行随机策略，再运行 `DemoHere(mode="full")`，两者共享同一场景、同一任务文件与同一任务顺序。关键代码如下，完整文件见 [run_experiments.py](code/run_experiments.py)。

```python
_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_OUTPUT_DIR = _CODE_DIR.parent / "output"
_EXP3_POLICY = _WORKSPACE_DIR / "exp3" / "code" / "policy3.py"

sys.path.insert(0, str(_CODE_DIR))
from exp4 import run_simulation, ERROR_TYPES
from policy4 import DemoHere

ABLATION_MODES = ["full", "no_ddl", "no_buffer",
                  "no_guard", "latency_only", "max_cpu"]


def load_random_policy():
    """按显式文件路径导入实验三的随机策略，避免同名模块冲突。"""
    spec = importlib.util.spec_from_file_location(
        "exp3_policy3", _EXP3_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DemoRandom


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    DemoRandom = load_random_policy()
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))

    rows, random_runs, heuristic_runs = [], [], []
    for seed in seeds:
        random_policy = DemoRandom(seed=seed)
        random_policy.seed = seed
        random_result = run_simulation(random_policy, verbose=False)
        random_runs.append(random_result)
        rows.append({
            "kind": "main", "policy": "DemoRandom", "mode": "random",
            "seed": seed, **{k: random_result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **random_result["error_counts"],
        })

        heuristic_result = run_simulation(DemoHere(mode="full"),
                                          verbose=False)
        heuristic_runs.append(heuristic_result)
        rows.append({
            "kind": "main", "policy": "DemoHere", "mode": "full",
            "seed": seed, **{k: heuristic_result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **heuristic_result["error_counts"],
        })
```

### 2.4.2 聚合、确定性与消融

运行器把每次运行的成功率、时延、六类错误与墙钟时间写入 CSV，把 30 次运行聚合为均值、样本标准差、最小值、最大值与中位数，并按任务池化统计传输、等待与执行三个时延分量。确定性检查使用 `(success_rate, avg_latency, n_errors)` 作为签名，30 个种子的签名完全一致才判定为确定性；随后再运行一次 `full`，要求指标与失败任务编号都一致。消融实验对 `full`、`no_ddl`、`no_buffer`、`no_guard`、`latency_only`、`max_cpu` 六种模式各运行一次，并记录缓冲、DDL 与附带影响三类拒绝次数。`no_guard` 保留队列感知但关闭缓冲与 DDL 过滤，`no_buffer` 只关闭缓冲过滤，`no_ddl` 只关闭 DDL 过滤，`latency_only` 只按传输加执行选择，`max_cpu` 只按最大 CPU 频率选择。关键汇总逻辑如下。

```python
heuristic_signatures = {
    (r["success_rate"], r["avg_latency"], r["n_errors"])
    for r in heuristic_runs
}
heuristic_deterministic = len(heuristic_signatures) == 1

ablation_runs = {}
for mode in ABLATION_MODES:
    result = run_simulation(DemoHere(mode=mode), verbose=False)
    ablation_runs[mode] = result
    rows.append({
        "kind": "ablation", "policy": "DemoHere", "mode": mode,
        "seed": None, **{k: result[k] for k in [
            "success_rate", "avg_latency", "n_tasks", "n_success",
            "n_errors", "wall_time_sec"]},
        **result["error_counts"],
    })

repeat = run_simulation(DemoHere(mode="full"), verbose=False)
full_reproducible = (
    repeat["success_rate"] == ablation_runs["full"]["success_rate"]
    and repeat["avg_latency"] == ablation_runs["full"]["avg_latency"]
    and repeat["n_errors"] == ablation_runs["full"]["n_errors"]
    and [r["task_id"] for r in repeat["task_records"] if not r["success"]]
    == [r["task_id"] for r in ablation_runs["full"]["task_records"]
        if not r["success"]]
)

summary = {
    "n_seeds": len(seeds),
    "random": aggregate_runs(random_runs),
    "heuristic": aggregate_runs(heuristic_runs),
    "heuristic_deterministic_across_seeds": heuristic_deterministic,
    "heuristic_repeat_identical": full_reproducible,
    "improvement": {
        "success_rate_abs": heuristic_sr - random_sr,
        "success_rate_pct": (heuristic_sr - random_sr) / random_sr * 100,
        "avg_latency_abs": heuristic_lat - random_lat,
        "avg_latency_pct": (heuristic_lat - random_lat) / random_lat * 100,
        "error_reduction": (
            sum(random_summary["error_means_per_run"].values())
            - sum(heuristic_summary["error_means_per_run"].values())),
    },
    "ablation": ablation_summary,
    "exp3_baseline_check": compare_with_exp3(
        random_runs, args.seed_start, len(seeds)),
}
```

### 2.4.3 可视化设计

可视化脚本 [visualize.py](code/visualize.py) 读取聚合 JSON 与逐次 CSV，使用经 dataviz 规范校验的蓝、橙、青三类分类色，图表底色为浅暖白，网格与坐标轴保持弱化，所有标签使用英文，分辨率固定为 160 dpi，每张图不超过三个子图。图 1 用双面板柱状图给出两个核心指标的均值与标准差，并叠加 30 个随机种子的散点；图 2 用两个折线面板展示逐种子指标，直接暴露随机策略的波动与启发式的确定性；图 3 左侧是对数横轴的时延 CDF，右侧把成功任务时延分解为传输、纯排队与执行三段；图 4 用分组柱状图比较三类主要错误的每次运行均值；图 5 比较两策略的节点任务分配量与节点成功率；图 6 用三个面板分别展示六种消融变体的成功率、平均时延与失败构成。实验流程如下。

```mermaid
flowchart LR
    A[config_3.json + demo3_dataset.csv] --> B[统一 run_simulation]
    B --> C[DemoRandom 种子 0..29]
    B --> D[DemoHere full 30 次]
    D --> E[跨种子确定性检查]
    B --> F[六种消融各 1 次]
    C --> G[comparison_runs.csv]
    D --> G
    F --> G
    G --> H[comparison_summary.json]
    H --> I[六张图]
```

### 2.4.4 对比运行器完整实现

```python
import argparse
import csv
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_OUTPUT_DIR = _CODE_DIR.parent / "output"
_EXP3_POLICY = _WORKSPACE_DIR / "exp3" / "code" / "policy3.py"

sys.path.insert(0, str(_CODE_DIR))

from exp4 import run_simulation, ERROR_TYPES  # noqa: E402
from policy4 import DemoHere  # noqa: E402

ABLATION_MODES = [
    "full",
    "no_ddl",
    "no_buffer",
    "no_guard",
    "latency_only",
    "max_cpu",
]


def load_random_policy():
    """按显式文件路径导入实验三的随机策略，避免同名模块冲突。"""
    spec = importlib.util.spec_from_file_location(
        "exp3_policy3", _EXP3_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DemoRandom


def summarize(values):
    """计算均值、样本标准差、最小值、最大值与中位数。"""
    clean = [v for v in values
             if v is not None and isinstance(v, (int, float))
             and math.isfinite(v)]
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


def aggregate_runs(runs, include_samples=True):
    """把多次运行结果聚合为均值、波动范围、错误与节点统计。"""
    success_stats = summarize([r["success_rate"] for r in runs])
    latency_stats = summarize([r["avg_latency"] for r in runs])

    error_totals = {
        et: sum(r["error_counts"][et] for r in runs) for et in ERROR_TYPES}
    error_means = {et: error_totals[et] / len(runs) for et in ERROR_TYPES}

    node_choice_totals = {}
    node_outcome_totals = {}
    for run in runs:
        for node_id, count in run["node_choice_count"].items():
            node_choice_totals[node_id] = (
                node_choice_totals.get(node_id, 0) + count)
        for node_id, record in run["node_outcomes"].items():
            agg = node_outcome_totals.setdefault(node_id, {
                "attempts": 0,
                "successes": 0,
                "latency_sum": 0.0,
                "assigned_bits": 0,
                "error_counts": {},
            })
            agg["attempts"] += record["attempts"]
            agg["successes"] += record["successes"]
            agg["latency_sum"] += record["latency_sum"]
            agg["assigned_bits"] += record["assigned_bits"]
            for name, count in record["error_counts"].items():
                agg["error_counts"][name] = (
                    agg["error_counts"].get(name, 0) + count)
    for agg in node_outcome_totals.values():
        agg["success_rate"] = agg["successes"] / agg["attempts"]
        agg["avg_latency"] = (
            agg["latency_sum"] / agg["successes"]
            if agg["successes"] > 0 else float("nan"))

    # 成功任务时延构成按任务池化统计
    trans_sum = wait_sum = exe_sum = 0.0
    n_success = 0
    latency_samples = []
    for run in runs:
        for item in run["task_records"]:
            if item["success"]:
                trans_sum += item["trans_time"]
                wait_sum += item["wait_time"]
                exe_sum += item["exe_time"]
                latency_samples.append(item["latency"])
                n_success += 1
    components = {
        "trans_time_mean": trans_sum / n_success if n_success else None,
        "wait_time_mean": wait_sum / n_success if n_success else None,
        "exe_time_mean": exe_sum / n_success if n_success else None,
    }

    result = {
        "n_runs": len(runs),
        "success_rate_stats": success_stats,
        "avg_latency_stats": latency_stats,
        "error_totals": error_totals,
        "error_means_per_run": error_means,
        "latency_components": components,
        "node_choice_totals": dict(sorted(
            node_choice_totals.items(), key=lambda item: int(item[0]))),
        "node_outcome_totals": dict(sorted(
            node_outcome_totals.items(), key=lambda item: int(item[0]))),
        "n_success_total": n_success,
    }
    if include_samples:
        result["latency_samples"] = latency_samples
    return result


def compare_with_exp3(random_runs, seed_start, n_seeds):
    """与实验三已保存的随机基线逐种子核对，验证复现一致性。"""
    path = _WORKSPACE_DIR / "exp3" / "output" / "random_runs.csv"
    if not path.exists():
        return {"checked": False, "reason": "exp3 baseline csv not found"}
    baseline = {}
    with open(path, newline="", encoding="utf-8") as fr:
        for row in csv.DictReader(fr):
            baseline[int(row["seed"])] = row
    max_sr_diff = 0.0
    max_lat_diff = 0.0
    matched = 0
    for run in random_runs:
        row = baseline.get(run["seed"])
        if row is None:
            continue
        max_sr_diff = max(
            max_sr_diff, abs(run["success_rate"] - float(row["success_rate"])))
        max_lat_diff = max(
            max_lat_diff, abs(run["avg_latency"] - float(row["avg_latency"])))
        matched += 1
    return {
        "checked": True,
        "baseline_file": str(path),
        "matched_seeds": matched,
        "max_abs_success_rate_diff": max_sr_diff,
        "max_abs_avg_latency_diff": max_lat_diff,
        "consistent": max_sr_diff < 1e-9 and max_lat_diff < 1e-9,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="随机策略与启发式策略对比实验")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default=str(_OUTPUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    DemoRandom = load_random_policy()
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))

    rows = []
    random_runs = []
    heuristic_runs = []
    overall_start = time.perf_counter()

    # 同一运行器、同一任务序列与场景下依次运行两种策略
    for seed in seeds:
        random_policy = DemoRandom(seed=seed)
        # 记录种子，便于结果字典与实验三基线逐种子核对
        random_policy.seed = seed
        random_result = run_simulation(random_policy, verbose=False)
        random_runs.append(random_result)
        rows.append({
            "kind": "main", "policy": "DemoRandom", "mode": "random",
            "seed": seed, **{k: random_result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **random_result["error_counts"],
        })
        print(f"[seed {seed:02d}] random    SR={random_result['success_rate']:.4f} "
              f"lat={random_result['avg_latency']:.4f} "
              f"errors={random_result['n_errors']} "
              f"t={random_result['wall_time_sec']:.3f}s", flush=True)

        heuristic_result = run_simulation(DemoHere(mode="full"), verbose=False)
        heuristic_runs.append(heuristic_result)
        rows.append({
            "kind": "main", "policy": "DemoHere", "mode": "full",
            "seed": seed, **{k: heuristic_result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **heuristic_result["error_counts"],
        })
        print(f"[seed {seed:02d}] heuristic SR={heuristic_result['success_rate']:.4f} "
              f"lat={heuristic_result['avg_latency']:.4f} "
              f"errors={heuristic_result['n_errors']} "
              f"t={heuristic_result['wall_time_sec']:.3f}s", flush=True)

    # 确定性检查：所有种子下的启发式结果应当完全一致
    heuristic_signatures = {
        (r["success_rate"], r["avg_latency"], r["n_errors"])
        for r in heuristic_runs
    }
    heuristic_deterministic = len(heuristic_signatures) == 1

    # 消融实验：所有变体都是确定性的，各运行一次
    ablation_runs = {}
    for mode in ABLATION_MODES:
        result = run_simulation(DemoHere(mode=mode), verbose=False)
        ablation_runs[mode] = result
        rows.append({
            "kind": "ablation", "policy": "DemoHere", "mode": mode,
            "seed": None, **{k: result[k] for k in [
                "success_rate", "avg_latency", "n_tasks", "n_success",
                "n_errors", "wall_time_sec"]},
            **result["error_counts"],
        })
        print(f"[ablation] {mode:12s} SR={result['success_rate']:.4f} "
              f"lat={result['avg_latency']:.4f} "
              f"errors={result['n_errors']}", flush=True)

    # 再运行一次 full 验证确定性
    repeat = run_simulation(DemoHere(mode="full"), verbose=False)
    full_reproducible = (
        repeat["success_rate"] == ablation_runs["full"]["success_rate"]
        and repeat["avg_latency"] == ablation_runs["full"]["avg_latency"]
        and repeat["n_errors"] == ablation_runs["full"]["n_errors"]
        and [r["task_id"] for r in repeat["task_records"] if not r["success"]]
        == [r["task_id"] for r in ablation_runs["full"]["task_records"]
            if not r["success"]]
    )

    # 逐次运行 CSV
    csv_path = output_dir / "comparison_runs.csv"
    fieldnames = ["kind", "policy", "mode", "seed", "success_rate",
                  "avg_latency", "n_tasks", "n_success", "n_errors"] + \
                 ERROR_TYPES + ["wall_time_sec"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    random_summary = aggregate_runs(random_runs)
    heuristic_summary = aggregate_runs(heuristic_runs)

    ablation_summary = {}
    for mode, result in ablation_runs.items():
        ablation_summary[mode] = {
            "success_rate": result["success_rate"],
            "avg_latency": result["avg_latency"],
            "n_success": result["n_success"],
            "n_errors": result["n_errors"],
            "error_counts": result["error_counts"],
            "rejection_stats": result["rejection_stats"],
            "latency_components": result["latency_components"],
            "node_choice_count": result["node_choice_count"],
            "latency_samples": [
                item["latency"] for item in result["task_records"]
                if item["success"]],
            "failed_task_ids": [
                item["task_id"] for item in result["task_records"]
                if not item["success"]],
            "wall_time_sec": result["wall_time_sec"],
        }

    random_sr = random_summary["success_rate_stats"]["mean"]
    random_lat = random_summary["avg_latency_stats"]["mean"]
    heuristic_sr = heuristic_summary["success_rate_stats"]["mean"]
    heuristic_lat = heuristic_summary["avg_latency_stats"]["mean"]

    summary = {
        "experiment": "exp4_heuristic_policy",
        "n_seeds": len(seeds),
        "seed_start": args.seed_start,
        "n_tasks_per_run": random_runs[0]["n_tasks"],
        "random": random_summary,
        "heuristic": heuristic_summary,
        "heuristic_deterministic_across_seeds": heuristic_deterministic,
        "heuristic_repeat_identical": full_reproducible,
        "improvement": {
            "success_rate_abs": heuristic_sr - random_sr,
            "success_rate_pct": (heuristic_sr - random_sr) / random_sr * 100,
            "avg_latency_abs": heuristic_lat - random_lat,
            "avg_latency_pct": (heuristic_lat - random_lat) / random_lat * 100,
            "error_reduction": (
                sum(random_summary["error_means_per_run"].values())
                - sum(heuristic_summary["error_means_per_run"].values())
            ),
        },
        "ablation": ablation_summary,
        "exp3_baseline_check": compare_with_exp3(
            random_runs, args.seed_start, len(seeds)),
        "total_wall_time_sec": time.perf_counter() - overall_start,
    }

    json_path = output_dir / "comparison_summary.json"
    with open(json_path, "w", encoding="utf-8") as fw:
        json.dump(summary, fw, ensure_ascii=False, indent=2)

    print("\n===============================================")
    print(f"Random    : SR={random_sr:.4f} "
          f"(std={random_summary['success_rate_stats']['std']:.4f}), "
          f"lat={random_lat:.4f} "
          f"(std={random_summary['avg_latency_stats']['std']:.4f})")
    print(f"Heuristic : SR={heuristic_sr:.4f}, lat={heuristic_lat:.4f}")
    print(f"Deterministic across seeds: {heuristic_deterministic}; "
          f"repeat identical: {full_reproducible}")
    print(f"Improvement: SR {summary['improvement']['success_rate_abs']:+.4f} "
          f"({summary['improvement']['success_rate_pct']:+.2f}%), "
          f"latency {summary['improvement']['avg_latency_abs']:+.4f} "
          f"({summary['improvement']['avg_latency_pct']:+.2f}%)")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
```

# 3 实验结果与分析

## 3.1 两个核心指标

随机策略在 30 个种子上的成功率均值为 0.8130，样本标准差为 0.0212，范围从 0.7650 到 0.8500；平均时延均值为 33.7507 秒，标准差为 1.8524 秒，范围从 29.6979 到 37.0449 秒。启发式策略在 30 个种子上的成功率均为 0.9800，平均时延均为 17.7950 秒，标准差为 0。与随机策略相比，成功率的绝对提升为 0.1670，相对提升为 20.54%；平均时延降低 15.9557 秒，相对降低 47.28%。按 400 个任务计算，成功率提升 0.1670 相当于每次运行多成功 66.8 个任务。图 1 给出两个指标的均值、标准差与逐种子散点，启发式的柱高明显高于随机策略，且没有可见的误差条。

![随机策略与启发式策略的成功率、平均时延对比](output/metric_comparison.png)

图 1 随机策略与启发式策略的两个核心指标对比，柱高为均值，须为标准差，散点为 30 个随机种子。

## 3.2 逐种子稳定性

图 2 左侧显示随机策略的成功率在 0.7650 到 0.8500 之间波动，右侧显示平均时延在 29.6979 到 37.0449 秒之间波动；启发式策略在两张图中都是一条水平线。随机策略的波动来自目标节点的均匀抽样：抽到缓冲小或 CPU 慢的节点时，任务更容易排队、溢出或超时；抽到 CPU 快且缓冲大的节点时结果更好。启发式策略不使用随机数，且对每个候选节点重建队列与缓冲状态，因此 30 个种子的结果签名完全一致，重复运行也逐任务一致。这一性质使得启发式的结果不是“某一次运气好”，而是同一决策规则在固定任务序列上的确定输出。

![逐种子成功率与平均时延](output/per_seed_metrics.png)

图 2 30 个随机种子下的成功率与平均时延，随机策略波动，启发式策略恒定。

## 3.3 时延分布与构成

图 3 左侧是成功任务时延的累积分布，横轴为对数刻度。随机策略的 P50 为 25.0 秒，P90 为 73.0 秒，最大时延达到 254 秒；启发式策略的 P50 为 15.0 秒，P90 为 35.0 秒，最大时延为 65 秒。两条曲线的差距在中长尾部分尤其明显，说明启发式不仅降低了平均值，也显著压缩了慢任务的尾部。图 3 右侧把成功任务的平均时延分解为传输、纯排队等待与执行三段。随机策略的三部分均值为 1.5236、12.7085 与 19.5053 秒，合计 33.7374 秒；启发式策略为 1.4419、2.7970 与 13.5561 秒，合计 17.7950 秒。传输时间只占随机策略总时延的约 4.5%，纯排队占约 37.7%，执行占约 57.8%；启发式把纯排队从 12.7085 秒压到 2.7970 秒，把执行从 19.5053 秒压到 13.5561 秒，传输只从 1.5236 秒降到 1.4419 秒。由此可以看出，在本场景中拓扑半径小、任务小、带宽高，传输时延不是主要矛盾，真正的增益来自把任务从慢节点和深队列转移到快节点与浅队列。

![成功任务时延 CDF 与时延分解](output/latency_distribution.png)

图 3 左为成功任务时延 CDF（对数横轴），右为传输、纯排队与执行三段时延分解。

## 3.4 错误类型变化

随机策略每次运行平均产生 74.8 次失败，其中网络拥塞 4.8 次、缓冲不足 43.7333 次、超时 26.2667 次；启发式策略每次运行平均产生 8 次失败，全部为网络拥塞，缓冲不足与超时均为 0。总错误数从 74.8 降到 8，减少 66.8 次，降幅约 89.3%。这一减少量与成功率提升 0.1670 所对应的 66.8 个任务完全一致，说明成功率的提升不是统计口径变化，而是失败任务真的被消除了。值得注意的是，启发式的网络拥塞错误从 4.8 次略升到 8 次，原因在于缓冲过滤会把部分任务从缓冲不足但路径较短的节点转移到路径更长或链路更集中的节点，增加了同时段链路竞争；但这一代价换来 28 次缓冲错误与 26 次超时错误的全部消失，净效果仍然是大幅减少失败。图 4 直观展示了这一结构变化。

![随机与启发式的错误类型对比](output/error_comparison.png)

图 4 每次运行的平均错误数，按网络拥塞、缓冲不足与超时三类展开。

## 3.5 节点负载分布

图 5 左侧是每个节点每次运行平均分配到的任务数。随机策略在 10 个节点上近似均匀，每个节点约 40 个任务；启发式策略明显向高 CPU 或大缓冲节点集中，n0 为 75、n1 为 57、n4 为 62、n7 为 60、n6 为 52、n2 为 44、n9 为 29，而 n3 为 9、n5 为 10、n8 为 2。n0 的 CPU 为 28 但缓冲只有 87，仍获得最多任务，说明策略并不是简单地按缓冲大小分配，而是在完成时延、排队长度与缓冲余量之间取折中；n8 的缓冲为 322 但 CPU 只有 5，只获得 2 个任务，说明大缓冲无法抵消过慢的执行。图 5 右侧是各节点成功率，随机策略在缓冲小或 CPU 慢的节点上更容易失败，启发式则把大多数节点维持在较高成功率。负载分布与成功率分布共同说明，增益来自“把合适的任务放到合适的节点”，而不是单纯增加某个节点的利用率。

![节点任务分配量与节点成功率](output/node_load.png)

图 5 左为每节点每次运行的平均任务数，右为每节点成功率。

## 3.6 消融实验

图 6 给出六种变体的结果。`max_cpu` 只按最大 CPU 频率选择，成功率为 0.3050，平均时延为 21.4634 秒，失败 278 次，其中缓冲不足 238 次、网络拥塞 40 次；它把任务集中到少数快节点，导致这些节点的缓冲和队列迅速饱和。`latency_only` 只估计传输与执行，成功率为 0.5200，平均时延为 16.0661 秒，失败 192 次，其中缓冲不足 173 次、网络拥塞 19 次；它看不到在途与排队任务，因而会低估拥塞。`no_guard` 保留队列感知但关闭缓冲与 DDL 过滤，成功率为 0.9175，平均时延为 15.1867 秒，纯排队为 1.7372 秒；队列感知把成功率从 0.5200 拉到 0.9175，但仍有 28 次缓冲溢出。`no_buffer` 只关闭缓冲过滤，结果为 0.9175、15.1867 秒、33 次失败，与 `no_guard` 相同，因为该数据集中 DDL 过滤只触发 1 次拒绝且未改变最终选择。`no_ddl` 只关闭 DDL 过滤，结果为 0.9800、17.7950 秒、8 次失败，与 `full` 完全相同，说明本数据集 DDL 约束并不紧，DDL 过滤的 0 次拒绝也印证了这一点。`full` 为 0.9800、17.7950 秒、8 次失败，失败全部是网络拥塞。

![六种消融变体的成功率、平均时延与失败构成](output/ablation_analysis.png)

图 6 六种消融变体的成功率、平均时延与失败构成，深蓝色为 full。

消融结果揭示了两个重要事实。缓冲过滤是本数据集上最关键的安全网：`no_guard` 与 `no_buffer` 都有 28 次缓冲失败，`full` 通过 280 次缓冲拒绝与 234 次附带影响拒绝把缓冲失败降到 0。队列感知是最大的时延杠杆：`latency_only` 缺少纯排队估计，成功率只有 0.5200；引入队列感知的 `no_guard` 把成功率升到 0.9175，纯排队从随机策略的 12.7085 秒降到 1.7372 秒。`full` 相对 `no_guard` 的成功率提升 0.0625，平均时延却从 15.1867 秒升到 17.7950 秒，这是因为缓冲过滤把部分任务从“近但缓冲不足”的节点转移到“稍远但能稳定执行”的节点，成功任务集合扩大，新增的成功任务本身时延较高，抬高了成功任务的平均值；从任务完成的角度看，这是用少量平均时延换取 25 个额外成功任务，符合“先最大化成功率、再最小化时延”的目标。`max_cpu` 与 `latency_only` 的平均时延看起来不差，但成功率很低，说明只看容量或只看传输加执行都会把任务送进深队列或小缓冲，平均时延的分母只剩下容易成功的任务，不能据此认为策略更好。

# 4 思考题 Q1：策略设计思路

## 4.1 为什么最大 CPU 与最近节点都不够

最大 CPU 贪心只回答“哪个节点算得快”，不回答“任务能不能进去、要排多久”。在本场景中，CPU 最快的节点缓冲往往不大，所有任务都涌向它时，缓冲不足与排队会同时出现；消融中的 `max_cpu` 成功率只有 0.3050，失败 278 次，其中 238 次是缓冲不足，正好说明容量贪心会把节点推到饱和。最近节点贪心只回答“传得快”，不回答“节点是否空闲”；在 25 条边、10 个节点的小拓扑中，传输时间只占总时延的约 4.5%，为了少跳一两跳而选一个深队列节点，反而会让排队时间增加数秒到数十秒。随机策略的 0.8130 与 33.7507 秒则说明，完全无视节点状态同样不可取。启发式的出发点是把“传输、排队、执行、缓冲、DDL”放在同一个时间线上比较，先保证任务能成功，再在可行候选中选完成最快者。

## 4.2 决策的形式化与执行流程

对任务 $t$，策略在所有候选节点 $j\in V$ 上估计 $T_{tj}$、$Q_{tj}$、$E_{tj}$，并以

$$
C_{tj}=T_{tj}+Q_{tj}+E_{tj}
$$

作为主排序键。可行性条件为：若 $Q_{tj}>0$，则任务到达前的剩余缓冲不小于 $s_t$，且 $T_{tj}+Q_{tj}\le d_t$；同时，新增预约不能使任何尚未到达的已预约任务缓冲溢出或超时。若可行集合 $F_t$ 非空，则

$$
j^{*}=\arg\min_{j\in F_t}\left(C_{tj},-f_j,-B_j,j\right),
$$

其中 $B_j$ 是节点 $j$ 的缓冲余量，最后一项是节点编号；若 $F_t$ 为空，则退化为在全体候选中按同一键选择。该形式化的执行流程与 2.2.1 的流程图一致：先枚举与估计，再过滤，再选择，最后登记预约。确定性来自键的完全排序，不来自随机数，因此同一任务序列的每一次运行都产生同一组决策。

## 4.3 各组件分别解决什么问题

传输时延组件解决“任务从源节点到目标节点要花多久”的问题。它把跳数与任务传输速率纳入完成时延，避免为了追求 CPU 频率而把任务送到拓扑远端；在本场景中它的绝对量不大，但它是完成时延的组成部分，也是区分候选节点的第一层信息。队列组件解决“节点看起来空闲、实际上已经排了一队任务”的问题。仿真器的节点状态只暴露当前执行任务，已经分配但尚未到达或仍在缓冲区的任务不会出现在 `free_cpu_freq` 上；预约时间线把这些隐形任务按到达顺序排好，给出真实的排队等待。消融中 `latency_only` 只估计传输与执行，成功率 0.5200；引入队列感知的 `no_guard` 升到 0.9175，说明队列组件是成功率与平均时延的主要贡献者。缓冲组件解决 `InsufficientBufferError`。任务在排队期间占用缓冲，随机策略每次运行平均 43.7333 次缓冲失败，`full` 通过当前任务缓冲检查与 280 次拒绝把这项失败降到 0。DDL 组件解决 `TimeoutError`。仿真器只在任务排队时检查 `wait_time > ddl`，而 `wait_time` 包含传输时间，因此策略在排队场景下要求 $T_{tj}+Q_{tj}\le d_t$；本数据集 DDL 为 50 到 100，约束较松，DDL 拒绝次数为 0，`no_ddl` 与 `full` 完全相同，但该组件在更紧的截止期下会起作用。附带影响检查解决“新任务挤掉已预约任务”的问题。由于后决策但传输更短的任务可能先到达，单看当前任务的缓冲余量不够；`_check_collateral` 遍历全部未来预约，重新检查缓冲与 DDL，`full` 中 234 次附带影响拒绝说明它并不是理论装饰，而是实际阻止了策略自身诱发的溢出与超时。确定性打破平局解决“同样好时选谁”的问题，避免随机策略那样的运行间波动。

## 4.4 与随机策略的定量对比

最终结果中，随机策略的成功率为 0.8130 ± 0.0212，平均时延为 33.7507 ± 1.8524 秒；启发式策略的成功率为 0.9800，平均时延为 17.7950 秒。成功率绝对提升 0.1670，相对提升 20.54%；平均时延绝对降低 15.9557 秒，相对降低 47.28%；每次运行的总错误数从 74.8 降到 8，减少 66.8 次，降幅约 89.3%。从消融的层级看，最大 CPU 贪心只有 0.3050，说明只靠容量不行；只看传输与执行只有 0.5200，说明只靠“快”不行；队列感知把成功率拉到 0.9175，说明排队估计是主转折；缓冲与附带影响过滤再把成功率推到 0.9800，说明安全网是最后一段增益。`full` 相对 `max_cpu` 的成功率提升 0.6750，平均时延降低 3.6684 秒；相对 `latency_only` 的成功率提升 0.4600，平均时延虽然高 1.7289 秒，但这是因为 `latency_only` 的失败任务被排除在平均时延之外，成功任务集合更小、更容易，不能把更低的分母当作更优。`full` 相对 `no_guard` 的成功率提升 0.0625，平均时延增加 2.6083 秒，这是为了多成功 25 个任务而接受的平均时延代价。综合两个核心指标，启发式在成功率上大幅领先，在平均时延上仍然比随机策略低 47.28%，并且完全确定、可复现，达到了实验四的要求。

# 5 结论

本实验在 RayCloudSim 中实现了时延感知的负载均衡启发式策略 `DemoHere`，把传输时间、FIFO 排队、执行时间、缓冲余量与 DDL 可行性统一到预约时间线上，并用确定性排序选择目标节点。实验使用与实验三完全相同的 `config_3.json`、`demo3_dataset.csv` 和种子 0 到 29，在同一运行器中完成了随机策略与启发式策略的对比。随机策略的 30 次运行成功率为 0.8130 ± 0.0212，平均时延为 33.7507 ± 1.8524 秒；启发式策略的成功率为 0.9800，平均时延为 17.7950 秒，成功率提升 0.1670（20.54%），平均时延降低 15.9557 秒（47.28%），每次运行错误数从 74.8 降到 8，减少 66.8 次（89.3%）。实验三基线的 30 个种子逐种子完全复现，成功率与时延最大绝对差均为 0；启发式跨种子与重复运行均逐任务一致。消融实验表明，队列感知是把成功率从 0.5200 拉到 0.9175 的主要因素，缓冲与附带影响过滤把成功率进一步推到 0.9800 并消除全部缓冲与超时错误，DDL 过滤在本数据集中未触发拒绝，剩余 8 次失败全部为网络拥塞。上述结果均由实际运行产生，数据保存在 [comparison_runs.csv](output/comparison_runs.csv) 与 [comparison_summary.json](output/comparison_summary.json)，图表保存在 `exp4/output/`。
