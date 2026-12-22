# 基于队列预约与缓冲约束的边缘任务卸载

## 实验概述

高频节点能够缩短单个任务的执行时间，但连续向同一节点卸载会使后续任务等待，甚至耗尽缓冲空间。本实验用预约记录估计任务到达时的队列状态，在相同负载下比较启发式策略与均匀随机分配，并通过六组策略配置区分排队估计、缓冲检查和截止时间检查的作用。

## 实验方法

### 对照设计

固定 RayCloudSim 网络中的 10 个计算节点和 400 个任务的生成顺序。随机策略对所有可计算节点等概率抽样，种子取 0 至 29。每轮对照均重新初始化启发式策略。启发式决策不使用随机数，重复运行用于检验结果一致性。消融实验在同一任务序列上分别评价各配置。

### 传输与执行时间估计

设任务数据量为 $D_i$，传输速率为 $r_i$，每比特计算周期为 $c_i$，节点 $j$ 的最大计算频率为 $f_j$。最短路径的跳数为 $h_{ij}$，沿途基础时延之和为 $b_{ij}$。预计传输与执行时间分别为

$$
U_{ij}=b_{ij}+h_{ij}\frac{D_i}{r_i},\qquad
X_{ij}=\left\lceil\frac{D_ic_i}{f_j}\right\rceil.
$$

本地执行的传输时间为零。路径信息按源节点和目标节点缓存。估计式未对同一时刻其他任务占用的链路带宽进行预约，因此路径可达仍可能发生拥塞。

### 预约队列与候选筛选

策略从日志清除已结束任务的预约，将新任务临时插入每个候选节点的时间线。设决策时刻为 $t_i$，预计到达时刻为 $a_i=t_i+U_{ij}$。待执行任务按到达时刻排序，同刻按任务编号排序。处理器空闲时初始可用时刻为当前时刻，忙碌时根据正在执行的任务估计释放时刻。若第 $k$ 个预约之前的可用时刻为 $F_k$，则

$$
s_k=\max(a_k,F_k),\qquad F_{k+1}=\lfloor s_k+X_{kj}\rfloor+1.
$$

该递推将处理器的下一次可用时刻放在预计完成时刻之后的首个整数时刻。预计排队时间为 $Q_{ij}=s_i-a_i$。对需要排队的任务，策略检查到达时剩余缓冲能否容纳其数据，以及 $U_{ij}+Q_{ij}$ 是否超过任务的等待期限。这里的期限约束作用于开始执行前的时间。

策略还会检查插入后的整条时间线，对尚未到达及当前到达的预约重新核算缓冲占用，对需要排队的预约复核等待期限。因此，即使当前任务自身满足限制，也可能因影响其他预约而被排除。

```mermaid
flowchart TD
    A[清除已结束的预约] --> B[逐节点估计传输与执行时间]
    B --> C[临时插入任务并重排预约]
    C --> D[检查缓冲与等待期限]
    D --> E{存在可行节点吗}
    E -->|是| F[保留可行节点]
    E -->|否| G[恢复全部候选节点]
    F --> H[按预计完成时延排序]
    G --> H
    H --> I[提交任务并登记预约]
```

策略最小化 $U_{ij}+Q_{ij}+X_{ij}$。若预计时延相同，依次优先选择计算频率较高、缓冲余量较大、编号较小的节点。没有候选通过检查时，策略仍从全部候选中选择一个节点，因此可行性筛选不保证任务一定成功。

<details>
<summary>预约调度与节点选择的分段实现</summary>

```python
import math

from policies.base_policy import BasePolicy

class DemoHere(BasePolicy):
    """基于预约的时延感知卸载策略。"""

    def __init__(self, mode="full"):
        super().__init__()
        self.mode = mode

        self.node_choice_count = {}
        self.decision_log = []
        self.decisions = []

        self._reservations = {}
        self._task_meta = {}
        self._path_cache = {}
        self.rejection_stats = {
            "buffer_reject": 0,
            "ddl_reject": 0,
            "collateral_reject": 0,
        }
```

候选集合排除纯无线节点和无法提供计算资源的节点。

```python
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
```

同一源点和目的地之间的跳数与基础时延可以复用。

```python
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
                if not isinstance(link, tuple):
                    base_latency += link.base_latency
            info = (hops, base_latency)
        self._path_cache[key] = info
        return info
```

传输时长随跳数增加，执行时长按节点计算频率折算后向上取整。

```python
    def _trans_time(self, env, src_name, dst_name, task):
        """按 Env 的传输模型估计传输时间。"""
        hops, base_latency = self._path_info(env, src_name, dst_name)
        return base_latency + hops * task.task_size / task.trans_bit_rate

    @staticmethod
    def _exe_time(task, node):
        """按 Env 的执行模型估计执行时间。"""
        return math.ceil(
            task.task_size * task.cycles_per_bit / node.max_cpu_freq)
```

日志中已有最终状态的任务不再占用预约位置。

```python
    def _purge_finished(self, env):
        """用 logger 的逐任务完成记录清理已经结束的预约，抑制模型漂移。"""
        finished = env.logger.task_info
        if not finished:
            return
        for node_id, records in self._reservations.items():
            self._reservations[node_id] = [
                r for r in records if r["task_id"] not in finished
            ]
```

评估新任务时只向临时队列插入预约，保留原有调度记录。

```python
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
```

正在运行的任务决定处理器最早可用的时刻。

```python
        active = None
        if node.free_cpu_freq <= 0 and node.active_tasks:
            active = node.active_tasks[0]

        if active is None:
            base_free_at = now
        else:
            decision_time = self._task_meta.get(active.task_id, now)
            start_time = decision_time + max(active.wait_time, 0.0)
            finish = start_time + active.exe_time
            base_free_at = max(now, math.floor(finish) + 1)
```

其余预约按到达时间和任务编号排序，依次推算开始与结束时刻。

```python
        pending = [r for r in records
                   if active is None or r["task_id"] != active.task_id]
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

复核时只将已经到达但尚未开始执行的前序任务计入缓冲占用。

```python
    @staticmethod
    def _check_collateral(schedule, now, max_buffer_size,
                          check_buffer=True, check_ddl=True):
        """检查新增预约是否会让尚未到达的任务缓冲溢出或超时。"""
        for idx, (record, start, finish) in enumerate(schedule):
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

候选节点的临时预约包含到达时刻、任务大小和执行时间。

```python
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
```

从重排后的时间线定位当前任务，计算排队时长与可用缓冲。

```python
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
```

当前任务的检查结果与其他预约的复核结果分别保留。

```python
        buffer_ok = (not queued) or (buffer_free >= task.task_size)
        ddl_ok = (not queued) or (trans_time + queue_wait <= task.ddl)
        collateral_ok = self._check_collateral(
            schedule, now, node.task_buffer.max_size,
            check_buffer=self.mode in ("full", "no_ddl"),
            check_ddl=self.mode in ("full", "no_buffer"),
        )
```

候选记录同时保存含排队和不含排队的时延估计，供消融比较。

```python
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
```

最大频率对照组仅在频率相同时比较缓冲余量和节点编号。

```python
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
```

候选按检查顺序筛选，每个被排除的候选只累计一次拒绝原因。

```python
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
```

可行集合为空时恢复全部候选，再按当前模式对应的时延排序。

```python
        pool = feasible if feasible else candidates
        use_raw = self.mode == "latency_only"

        def key(cand):
            completion = (cand["raw_completion"] if use_raw
                          else cand["completion"])
            return (
                completion,
                -cand["node"].max_cpu_freq,
                -cand["buffer_free"],
                cand["node_id"],
            )

        return min(pool, key=key)
```

每次决策先清理预约，再分别评估所有候选节点。

```python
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
```

只有最终选中的节点会更新分配次数并登记预约。

```python
        node = chosen["node"]
        self.node_choice_count[node.node_id] = (
            self.node_choice_count.get(node.node_id, 0) + 1)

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
```

决策日志保存任务去向和预计时延，供执行结束后核对。

```python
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

</details>

### 成功率与时延

每轮按生成时刻提交全部任务，直至每个任务都有最终状态。设 $N$ 为日志中的任务数，$S$ 为状态码等于零的任务集合，$W_i$ 为从生成到开始执行的时间，$X_i$ 为执行时间。成功率和成功任务的平均时延为

$$
P=\frac{|S|}{N},\qquad \bar T=\frac{1}{|S|}\sum_{i\in S}(W_i+X_i).
$$

日志中的 $W_i$ 已包含传输时间 $U_i$，纯排队时间为 $W_i-U_i$。失败任务计入成功率的分母，不参与时延平均。各轮指标等权汇总，波动用样本标准差表示。失败类型按逐任务日志计数，避免同一时刻出现多个失败时遗漏异常。

<details>
<summary>任务结果与时延统计的分段实现</summary>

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

成功任务的时延由等待和执行两项相加得到。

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

各轮沿用相同的错误分类，空日志和无成功样本分别处理。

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

失败次数按任务最终状态统计。

```python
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
```

用任务编号将目标节点与执行结果关联，成功记录保留各项时延。

```python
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
```

失败记录保留错误类型，时延字段留空。

```python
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
```

分量均值仅在存在成功样本时计算。

```python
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
```

节点负载同时记录分配次数和数据总量。

```python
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
```

统计各节点的成功次数、累计时延与失败类型，再计算节点指标。

```python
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
```

</details>

### 跨轮统计与消融设计

时延分布与分量按成功任务合并统计，每个成功任务权重相同。分位数取经验累积分布首次达到指定概率时的时延。消融对照从最大计算频率选择和只比较传输与执行时间的策略出发，考察加入排队估计后的变化，再分别启用缓冲检查、期限检查及两者的组合。

<details>
<summary>跨轮汇总与经验分位数的分段实现</summary>

```python
import math
import statistics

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
```

各轮成功率和平均时延分别汇总，错误次数按类型累加。

```python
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
```

同一节点的任务量、数据量和执行结果跨轮相加。

```python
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
```

节点时延按该节点的累计成功数归一化。

```python
    for agg in node_outcome_totals.values():
        agg["success_rate"] = agg["successes"] / agg["attempts"]
        agg["avg_latency"] = (
            agg["latency_sum"] / agg["successes"]
            if agg["successes"] > 0 else float("nan"))
```

合并成功任务后，分量均值按实际样本数计算。

```python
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
```

汇总结果保留节点指标，并按需保存逐任务时延。

```python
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
```

经验分位数取升序样本中累计比例首次达到目标值的观测。

```python
def empirical_quantile(samples, p):
    return sorted(samples)[math.ceil(p * len(samples)) - 1]
```

</details>

## 实验结果与分析

### 成功率与时延的联合变化

| 策略 | 每轮成功数 | 成功率（%） | 成功任务平均时延（秒） |
| --- | ---: | ---: | ---: |
| 均匀随机 | 325.2 | 81.30 ± 2.12 | 33.7507 ± 1.8524 |
| 完整启发式 | 392.0 | 98.00 ± 0.00 | 17.7950 ± 0.0000 |

![图 1 两种策略的跨轮均值与样本标准差](output/metric_comparison.png)

完整策略平均每轮多完成 66.8 个任务，成功率提高 16.70 个百分点，成功任务平均时延缩短 15.9557 秒，降幅为 47.28%。两种策略成功完成的任务集合不同，该降幅描述各自成功样本的均值变化，不能解释为同一任务的平均加速比例。

![图 2 按随机种子配对的成功率与平均时延](output/per_seed_metrics.png)

随机策略的最高成功率为 85.00%，最低平均时延为 29.6979 秒。完整策略在两项指标上均优于随机策略的全部观测值。重复验证中，完整策略的失败任务编号也保持一致。零方差仅说明固定输入下决策可重复，不能据此估计任务序列变化时的波动。

### 时延下降主要来自排队与执行

![图 3 成功任务的经验累积分布和时延分量](output/latency_distribution.png)

| 策略 | 传输（秒） | 纯排队（秒） | 执行（秒） | 中位数（秒） | 第 95 百分位数（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 均匀随机 | 1.5236 | 12.7085 | 19.5053 | 25 | 93 |
| 完整启发式 | 1.4419 | 2.7969 | 13.5561 | 15 | 41 |

成功任务的平均排队时间减少约 9.91 秒，执行时间减少约 5.95 秒，传输时间仅减少约 0.08 秒。第 95 百分位数下降 52 秒，超过中位数的降幅。随机组共汇集 9756 个成功样本，分量之和约为 33.7374 秒，与逐轮等权均值 33.7507 秒略有差异，原因是各轮成功任务数不同。

### 失败构成与任务分配

![图 4 每轮网络拥塞、缓冲不足及超时次数](output/error_comparison.png)

每轮缓冲不足由 43.73 次降至零，超时由 26.27 次降至零，网络拥塞由 4.8 次增至 8 次。两类失败合计减少 70 次，抵消新增的 3.2 次拥塞后，净减少 66.8 次，与成功任务增量一致。完整策略剩余的 8 次失败均发生在网络环节。

![图 5 各节点的平均分配次数与成功率](output/node_load.png)

随机策略向每个节点平均分配约 40 个任务。完整策略向频率为 28 的 n0 分配 75 个任务，向频率为 5 的 n8 只分配 2 个。频率同为 20 的 n1 和 n7 分别接收 57 和 60 个任务。分配结果体现了对快速节点的偏好，但任务并未全部集中到最高频节点。

### 队列估计与两类约束的独立贡献

| 策略配置 | 成功数 | 成功率 | 平均时延（秒） | 拥塞 | 缓冲不足 | 超时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 最大计算频率 | 122 | 30.50% | 21.4634 | 40 | 238 | 0 |
| 传输与执行 | 208 | 52.00% | 16.0661 | 19 | 173 | 0 |
| 加入排队估计 | 367 | 91.75% | 15.1867 | 5 | 28 | 0 |
| 排队估计与期限检查 | 367 | 91.75% | 15.1867 | 5 | 28 | 0 |
| 排队估计与缓冲检查 | 392 | 98.00% | 17.7950 | 8 | 0 | 0 |
| 完整策略 | 392 | 98.00% | 17.7950 | 8 | 0 | 0 |

![图 6 六种策略配置下的成功率、平均时延和失败构成](output/ablation_analysis.png)

仅选择最高频节点时，238 个任务因缓冲不足失败。只考虑传输和执行时间时，成功数增至 208。加入排队估计后，成功数增至 367，成功率提高 39.75 个百分点，缓冲不足从 173 次降至 28 次。即使没有显式容量检查，预测等待时间也能减少向繁忙节点继续分配任务的情况。

在排队估计基础上加入缓冲检查，缓冲不足减少 28 次，拥塞增加 3 次，净增 25 个成功任务。与此同时，成功任务平均时延增加 2.6083 秒。因此，若只按成功样本的平均时延排序，会忽略未通过缓冲接纳的任务。

完整策略记录了 280 次当前任务缓冲检查拒绝和 234 次预约复核拒绝，统计对象为候选节点，同一任务可能对应多次拒绝。当前任务期限检查的拒绝次数为零。无论是否启用缓冲检查，单独切换期限检查都没有改变表中指标，本次负载未显示其独立收益。

## 结论

在固定的 400 个任务上，完整策略成功完成 392 个，成功任务平均时延为 17.7950 秒。相对于随机分配，主要时延收益来自排队和执行时间缩短。消融结果显示，队列估计显著减少了缓冲不足，进一步检查缓冲可行性后消除了剩余的缓冲失败，但成功任务的平均时延有所增加。完整策略的全部失败均为网络拥塞。
