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
