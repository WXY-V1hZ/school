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
