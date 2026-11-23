"""计算五种拓扑的结构指标，并用 RayCloudSim 加载与短仿真验证配置。"""

import json
import sys
from pathlib import Path

import networkx as nx

WORKSPACE = Path(__file__).resolve().parents[2]
RAYCLOUDSIM_DIR = WORKSPACE / "RayCloudSim-main"
CODE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = CODE_DIR / "configs"
OUTPUT_DIR = WORKSPACE / "exp2" / "output"
ENV_CONFIG = RAYCLOUDSIM_DIR / "core" / "configs" / "env_config_null.json"

# 允许直接从工作区任意位置运行本脚本
sys.path.insert(0, str(RAYCLOUDSIM_DIR))

from core.base_scenario import BaseScenario  # noqa: E402
from core.env import Env  # noqa: E402
from core.task import Task  # noqa: E402

TOPOLOGIES = [
    ("star", "star_topo.json"),
    ("ring", "ring_topo.json"),
    ("tree", "tree_topo.json"),
    ("mesh", "mesh_topo.json"),
    ("hybrid", "hybrid_topo.json"),
]


class TopologyScenario(BaseScenario):
    """只用于加载与验证拓扑的极简 Scenario。"""

    def status(self, node_name=None, link_args=None):
        return None


def load_config(filename):
    with open(CONFIG_DIR / filename, "r", encoding="utf-8") as fr:
        return json.load(fr)


def build_graph(config):
    """把 RayCloudSim 配置转换为无向 networkx 图。"""
    graph = nx.Graph()
    for node in config["Nodes"]:
        graph.add_node(
            node["NodeId"],
            name=node["NodeName"],
            pos=(node["LocX"], node["LocY"]),
            cpu=node["MaxCpuFreq"],
            buffer=node["MaxBufferSize"],
        )
    for edge in config["Edges"]:
        graph.add_edge(
            edge["SrcNodeID"],
            edge["DstNodeID"],
            bandwidth=edge["Bandwidth"],
        )
    return graph


def farthest_pair(graph):
    """返回距离最远的一对节点，用于让验证任务经过最长路径。"""
    best = (-1, None, None)
    for src, lengths in nx.all_pairs_shortest_path_length(graph):
        for dst, distance in lengths.items():
            if distance > best[0]:
                best = (distance, src, dst)
    return best[1], best[2], best[0]


def single_node_failure(graph):
    """逐个移除节点，统计剩余最大连通分量占剩余节点的比例。"""
    n = graph.number_of_nodes()
    fractions = []
    for node in graph.nodes:
        reduced = graph.copy()
        reduced.remove_node(node)
        if reduced.number_of_nodes() == 0:
            fractions.append(0.0)
        else:
            largest = max(len(c) for c in nx.connected_components(reduced))
            fractions.append(largest / (n - 1))
    return fractions


def targeted_removal(graph):
    """按当前最高度数优先移除节点，记录最大连通分量占原始规模的比例。"""
    n = graph.number_of_nodes()
    working = graph.copy()
    removed, fractions = [], []
    while working.number_of_nodes() > 0:
        target = max(working.degree, key=lambda item: (item[1], -item[0]))[0]
        working.remove_node(target)
        removed.append(target)
        if working.number_of_nodes() == 0:
            fractions.append(0.0)
        else:
            fractions.append(
                max(len(c) for c in nx.connected_components(working)) / n
            )
    return removed, fractions


def validate_in_raycloudsim(filename, src_id, dst_id):
    """用 RayCloudSim 加载配置，并执行一条经过直径端点的短任务。"""
    result = {
        "loaded": False,
        "simulated": False,
        "task_success": False,
    }
    scenario = None
    env = None
    try:
        scenario = TopologyScenario(config_file=str(CONFIG_DIR / filename))
        result["loaded"] = True
        result["loaded_nodes"] = len(scenario.get_nodes())
        result["loaded_directed_links"] = len(scenario.get_links())

        env = Env(scenario, config_file=str(ENV_CONFIG))
        env.logger.is_open = False
        src_name = scenario.get_node(f"n{src_id}").name
        dst_name = scenario.get_node(f"n{dst_id}").name
        task = Task(
            task_id=0,
            task_size=20,
            cycles_per_bit=10,
            trans_bit_rate=20,
            src_name=src_name,
        )
        env.process(task=task, dst_name=dst_name)
        env.run(until=60)
        result["simulated"] = True
        result["src"] = src_name
        result["dst"] = dst_name

        task_info = env.logger.task_info.get(0)
        if task_info and task_info[0] == 0:
            result["task_success"] = True
            trans_time, wait_time, exe_time = task_info[1]
            result["trans_time"] = round(trans_time, 3)
            result["wait_time"] = round(wait_time, 3)
            result["exe_time"] = round(exe_time, 3)
            # wait_time 在无排队时等于 trans_time，实际完成时间为传输加执行
            result["completion_time"] = round(trans_time + exe_time, 3)
            result["avg_node_energy"] = round(env.avg_node_energy(), 4)
        else:
            result["task_info"] = task_info
    except Exception as exc:  # 记录失败原因，避免单个配置中断全部实验
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for topology, filename in TOPOLOGIES:
        config = load_config(filename)
        graph = build_graph(config)
        n = graph.number_of_nodes()
        m = graph.number_of_edges()
        degrees = [degree for _, degree in graph.degree()]
        src_id, dst_id, longest_distance = farthest_pair(graph)

        fractions = single_node_failure(graph)
        removed, lcc_curve = targeted_removal(graph)

        metrics = {
            "config": str(CONFIG_DIR / filename),
            "num_nodes": n,
            "num_edges": m,
            "degree_min": min(degrees),
            "degree_max": max(degrees),
            "avg_degree": round(2 * m / n, 4),
            "diameter": nx.diameter(graph),
            "avg_shortest_path": round(nx.average_shortest_path_length(graph), 4),
            "density": round(nx.density(graph), 4),
            "avg_clustering": round(nx.average_clustering(graph), 4),
            "node_connectivity": nx.node_connectivity(graph),
            "edge_connectivity": nx.edge_connectivity(graph),
            "diameter_pair": [src_id, dst_id],
            "diameter_pair_distance": longest_distance,
            "single_node_failure_min_lcc": round(min(fractions), 4),
            "single_node_failure_mean_lcc": round(sum(fractions) / len(fractions), 4),
            "targeted_removal_order": removed,
            "targeted_removal_lcc": [round(value, 4) for value in lcc_curve],
        }
        metrics["raycloudsim"] = validate_in_raycloudsim(
            filename, src_id, dst_id
        )
        all_metrics[topology] = metrics

        ray = metrics["raycloudsim"]
        print(
            f"{topology:6s} | N={n} E={m} deg={metrics['avg_degree']:.2f} "
            f"diam={metrics['diameter']} asp={metrics['avg_shortest_path']:.3f} "
            f"kappa={metrics['node_connectivity']} "
            f"robust_min={metrics['single_node_failure_min_lcc']:.3f} "
            f"ray_load={ray['loaded']} ray_sim={ray.get('simulated', False)} "
            f"task_ok={ray.get('task_success', False)}"
        )

    payload = {
        "topologies": all_metrics,
        "order": [name for name, _ in TOPOLOGIES],
        "notes": {
            "single_node_failure": "移除单个节点后最大连通分量 / (N-1)",
            "targeted_removal": "每次移除当前度数最大的节点，纵轴为最大连通分量 / N",
        },
    }
    output_path = OUTPUT_DIR / "topology_metrics.json"
    with open(output_path, "w", encoding="utf-8") as fw:
        json.dump(payload, fw, ensure_ascii=False, indent=4)

    validation = {
        name: all_metrics[name]["raycloudsim"] for name, _ in TOPOLOGIES
    }
    with open(OUTPUT_DIR / "raycloudsim_validation.json", "w", encoding="utf-8") as fw:
        json.dump(validation, fw, ensure_ascii=False, indent=4)
    print(f"\nsaved {output_path}")
    print(f"saved {OUTPUT_DIR / 'raycloudsim_validation.json'}")


if __name__ == "__main__":
    main()
