"""程序化生成五种 RayCloudSim 网络拓扑配置。"""

import json
import math
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "configs"

# 基础节点属性，保证各拓扑可在 RayCloudSim 中直接加载
BASE_NODE = {
    "NodeType": "Node",
    "MaxCpuFreq": 20,
    "MaxBufferSize": 100,
    "IdleEnergyCoef": 0.01,
    "ExeEnergyCoef": 1.0,
}


def circle_positions(count, radius=38.0, center=(50.0, 50.0), start=math.pi / 2):
    """按等角度间隔生成环形坐标，从正上方开始顺时针排列。"""
    cx, cy = center
    positions = {}
    for i in range(count):
        angle = start - 2 * math.pi * i / count
        positions[i] = (
            round(cx + radius * math.cos(angle), 2),
            round(cy + radius * math.sin(angle), 2),
        )
    return positions


def make_config(positions, edges, node_attrs=None):
    """把坐标、边和可选节点属性组装成 RayCloudSim 配置字典。"""
    node_attrs = node_attrs or {}
    nodes = []
    for node_id in sorted(positions):
        x, y = positions[node_id]
        attrs = dict(BASE_NODE)
        attrs.update(node_attrs.get(node_id, {}))
        nodes.append(
            {
                "NodeType": attrs["NodeType"],
                "NodeName": f"n{node_id}",
                "NodeId": node_id,
                "MaxCpuFreq": attrs["MaxCpuFreq"],
                "MaxBufferSize": attrs["MaxBufferSize"],
                "LocX": x,
                "LocY": y,
                "IdleEnergyCoef": attrs["IdleEnergyCoef"],
                "ExeEnergyCoef": attrs["ExeEnergyCoef"],
            }
        )

    edge_list = []
    for src, dst, bandwidth in edges:
        edge_list.append(
            {
                "EdgeType": "Link",
                "SrcNodeID": src,
                "DstNodeID": dst,
                "Bandwidth": bandwidth,
            }
        )
    return {"Nodes": nodes, "Edges": edge_list}


def build_star():
    """星型：一个中心节点连接其余九个叶子节点。"""
    positions = {0: (50.0, 50.0)}
    for i in range(1, 10):
        angle = 2 * math.pi * (i - 1) / 9
        positions[i] = (
            round(50.0 + 38.0 * math.cos(angle), 2),
            round(50.0 + 38.0 * math.sin(angle), 2),
        )
    edges = [(0, i, 100) for i in range(1, 10)]
    return make_config(positions, edges)


def build_ring():
    """环型：十个节点首尾相接构成单一闭合回路。"""
    positions = circle_positions(10)
    edges = [(i, (i + 1) % 10, 100) for i in range(10)]
    return make_config(positions, edges)


def build_tree():
    """树型：根节点向下分叉的平衡二叉树，共十个节点。"""
    positions = {
        0: (50.0, 92.0),
        1: (30.0, 68.0),
        2: (70.0, 68.0),
        3: (18.0, 44.0),
        4: (42.0, 44.0),
        5: (58.0, 44.0),
        6: (82.0, 44.0),
        7: (10.0, 20.0),
        8: (26.0, 20.0),
        9: (42.0, 20.0),
    }
    edges = [
        (0, 1, 100),
        (0, 2, 100),
        (1, 3, 100),
        (1, 4, 100),
        (2, 5, 100),
        (2, 6, 100),
        (3, 7, 100),
        (3, 8, 100),
        (4, 9, 100),
    ]
    return make_config(positions, edges)


def build_mesh():
    """网状：十个节点两两直连的完全图，作为全连接基准。"""
    positions = circle_positions(10, radius=40.0)
    edges = []
    for i in range(10):
        for j in range(i + 1, 10):
            edges.append((i, j, 100))
    return make_config(positions, edges)


def build_hybrid():
    """混合型：三角形网状核心 + 环形汇聚层 + 双归属星型接入层。"""
    positions = {
        0: (50.0, 92.0),
        1: (26.0, 74.0),
        2: (74.0, 74.0),
        3: (16.0, 48.0),
        4: (50.0, 42.0),
        5: (84.0, 48.0),
        6: (10.0, 20.0),
        7: (34.0, 20.0),
        8: (66.0, 20.0),
        9: (90.0, 20.0),
    }

    # 分层容量：核心 > 汇聚 > 接入，体现边缘计算的分级处理能力
    node_attrs = {
        0: {"MaxCpuFreq": 40, "MaxBufferSize": 200},
        1: {"MaxCpuFreq": 40, "MaxBufferSize": 200},
        2: {"MaxCpuFreq": 40, "MaxBufferSize": 200},
        3: {"MaxCpuFreq": 25, "MaxBufferSize": 150},
        4: {"MaxCpuFreq": 25, "MaxBufferSize": 150},
        5: {"MaxCpuFreq": 25, "MaxBufferSize": 150},
        6: {"MaxCpuFreq": 10},
        7: {"MaxCpuFreq": 10},
        8: {"MaxCpuFreq": 10},
        9: {"MaxCpuFreq": 10},
    }

    edges = [
        # 核心层三角形全网状连接
        (0, 1, 100),
        (1, 2, 100),
        (0, 2, 100),
        # 核心节点一对一下挂汇聚节点
        (0, 4, 80),
        (1, 3, 80),
        (2, 5, 80),
        # 汇聚层三个节点组成环形冗余通道
        (3, 4, 60),
        (4, 5, 60),
        (3, 5, 60),
        # 接入节点双归属到两个汇聚节点
        (3, 6, 25),
        (4, 6, 25),
        (3, 7, 25),
        (4, 7, 25),
        (4, 8, 25),
        (5, 8, 25),
        (4, 9, 25),
        (5, 9, 25),
    ]
    return make_config(positions, edges, node_attrs=node_attrs)


def main():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "star_topo.json": build_star,
        "ring_topo.json": build_ring,
        "tree_topo.json": build_tree,
        "mesh_topo.json": build_mesh,
        "hybrid_topo.json": build_hybrid,
    }
    for filename, builder in builders.items():
        config = builder()
        path = CONFIG_DIR / filename
        with open(path, "w", encoding="utf-8") as fw:
            json.dump(config, fw, ensure_ascii=False, indent=4)
        print(f"generated {path} ({len(config['Nodes'])} nodes, {len(config['Edges'])} edges)")


if __name__ == "__main__":
    main()
