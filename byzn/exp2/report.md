# 边缘计算网络的路径效率与节点失效鲁棒性

## 实验概述

在节点数固定为 10 的条件下，比较星型、环型、树型、全连接网状与分层混合型网络。实验关心两个问题。增加链路能在多大程度上缩短路径？能承受任意单节点失效的网络，在多个关键节点连续失效时能否保持连通？单任务仿真用于区分路径长度和目标节点算力对完成时间的影响。

## 实验方法

### 拓扑构造与资源分配

星型以 n0 为中心，环型依次连接相邻节点并闭合，树型从 n0 向下分叉，网状网络连接全部无序节点对。这四组的节点频率均为 20，缓冲容量为 100，链路带宽为 100。

混合型网络将 n0 至 n2 组成核心三角形，将 n3 至 n5 组成汇聚环，两层之间以三条链路一一连接。接入节点 n6、n7 同时连接 n3 和 n4，n8、n9 同时连接 n4 和 n5。由此形成 $3+3+3+8=17$ 条无向边。三个层级的计算频率依次为 40、25、10，缓冲容量为 200、150、100。核心内部、核心至汇聚、汇聚内部和接入链路的带宽依次为 100、80、60、25。

<details>
<summary>拓扑构造的分段实现</summary>

```python
import math

BASE_NODE = {
    "NodeType": "Node",
    "MaxCpuFreq": 20,
    "MaxBufferSize": 100,
    "IdleEnergyCoef": 0.01,
    "ExeEnergyCoef": 1.0,
}
```

环形坐标由等角度采样得到，节点间的连接关系另由边集决定。

```python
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
```

节点先继承统一的资源参数，再用分层配置覆盖相应属性。

```python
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
```

每条边记录两个端点和带宽，节点表与边表共同构成场景配置。

```python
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
```

星型固定中心端点，环型则通过取模使末节点接回首节点。

```python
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
```

树型的坐标体现节点层级，每个非根节点仅与一个父节点相连。

```python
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
```

全连接网络只枚举编号递增的节点对，避免重复添加无向边。

```python
def build_mesh():
    """网状：十个节点两两直连的完全图，作为全连接基准。"""
    positions = circle_positions(10, radius=40.0)
    edges = []
    for i in range(10):
        for j in range(i + 1, 10):
            edges.append((i, j, 100))
    return make_config(positions, edges)

```

混合型网络的节点按核心、汇聚和接入三个层级布置。

```python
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
```

混合型按节点编号设置各层算力与缓冲容量。

```python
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
```

边集依次描述核心互连、跨层连接、汇聚环和双归属接入。

```python
    edges = [
        (0, 1, 100),
        (1, 2, 100),
        (0, 2, 100),
        (0, 4, 80),
        (1, 3, 80),
        (2, 5, 80),
        (3, 4, 60),
        (4, 5, 60),
        (3, 5, 60),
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
```

</details>

### 路径与失效指标

将双向连接视为一条无向边。设节点数为 $N$，边数为 $E$，最短跳数为 $d(i,j)$。平均度、密度、平均最短路径和直径分别为

$$
\bar k=\frac{2E}{N},\quad \rho=\frac{2E}{N(N-1)},\quad
L=\frac{2}{N(N-1)}\sum_{i<j}d(i,j),\quad D=\max_{i,j}d(i,j).
$$

平均聚类系数衡量邻居之间的直接连接程度，节点连通度衡量网络抵抗节点移除的能力。记 $C(H)$ 为图 $H$ 中最大连通分量的节点数。单点试验每次从原图独立删除一个节点，报告最坏比例 $\min_v C(G-v)/(N-1)$。连续失效试验每轮删除当前度数最大的节点，同度时优先删除编号较小者。删除 $k$ 个节点后的比例为 $C(G_k)/N$，分母始终为原始节点数。

<details>
<summary>路径与失效指标的分段实现</summary>

```python
import networkx as nx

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
```

遍历所有源节点的最短路径，保留距离最大的一对端点。

```python
def farthest_pair(graph):
    """返回距离最远的一对节点，用于让验证任务经过最长路径。"""
    best = (-1, None, None)
    for src, lengths in nx.all_pairs_shortest_path_length(graph):
        for dst, distance in lengths.items():
            if distance > best[0]:
                best = (distance, src, dst)
    return best[1], best[2], best[0]
```

单点试验每次复制原图，保证不同节点的失效互不影响。

```python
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
```

连续移除试验保留前一轮的删点结果，并在剩余图上重新计算度数。

```python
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
```

两种失效试验使用同一张原始图，以便对照。

```python
graph = build_graph(config)
n = graph.number_of_nodes()
m = graph.number_of_edges()
degrees = [degree for _, degree in graph.degree()]
src_id, dst_id, longest_distance = farthest_pair(graph)

fractions = single_node_failure(graph)
removed, lcc_curve = targeted_removal(graph)
```

结构指标与失效比例统一保留四位小数，移除顺序用于解释曲线变化。

```python
metrics = {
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
```

</details>

### 直径端点间的任务验证

每张图选取一对最短距离等于直径的端点，在 RayCloudSim 中发送一个数据量为 20、每比特计算周期为 10、传输速率为 20 的任务。仿真窗口为 60 秒。五组日志中从生成到开始执行的时间都等于传输时间，因此本次验证可直接用传输时间与执行时间之和计算完成时间。

<details>
<summary>验证任务与时间记录的分段实现</summary>

```python
result = {}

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
```

仅在状态码为零时读取时延分量，避免把错误信息当作时间记录。

```python
task_info = env.logger.task_info.get(0)
if task_info and task_info[0] == 0:
    result["task_success"] = True
    trans_time, wait_time, exe_time = task_info[1]
    result["trans_time"] = round(trans_time, 3)
    result["wait_time"] = round(wait_time, 3)
    result["exe_time"] = round(exe_time, 3)
    result["completion_time"] = round(trans_time + exe_time, 3)
    result["avg_node_energy"] = round(env.avg_node_energy(), 4)
```

</details>

## 实验结果与分析

### 链路数量与路径长度

![图 1 星型、环型和树型的连接关系](output/topologies_star_ring_tree.png)

![图 2 全连接网状网络与分层混合型网络](output/topologies_mesh_hybrid.png)

| 拓扑 | N | E | 平均度 | 直径 | 平均最短路径 | 密度 | 聚类系数 | 节点连通度 | 单点失效最小连通比例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 星型 | 10 | 9 | 1.80 | 2 | 1.8000 | 0.2000 | 0.0000 | 1 | 0.1111 |
| 环型 | 10 | 10 | 2.00 | 5 | 2.7778 | 0.2222 | 0.0000 | 2 | 1.0000 |
| 树型 | 10 | 9 | 1.80 | 5 | 2.8222 | 0.2000 | 0.0000 | 1 | 0.4444 |
| 网状 | 10 | 45 | 9.00 | 1 | 1.0000 | 1.0000 | 1.0000 | 9 | 1.0000 |
| 混合型 | 10 | 17 | 3.40 | 3 | 1.7111 | 0.3778 | 0.5838 | 2 | 1.0000 |

![图 3 无向边数、直径与平均最短路径](output/metrics_structure.png)

星型与树型都只用了维持连通所需的 9 条边。星型的任意两个叶节点经中心即可互通，直径为 2。树型将分支分散到多个内部节点，跨分支通信最多需要 5 跳。环型仅比树型多一条边，平均距离从 2.8222 跳降至 2.7778 跳，主要收益体现在失效后的连通性。

混合型比全连接网络少用 28 条边，平均路径增加 0.7111 跳。与星型相比，混合型的平均距离略短，但直径增加了 1 跳。这说明局部直连可以缩短大量节点对的距离，同时保留少数较长的跨层路径。

### 单点失效与连续失效

![图 4 平均度、节点连通度与平均聚类系数](output/metrics_redundancy.png)

![图 5 独立移除单节点与按度连续移除节点后的连通分量](output/robustness_analysis.png)

星型失去中心后只剩孤立节点，最大分量为剩余节点的 $1/9$。树型在最坏情况下仍有 4 个节点互通。环型、混合型和全连接网络在任一节点失效后都能保持其余 9 个节点连通。

环型和混合型的节点连通度均为 2，聚类系数却分别为 0 和 0.5838。按度连续删除两个节点后，环型最大分量有 7 个节点，混合型只有 6 个。删除三个节点后，二者分别剩 5 个和 3 个节点处于最大分量中。混合型的双归属保护了单个接入节点，但四个接入节点都依赖 n4，冗余连接集中在少数汇聚节点上。较高的局部聚类系数并未带来更强的连续失效容忍能力。

### 跳数与任务完成时间

| 拓扑 | 加载节点数 | 有向链路数 | 验证端点 | 传输时间/s | 执行时间/s | 完成时间/s | 任务状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 星型 | 10 | 18 | n1 → n2 | 2 | 10 | 12 | 成功 |
| 环型 | 10 | 20 | n0 → n5 | 5 | 10 | 15 | 成功 |
| 树型 | 10 | 18 | n5 → n7 | 5 | 10 | 15 | 成功 |
| 网状 | 10 | 90 | n0 → n1 | 1 | 10 | 11 | 成功 |
| 混合型 | 10 | 34 | n1 → n8 | 3 | 20 | 23 | 成功 |

仿真器加载的有向链路数均为无向边数的两倍。四种同构配置中，目标节点执行时间均为 10 秒，每增加一跳，传输时间增加 1 秒。混合型从 n1 到 n8 只需 3 跳，比环型少 2 跳，但 n8 的计算频率只有 10，执行时间增加 10 秒，最终晚 8 秒完成。该结果反映了所选端点的资源差异，不能用单个任务的完成时间对整个网络的吞吐量排序。

## 结论

在十节点网络中，星型以最少的边取得了两跳直径，代价是中心失效后全部叶节点断开。混合型以 17 条边将平均路径控制在 1.7111 跳，并保持任意单点失效后的连通性。连续移除高连接度节点时，混合型比环型更早出现较大的分裂。仿真进一步表明，接入层算力差异足以抵消较短路径带来的时间收益。
