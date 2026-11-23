# 1 边缘智能计算实验二：网络拓扑结构实验

## 1.1 实验背景与目标

在边缘智能计算系统中，计算节点之间的连接方式直接决定了任务传输的时延、网络资源的利用效率以及系统面对节点故障时的可用性。星型、环型、树型和网状结构分别代表了集中式、对等式、层次式和全互联式的典型组织方式，而实际边缘计算场景往往需要把多种结构组合起来，以较低的网络开销获得可接受的时延与冗余。本实验以 RayCloudSim 为仿真平台，使用其标准 JSON 配置格式构造五种各含十个节点的网络拓扑，并设计一种适用于边缘计算的分层混合型拓扑；随后通过 RayCloudSim 的 `Scenario` 与 `Env` 加载配置并执行短任务验证配置可用性，再使用 networkx 计算平均度、直径、平均最短路径、连通度和节点移除后的最大连通分量等指标，为不同拓扑的特点比较和混合型拓扑的设计分析提供定量依据。

## 1.2 实验环境与文件组织

实验在已经配置好的 uv 虚拟环境中完成，Python 版本为 3.14.8，使用的核心依赖包括 networkx 3.7、matplotlib 3.11.2、simpy 4.1.2 与 numpy 2.5.4，RayCloudSim 以顶层绝对导入的方式从工作区中的 `RayCloudSim-main` 目录加载。代码全部位于 `exp2/code` 目录，其中 [generate_configs.py](code/generate_configs.py) 负责以程序化方式生成五个拓扑配置文件，生成的 `star_topo.json`、`ring_topo.json`、`tree_topo.json`、`mesh_topo.json` 和 `hybrid_topo.json` 保存在 `exp2/code/configs` 目录；[analyze_topologies.py](code/analyze_topologies.py) 负责把配置转换为 networkx 图、计算结构指标、执行单节点故障与定向移除实验，并调用 RayCloudSim 完成加载和短仿真验证；[plot_topologies.py](code/plot_topologies.py) 负责绘制拓扑结构图、指标对比图和鲁棒性曲线。所有数值结果写入 [topology_metrics.json](output/topology_metrics.json) 和 [raycloudsim_validation.json](output/raycloudsim_validation.json)，所有图片以 200 dpi 保存到 `exp2/output` 目录，图片中的标题、坐标轴和图例均使用英文，以规避中文字体在 matplotlib 中的渲染问题。

# 2 实验方法

## 2.1 RayCloudSim 拓扑配置的生成

### 2.1.1 配置格式与生成流程

RayCloudSim 的拓扑配置由 `Nodes` 与 `Edges` 两个数组组成。每个节点必须提供 `NodeType`、`NodeName`、`NodeId`、`MaxCpuFreq`、`MaxBufferSize`、`LocX`、`LocY`、`IdleEnergyCoef` 和 `ExeEnergyCoef` 字段，其中 `NodeId` 必须从零开始严格递增，节点名称在同一配置内保持唯一；每条边提供 `EdgeType`、`SrcNodeID`、`DstNodeID` 和 `Bandwidth` 字段，当 `EdgeType` 为 `Link` 时，RayCloudSim 会自动生成正反两个方向的链路，因此一条无向边在内部会对应两条有向链路。为了便于复现和避免手工复制 JSON 时产生编号或边表错误，本实验没有直接手写五个配置文件，而是由 [generate_configs.py](code/generate_configs.py) 统一生成节点坐标、节点属性和边表，再用 `json.dump` 写出。生成流程如图 1 所示，先生成五个配置，再分别进入 RayCloudSim 加载验证与 networkx 指标计算两条支路，最后汇总为指标文件并驱动可视化。

```mermaid
flowchart LR
    A[generate_configs.py] --> B[五个拓扑 JSON 配置]
    B --> C[RayCloudSim Scenario/Env 加载]
    B --> D[networkx 图与结构指标]
    C --> E[极短任务仿真验证]
    D --> F[topology_metrics.json]
    E --> G[raycloudsim_validation.json]
    F --> H[plot_topologies.py]
    G --> H
    H --> I[output 目录下的 PNG 图片]
```

配置生成器的核心是坐标生成函数与配置组装函数。`circle_positions` 负责生成环形布局，`make_config` 负责补齐 RayCloudSim 要求的全部节点字段并把三元组边表转换为标准边对象，`main` 则按固定文件名依次调用五个构造函数。这样既保证了五种拓扑共享同一套字段约定，也保证了节点编号、坐标和边表之间的对应关系不会因为手工编辑而漂移。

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
```

### 2.1.2 五种拓扑的构造规则

五种拓扑均使用十个节点，以便在相同规模下比较结构差异。星型拓扑以节点 `n0` 为中心，其余九个节点作为叶子直接连接到中心，共九条边；环型拓扑把十个节点按圆周顺序首尾相接，共十条边；树型拓扑采用平衡二叉树的连接方式，根节点 `n0` 连接 `n1` 与 `n2`，`n1` 继续连接 `n3`、`n4`，`n2` 连接 `n5`、`n6`，`n3` 再连接 `n7`、`n8`，`n4` 连接 `n9`，共九条边；网状拓扑采用十个节点的完全图，任意两个节点之间都有直连链路，共四十五条边；混合型拓扑由三角形核心、环形汇聚层和双归属接入层组成，共十七条边。五种拓扑的构造函数如下，其中混合型拓扑的节点属性与分层链路带宽也在该函数中一并给出。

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
        (0, 1, 100), (0, 2, 100),
        (1, 3, 100), (1, 4, 100),
        (2, 5, 100), (2, 6, 100),
        (3, 7, 100), (3, 8, 100),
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
```

## 2.2 拓扑指标的提取与实验验证

### 2.2.1 基于 networkx 的结构指标

把 RayCloudSim 配置转换为无向 networkx 图之后，实验计算了节点数 $N$、边数 $E$、平均度、直径、平均最短路径、密度、平均聚类系数、节点连通度和边连通度。平均度定义为

$$
\bar{k} = \frac{2E}{N}
$$

平均最短路径长度定义为所有无序节点对之间最短距离的均值，

$$
L = \frac{1}{N(N-1)} \sum_{i \ne j} d_{ij}
$$

其中 $d_{ij}$ 表示节点 $i$ 与节点 $j$ 之间的最短跳数。网络直径取所有节点对最短距离的最大值。节点连通度 $\kappa$ 表示使图断开或退化为单个节点所需移除的最少节点数，边连通度则对应最少边数，两者都用于衡量拓扑的冗余程度。除了这些静态指标，实验还逐个移除每个节点并计算剩余图的最大连通分量占比，

$$
R_{\text{worst}} = \min_{v \in V} \frac{|C_{\max}(G-v)|}{N-1}
$$

该值越小，说明某个单节点故障越容易把网络切成互不相通的碎片。定向移除实验则每轮移除当前度数最大的节点，并记录第 $t$ 轮之后最大连通分量占原始节点数的比例 $R_t = |C_{\max}^{(t)}|/N$，用来观察高节点度节点连续失效时的退化速度。对应的实现如下。

```python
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
```

### 2.2.2 RayCloudSim 加载与短仿真

RayCloudSim 的 `BaseScenario` 负责解析配置并建立 `Infrastructure`，`Env` 则在 `Scenario` 之上建立 simpy 仿真环境、能量记录器和任务监控器。由于 `BaseScenario` 的 `status` 是抽象方法，验证脚本定义了一个只返回空状态的 `TopologyScenario` 子类，把每个配置文件传入该子类即可完成节点与链路的加载。随后为每个拓扑选择距离最远的一对节点，构造一个大小为 20 bit、每比特 10 个 CPU 周期、传输速率为 20 bit/s 的任务，从源节点发送到目标节点，并运行到仿真时间 60 s；任务成功时，`EnvLogger` 会记录传输时间、排队时间与执行时间。选择直径端点作为源和目的，是为了让验证任务经过该拓扑中最长的一条最短路径，从而同时覆盖多跳链路和中间节点的转发逻辑。验证类与验证函数完整实现如下。

```python
class TopologyScenario(BaseScenario):
    """只用于加载与验证拓扑的极简 Scenario。"""

    def status(self, node_name=None, link_args=None):
        return None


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
```

### 2.2.3 可视化实现

可视化使用 matplotlib 完成，统一采用浅色背景、细线网格和 `DejaVu Sans` 字体，所有标题、坐标轴和图例使用英文。为了满足单个 PNG 不超过三个子图的要求，星型、环型与树型被放在同一张 1×3 图中，网状与混合型放在另一张 1×2 图中；指标对比图按每张三子图拆成结构指标图与冗余指标图，鲁棒性分析图则包含单节点故障柱状图与定向移除曲线两个子图。拓扑结构图直接读取配置文件中的 `LocX` 与 `LocY`，因此图中节点的位置与 RayCloudSim 内部的位置信息一致；混合型图中还按核心、汇聚、接入三个层级着色，并用线宽表示链路带宽等级。核心绘图函数如下，完整的指标柱状图与鲁棒性曲线绘制逻辑见 [plot_topologies.py](code/plot_topologies.py)。

```python
def draw_hybrid_panel(ax, graph, metrics):
    pos = nx.get_node_attributes(graph, "pos")
    widths = []
    for u, v, data in graph.edges(data=True):
        bandwidth = data["bandwidth"]
        if bandwidth >= 100:
            width = 2.2
        elif bandwidth >= 80:
            width = 1.8
        elif bandwidth >= 60:
            width = 1.5
        else:
            width = 1.0
        widths.append(width)
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        edge_color=EDGE_COLOR,
        width=widths,
        alpha=0.9,
    )

    tiers = {
        "Core (mesh)": ({0, 1, 2}, PALETTE[0]),
        "Aggregation (ring)": ({3, 4, 5}, PALETTE[1]),
        "Access (dual-homed)": ({6, 7, 8, 9}, PALETTE[2]),
    }
    for _, (nodes, color) in tiers.items():
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=sorted(nodes),
            ax=ax,
            node_color=color,
            node_size=500,
            edgecolors=SURFACE,
            linewidths=2.0,
        )

    nx.draw_networkx_labels(
        graph,
        pos,
        labels={node: f"n{node}" for node in (0, 1, 2, 3, 4, 5)},
        font_size=7.5,
        font_family="DejaVu Sans",
        font_weight="bold",
        font_color="white",
        ax=ax,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        labels={node: f"n{node}" for node in (6, 7, 8, 9)},
        font_size=7.5,
        font_family="DejaVu Sans",
        font_weight="bold",
        font_color=INK,
        ax=ax,
    )
    ax.set_title(
        f"Hybrid Topology\n"
        f"{metrics['num_nodes']} nodes | {metrics['num_edges']} links | "
        f"diameter {metrics['diameter']}",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.10)
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markersize=9,
            label=label,
        )
        for label, (_, color) in tiers.items()
    ]


def format_bar_axis(ax, keys, values, title, ylabel, fmt):
    x = np.arange(len(keys))
    bars = ax.bar(
        x,
        values,
        width=0.62,
        color=[COLOR[key] for key in keys],
        edgecolor="none",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAME[key] for key in keys])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    top = max(values) if max(values) > 0 else 1.0
    ax.set_ylim(0, top * 1.20)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + top * 0.035,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=SECONDARY,
        )
```

## 2.3 混合型拓扑的设计

### 2.3.1 分层结构与设计依据

纯星型结构部署成本低，但中心节点一旦失效就会导致全部叶子失联；纯环型结构具有两条独立路径，但任意两节点之间的平均跳数随节点数线性增长；纯树型结构符合层次化管理习惯，却把根节点和上层链路变成了单点瓶颈；完全网状结构时延最低、冗余最高，但边数随节点数平方增长，在边缘侧既增加了布线成本，也增加了路由和能耗开销。混合型拓扑的设计目标是在层次化管理、局部低时延和故障冗余之间取得平衡，因此把节点划分为核心层、汇聚层和接入层：核心层由三个节点组成三角形全网状连接，承担跨汇聚域的计算与转发；汇聚层由三个节点组成环形，既与核心节点一对一相连，又在彼此之间保留冗余通道；接入层四个节点分别双归属到两个汇聚节点，形成局部星型接入。该结构如图 2 所示，核心层的三角形提供核心内部任意两点的一跳可达，汇聚层的环提供单节点故障时的替代路径，接入层的双归属保证单个汇聚节点失效时接入节点仍可通过另一个汇聚节点接入核心。

```mermaid
graph TD
    C0((n0 核心)) --- C1((n1 核心))
    C1 --- C2((n2 核心))
    C2 --- C0
    C1 --- A0((n3 汇聚))
    C0 --- A1((n4 汇聚))
    C2 --- A2((n5 汇聚))
    A0 --- A1
    A1 --- A2
    A2 --- A0
    A0 --- E0((n6 接入))
    A1 --- E0
    A0 --- E1((n7 接入))
    A1 --- E1
    A1 --- E2((n8 接入))
    A2 --- E2
    A1 --- E3((n9 接入))
    A2 --- E3
```

从图论角度看，该设计同时包含三角形、环和星型三种局部结构。核心层的三个节点两两相连，局部聚类系数为 1；汇聚层与核心层共同形成多个三角形，使全图平均聚类系数达到 0.5838，明显高于星型、环型和树型的 0；每个接入节点的度数为 2，且两条上行链路分别指向不同的汇聚节点，因此任意单个汇聚节点被移除后，接入节点仍然保留一条可达路径。与完全网状结构相比，该设计只使用十七条链路，约为十个节点完全图四十五条链路的 37.78%，却把直径控制在 3 跳，把平均最短路径控制在 1.7111 跳。

### 2.3.2 节点容量与链路带宽

为了让拓扑结构与边缘计算的分级处理能力相匹配，混合型拓扑在节点容量和链路带宽上也采用分层配置。三个核心节点使用最高的 `MaxCpuFreq` 40 和 `MaxBufferSize` 200，三个汇聚节点使用 25 和 150，四个接入节点使用 10 和 100；链路带宽从核心层到接入层依次为 100、80、60 和 25。这样的配置使核心层能够承载跨域计算和较大的任务缓冲，汇聚层承担域内聚合与转发，接入层则以较低成本连接终端设备。具体配置如表 1 所示。

表 1 混合型拓扑的分层容量与链路带宽配置

| 层级 | 节点编号 | MaxCpuFreq | MaxBufferSize | 链路带宽 |
| --- | --- | --- | --- | --- |
| 核心层 | n0、n1、n2 | 40 | 200 | 100 |
| 汇聚层 | n3、n4、n5 | 25 | 150 | 80（核心—汇聚）、60（汇聚环） |
| 接入层 | n6、n7、n8、n9 | 10 | 100 | 25 |

# 3 实验结果与分析

## 3.1 拓扑结构与配置验证

### 3.1.1 五种拓扑的结构形态

星型、环型和树型的结构如图 3 所示。星型图中所有叶子都直接连接到中心 `n0`，视觉上呈现单中心辐射形态；环型图中十个节点构成一个闭合圆环，任意节点只有两个邻居；树型图中根节点位于顶部，节点按父子关系逐层向下分叉，叶节点集中在底部。三种结构在十个节点规模下的边数分别为 9、10 和 9，说明它们都属于稀疏拓扑，但稀疏性带来的时延与冗余特性并不相同。

![星型、环型与树型拓扑结构](output/topologies_star_ring_tree.png)

网状与混合型的结构如图 4 所示。网状图呈现十个节点的完全连接，任意两个节点之间都有一条直连边，视觉上形成密集的交叉连线；混合型图则清楚地分为三个层次，顶部的三个蓝色节点构成三角形核心，中部的三个橙色节点构成环形汇聚层，底部的四个绿色节点以双归属方式接入两个汇聚节点。混合型图的线宽还反映了带宽等级，核心链路最粗，接入链路最细，与表 1 的容量配置一致。

![网状与混合型拓扑结构](output/topologies_mesh_hybrid.png)

### 3.1.2 RayCloudSim 验证结果

五个配置文件均被 RayCloudSim 的 `TopologyScenario` 成功加载，加载后的节点数均为 10；由于 `EdgeType` 为 `Link` 的边会自动生成正反两个方向，加载后的有向链路数分别为 18、20、18、90 和 34，正好对应各拓扑无向边数的两倍。每个拓扑都执行了一条从直径端点到另一端的短任务，五个任务全部成功完成，说明配置中的节点编号、边表、带宽和位置字段都能被 RayCloudSim 正确解析，且拓扑中存在可达路径。验证结果如表 2 所示，表中传输时间由最短路径跳数决定，执行时间由目标节点的 `MaxCpuFreq` 决定，完成时间为传输时间与执行时间之和。混合型拓扑的完成时间较长，是因为验证任务落在 `MaxCpuFreq` 为 10 的接入节点上，这属于容量配置差异，不应直接当作拓扑性能差异。

表 2 RayCloudSim 加载与短任务验证结果

| 拓扑 | 加载节点数 | 有向链路数 | 验证端点 | 传输时间/s | 执行时间/s | 完成时间/s | 任务状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 星型 | 10 | 18 | n1 → n2 | 2 | 10 | 12 | 成功 |
| 环型 | 10 | 20 | n0 → n5 | 5 | 10 | 15 | 成功 |
| 树型 | 10 | 18 | n5 → n7 | 5 | 10 | 15 | 成功 |
| 网状 | 10 | 90 | n0 → n1 | 1 | 10 | 11 | 成功 |
| 混合型 | 10 | 34 | n1 → n8 | 3 | 20 | 23 | 成功 |

## 3.2 结构指标对比

### 3.2.1 开销与路径效率

五种拓扑的结构指标汇总于表 3。星型和树型的边数最少，均为 9，平均度均为 1.8；环型有 10 条边，平均度为 2；网状有 45 条边，平均度达到 9；混合型有 17 条边，平均度为 3.4。边数和平均度反映了部署成本与每节点的连接负担，网状结构在这两个指标上远高于其他结构，混合型则处于稀疏结构与完全图之间。密度指标进一步说明了这一点，星型和树型的密度为 0.2，环型为 0.2222，混合型为 0.3778，网状为 1。

表 3 五种拓扑的结构指标

| 拓扑 | N | E | 平均度 | 直径 | 平均最短路径 | 密度 | 聚类系数 | 节点连通度 | 单节点最坏 LCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 星型 | 10 | 9 | 1.80 | 2 | 1.8000 | 0.2000 | 0.0000 | 1 | 0.1111 |
| 环型 | 10 | 10 | 2.00 | 5 | 2.7778 | 0.2222 | 0.0000 | 2 | 1.0000 |
| 树型 | 10 | 9 | 1.80 | 5 | 2.8222 | 0.2000 | 0.0000 | 1 | 0.4444 |
| 网状 | 10 | 45 | 9.00 | 1 | 1.0000 | 1.0000 | 1.0000 | 9 | 1.0000 |
| 混合型 | 10 | 17 | 3.40 | 3 | 1.7111 | 0.3778 | 0.5838 | 2 | 1.0000 |

路径效率的对比见图 5。星型拓扑的直径为 2，平均最短路径为 1.8，任意两个叶子之间的通信都必须经过中心节点；环型拓扑的直径达到 5，平均最短路径为 2.7778，说明在十个节点的规模下，环上节点对之间的绕行已经比较明显；树型拓扑的直径同样为 5，平均最短路径为 2.8222，略高于环型，原因是树的两个较深分支之间必须经过根节点；网状拓扑的直径为 1，平均最短路径为 1，所有节点对都能一跳直达；混合型拓扑的直径为 3，平均最短路径为 1.7111，已经低于星型的 1.8，并显著低于环型和树型，同时只使用了网状结构 37.78% 的链路。

![拓扑结构与路径指标对比](output/metrics_structure.png)

### 3.2.2 连通性与局部聚集

连通性与局部聚集指标见图 6。节点连通度方面，星型和树型均为 1，意味着只要移除中心节点或关键上层节点就能使网络断开；环型和混合型均为 2，说明至少需要同时移除两个节点才能破坏连通性；网状为 9，具有最强的节点冗余。平均聚类系数方面，星型、环型和树型均为 0，因为它们不包含三角形；网状为 1，因为任意三个节点都两两相连；混合型为 0.5838，介于稀疏结构和完全图之间，其聚类主要来自核心层的三角形、汇聚层的环以及核心与汇聚之间的交叉连接。这个结果说明混合型拓扑并不是简单地把几种结构拼接在一起，而是在局部形成了可替代的三角形通道，从而在较低平均度下获得了较高的局部冗余。

![拓扑冗余与聚类指标对比](output/metrics_redundancy.png)

## 3.3 鲁棒性分析

单节点故障与定向节点移除的实验结果如图 7 所示。左图给出了逐个移除每个节点时最大连通分量占剩余节点比例的平均值和最坏值。星型拓扑的最坏值仅为 0.1111，移除中心节点后其余九个叶子全部成为孤立节点，平均值虽然达到 0.9111，但这只是因为大多数叶子故障不会影响中心；树型拓扑的最坏值为 0.4444，移除 `n1` 后剩余图被切成多个子树，最大分支只包含四个节点；环型、网状和混合型的最坏值均为 1.0000，说明任意单个节点失效后剩余九个节点仍然保持连通。混合型拓扑在单节点故障场景下与环型和网状持平，明显优于星型和树型。

右图给出了按当前最高度数优先移除节点时的退化曲线。网状拓扑在移除前四个节点时仍能保持较大的连通分量，曲线下降最慢；环型拓扑呈近似线性下降，但每一步都保留一个连通的路径分量；混合型拓扑在移除度数最高的汇聚节点 `n4` 后最大连通分量降到 0.9，随后移除 `n3` 降到 0.6，说明其高节点度汇聚节点是定向攻击下的薄弱环节；星型拓扑在第一次移除中心节点后就降到 0.1，树型拓扑在移除 `n1` 后降到 0.4，两者的定向移除退化都很快。由此可见，混合型拓扑对随机单节点故障具有与环型、网状相同的强鲁棒性，但在多个高节点度节点连续失效的定向攻击下不如网状和环型平缓，这是层次化结构用较低部署成本换取的代价。

![拓扑鲁棒性分析](output/robustness_analysis.png)

# 4 思考题讨论

## 4.1 Q1：不同网络拓扑结构的特点和优势

星型拓扑的最大特点是结构简单、中心化管理明确和部署成本低。十个节点只需要九条链路，平均度为 1.8，任意两个叶子节点之间的通信最多经过两跳，因此直径仅为 2，平均最短路径为 1.8；在边缘计算中，这种结构适合以一个网关或边缘服务器为中心、多个终端围绕其接入的小型场景。星型的优势在于配置简单、中心节点可以统一调度资源和执行策略、故障定位容易；劣势同样来自中心化，中心节点的处理能力和带宽会成为全局瓶颈，一旦中心失效，剩余节点之间的最大连通分量比例只有 0.1111，节点连通度仅为 1，说明它不具备抵御中心节点故障的能力。

环型拓扑的特点是每个节点的度数相同，均为 2，链路首尾相接形成单一闭合回路。十个节点的环使用十条边，结构与星型、树型一样稀疏，但任意节点都拥有两条方向不同的路径，节点连通度为 2，单节点故障后的最大连通分量比例保持为 1，说明它不会因为某个节点失效而把网络切成碎片。环型的优势在于结构对称、路由规则简单、单节点故障下仍保持连通，适合节点数量有限且对确定性要求较高的场景；它的劣势是路径效率随规模下降明显，十个节点时直径已经达到 5，平均最短路径为 2.7778，跨环通信需要逐跳转发，端到端时延和链路负载会随环长累积，而且新增节点需要打断原有链路。

树型拓扑的特点是层次清晰，节点按照根、分支、叶子的关系组织，天然适合边缘计算中“云中心—边缘汇聚—终端接入”的分级管理。十个节点的平衡树只使用九条边，平均度为 1.8，与星型相同，但它的通信路径不是单中心辐射，而是沿父子链逐层转发；这种结构便于按区域聚合数据、按层级分配计算任务，也便于扩展成更大的层次网络。树型的劣势在于根节点和上层链路是关键单点，节点连通度为 1，最坏单节点故障后的最大连通分量比例只有 0.4444；同时十个节点时直径达到 5，平均最短路径为 2.8222，深层节点之间的通信需要经过共同祖先，跨分支流量的时延较高。

网状拓扑的特点是全互联，十个节点两两直连，共四十五条边，平均度为 9，密度和平均聚类系数均为 1。网状的优势最直接，任意两个节点之间只有一跳，直径为 1，平均最短路径为 1，节点连通度和边连通度均为 9，单节点故障后剩余九个节点仍然完全连通，因此具有最低的通信时延和最强的冗余能力。网状适合核心机房、小型高性能集群或对可靠性要求极高的核心层；它的劣势是链路数量随节点数平方增长，十个节点就需要四十五条链路，布线成本、接口数量、能耗和路由控制复杂度都远高于稀疏结构，在边缘侧大规模终端接入场景中通常难以直接采用。

## 4.2 Q2：混合型网络拓扑结构分析

本实验设计的混合型拓扑把三角形网状核心、环形汇聚层和双归属星型接入层组合在一起，其结构图见图 4，设计图见图 2。核心层的三个节点 `n0`、`n1`、`n2` 两两直连，保证核心内部任意两点一跳可达，并在任意单个核心节点失效时仍保留另外两个核心节点之间的直连路径；汇聚层的三个节点 `n3`、`n4`、`n5` 组成三角形环，同时分别与一个核心节点相连，使汇聚层内部和汇聚层到核心层都存在替代路径；接入层的四个节点 `n6` 至 `n9` 各自连接两个汇聚节点，形成双归属接入，单个汇聚节点失效时接入节点仍然可以通过另一条上行链路进入核心。这样的分层设计与边缘计算中终端数量多、接入流量局部集中、跨域计算集中在核心的业务形态相一致。

从定量指标看，混合型拓扑使用十个节点和十七条链路，平均度为 3.4，密度为 0.3778，直径仅为 3，平均最短路径为 1.7111，节点连通度为 2，单节点故障最坏情况下的最大连通分量比例为 1.0000，平均聚类系数为 0.5838。与星型相比，混合型多使用八条链路，但把最坏单节点故障的最大连通分量比例从 0.1111 提升到 1.0000，把节点连通度从 1 提升到 2；与树型相比，混合型多使用八条链路，把直径从 5 降到 3，把平均最短路径从 2.8222 降到 1.7111，把最坏单节点故障比例从 0.4444 提升到 1.0000；与环型相比，混合型多使用七条链路，把直径从 5 降到 3，把平均最短路径从 2.7778 降到 1.7111，同时保持节点连通度为 2 和单节点故障最坏比例为 1.0000；与网状相比，混合型节省二十八条链路，链路数仅为网状的 37.78%，代价是直径从 1 增加到 3、平均最短路径从 1 增加到 1.7111、节点连通度从 9 降到 2，但在单节点故障场景下仍能保持与网状相同的 1.0000 最大连通分量比例。

混合型拓扑的优势在于把冗余放在了最需要的位置，而不是在整个网络中均匀铺设。接入层采用双归属，使数量最多、单点价值相对较低的接入节点获得了两条上行路径；汇聚层采用环，使三个汇聚节点之间可以互相接管流量；核心层采用三角形全网状，使最关键的核心节点之间保持一跳可达和单节点容错。与完全网状相比，这种按层级分配冗余的方式用 37.78% 的链路数换来了较低的平均最短路径和完整的单节点容错，适合边缘计算中核心节点少、汇聚节点适中、接入节点多的典型规模分布。它的局限也很明确，节点连通度只有 2，意味着两个关键节点同时失效时仍可能把部分接入节点隔离；定向移除实验显示，移除度数最高的汇聚节点 `n4` 后最大连通分量降到 0.9，继续移除 `n3` 后降到 0.6，说明汇聚节点是定向攻击下的薄弱环节。因此该拓扑适合单点故障是主要风险、部署成本受到约束、且接入层规模较大的边缘计算场景，而不适合要求任意多节点同时失效仍保持全连通的极端高可用核心网络。

# 5 结论

本实验使用 RayCloudSim 的标准配置格式程序化生成了星型、环型、树型、网状和混合型五种各含十个节点的网络拓扑，五个配置文件均被 `TopologyScenario` 与 `Env` 成功加载，并各自完成了一条经过直径端点的短任务，验证了节点编号、边表、带宽、位置和容量字段的可用性。基于 networkx 的指标计算表明，星型以九条链路获得两跳直径，但节点连通度仅为 1，中心节点故障会使最大连通分量降到 0.1111；环型和树型同样稀疏，直径均为 5，平均最短路径分别为 2.7778 和 2.8222，其中环型具有两条独立路径而树型存在上层单点；网状使用四十五条链路获得直径 1、平均最短路径 1 和节点连通度 9，但部署成本最高。所设计的混合型拓扑以三角形网状核心、环形汇聚层和双归属接入层组合出十七条链路，直径为 3，平均最短路径为 1.7111，节点连通度为 2，单节点故障最坏情况下的最大连通分量比例为 1.0000，在低于网状 62.22% 的链路开销下实现了优于星型、环型和树型的路径效率与单节点容错能力。实验完成了五种拓扑的创建、验证、指标分析和混合型拓扑设计，Q1 与 Q2 均已结合计算数据得到回答。
