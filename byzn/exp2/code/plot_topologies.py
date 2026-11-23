"""绘制五种拓扑的结构图、指标对比图与鲁棒性分析图。"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

WORKSPACE = Path(__file__).resolve().parents[2]
CODE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = CODE_DIR / "configs"
OUTPUT_DIR = WORKSPACE / "exp2" / "output"
METRICS_FILE = OUTPUT_DIR / "topology_metrics.json"

# 采用 dataviz 参考调色板的前五个分类色槽
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
EDGE_COLOR = "#a6a49c"

DISPLAY_NAME = {
    "star": "Star",
    "ring": "Ring",
    "tree": "Tree",
    "mesh": "Mesh",
    "hybrid": "Hybrid",
}
COLOR = dict(zip(["star", "ring", "tree", "mesh", "hybrid"], PALETTE))


def apply_style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": SECONDARY,
            "axes.titlecolor": INK,
            "xtick.color": SECONDARY,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def load_all():
    with open(METRICS_FILE, "r", encoding="utf-8") as fr:
        payload = json.load(fr)
    graphs = {}
    for topology in payload["order"]:
        with open(CONFIG_DIR / f"{topology}_topo.json", "r", encoding="utf-8") as fr:
            config = json.load(fr)
        graph = nx.Graph()
        for node in config["Nodes"]:
            graph.add_node(
                node["NodeId"],
                name=node["NodeName"],
                pos=(node["LocX"], node["LocY"]),
            )
        for edge in config["Edges"]:
            graph.add_edge(
                edge["SrcNodeID"], edge["DstNodeID"], bandwidth=edge["Bandwidth"]
            )
        graphs[topology] = graph
    return payload, graphs


def draw_topology_panel(ax, graph, title, metrics):
    pos = nx.get_node_attributes(graph, "pos")
    nx.draw_networkx_edges(
        graph, pos, ax=ax, edge_color=EDGE_COLOR, width=1.4, alpha=0.85
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_color=PALETTE[0],
        node_size=470,
        edgecolors=SURFACE,
        linewidths=2.0,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        labels={node: f"n{node}" for node in graph.nodes},
        font_size=7.5,
        font_family="DejaVu Sans",
        font_weight="bold",
        font_color="white",
        ax=ax,
    )
    ax.set_title(
        f"{title} Topology\n"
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


def save_common_topologies(payload, graphs):
    names = [("star", "Star"), ("ring", "Ring"), ("tree", "Tree")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), dpi=200)
    for ax, (key, title) in zip(axes, names):
        draw_topology_panel(ax, graphs[key], title, payload["topologies"][key])
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "topologies_star_ring_tree.png", dpi=200)
    plt.close(fig)


def save_mesh_hybrid(payload, graphs):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8), dpi=200)
    draw_topology_panel(
        axes[0], graphs["mesh"], "Mesh", payload["topologies"]["mesh"]
    )
    handles = draw_hybrid_panel(
        axes[1], graphs["hybrid"], payload["topologies"]["hybrid"]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Mesh and Proposed Hybrid Topology",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.16, wspace=0.05)
    fig.savefig(OUTPUT_DIR / "topologies_mesh_hybrid.png", dpi=200)
    plt.close(fig)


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


def save_metric_charts(payload):
    keys = payload["order"]
    topo = payload["topologies"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
    format_bar_axis(
        axes[0],
        keys,
        [topo[k]["num_edges"] for k in keys],
        "Edge Count",
        "Number of undirected links",
        "{:.0f}",
    )
    format_bar_axis(
        axes[1],
        keys,
        [topo[k]["diameter"] for k in keys],
        "Network Diameter",
        "Hops",
        "{:.0f}",
    )
    format_bar_axis(
        axes[2],
        keys,
        [topo[k]["avg_shortest_path"] for k in keys],
        "Average Shortest Path",
        "Hops",
        "{:.2f}",
    )
    fig.suptitle(
        "Topology Structure Metrics", fontsize=14, fontweight="bold", color=INK
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_structure.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
    format_bar_axis(
        axes[0],
        keys,
        [topo[k]["avg_degree"] for k in keys],
        "Average Degree",
        "Neighbors per node",
        "{:.2f}",
    )
    format_bar_axis(
        axes[1],
        keys,
        [topo[k]["node_connectivity"] for k in keys],
        "Node Connectivity",
        "Minimum nodes to disconnect",
        "{:.0f}",
    )
    format_bar_axis(
        axes[2],
        keys,
        [topo[k]["avg_clustering"] for k in keys],
        "Clustering Coefficient",
        "Average local clustering",
        "{:.2f}",
    )
    fig.suptitle(
        "Topology Redundancy Metrics", fontsize=14, fontweight="bold", color=INK
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_redundancy.png", dpi=200)
    plt.close(fig)


def save_robustness(payload):
    keys = payload["order"]
    topo = payload["topologies"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=200)

    ax = axes[0]
    x = np.arange(len(keys))
    width = 0.36
    mean_values = [topo[k]["single_node_failure_mean_lcc"] for k in keys]
    worst_values = [topo[k]["single_node_failure_min_lcc"] for k in keys]
    bars_mean = ax.bar(
        x - width / 2,
        mean_values,
        width=width,
        color=PALETTE[0],
        edgecolor="none",
        label="Mean over all single failures",
    )
    bars_worst = ax.bar(
        x + width / 2,
        worst_values,
        width=width,
        color=PALETTE[1],
        edgecolor="none",
        label="Worst single failure",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAME[k] for k in keys])
    ax.set_ylabel("Largest component / (N - 1)")
    ax.set_title(
        "Single-Node Failure Resilience",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        pad=8,
    )
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    for bars in (bars_mean, bars_worst):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=SECONDARY,
            )

    ax = axes[1]
    removed_counts = np.arange(1, 11)
    markers = ["o", "s", "^", "D", "v"]
    for key, marker in zip(keys, markers):
        curve = topo[key]["targeted_removal_lcc"]
        ax.plot(
            removed_counts,
            curve,
            color=COLOR[key],
            marker=marker,
            markersize=6.5,
            linewidth=2.0,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label=DISPLAY_NAME[key],
        )
    ax.set_xlabel("Nodes removed (highest degree first)")
    ax.set_ylabel("Largest component / N")
    ax.set_title(
        "Targeted Node Removal",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        pad=8,
    )
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(removed_counts)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")

    fig.suptitle(
        "Topology Robustness Analysis", fontsize=14, fontweight="bold", color=INK
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.22, wspace=0.24)
    fig.savefig(OUTPUT_DIR / "robustness_analysis.png", dpi=200)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_style()
    payload, graphs = load_all()
    save_common_topologies(payload, graphs)
    save_mesh_hybrid(payload, graphs)
    save_metric_charts(payload)
    save_robustness(payload)
    for name in [
        "topologies_star_ring_tree.png",
        "topologies_mesh_hybrid.png",
        "metrics_structure.png",
        "metrics_redundancy.png",
        "robustness_analysis.png",
    ]:
        print(f"saved {OUTPUT_DIR / name}")


if __name__ == "__main__":
    main()
