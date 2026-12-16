import argparse
import csv
import json
from math import log1p
from pathlib import Path
from statistics import fmean

from ga.analysis import periods as decision_periods, replay
from ga.control import EFFORTS
from ga.graphics import Canvas
from ga.records import END, FIGURES, RESULTS, STEPS

COLORS = ("#495872", "#a05198", "#1264ce")
INK, MUTED = "#132d41", "#51677a"
LEFT, WIDTH = 212, 1330
LABEL = {"explore": "探索", "exploit": "开发", "maintain": "维持"}


def x(generation):
    return LEFT + generation * WIDTH / END


def panel(chart, title, subtitle, top, bottom, ticks, scale=float):
    lo, hi = map(scale, (ticks[0], ticks[-1]))

    def y(value):
        return bottom - (bottom-top) * (scale(value)-lo) / (hi-lo)

    chart.text(38, (top+bottom)/2-5, title, 23, bold=True)
    chart.text(38, (top+bottom)/2+23, subtitle, 16, MUTED)
    for tick in ticks:
        chart.text(198, y(tick)+6, f"{tick:g}", 17, MUTED, anchor="end")
        chart.polyline([(LEFT, y(tick)), (LEFT+WIDTH, y(tick))], "#dbe4ec", 1)
    return y


def draw(logs, effort):
    chart = Canvas()
    names = ("固定参数", "人工规则", f"Basic · {effort.title()}")
    chart.text(38, 52, "三种调参策略的搜索过程", 35, bold=True)
    chart.text(40, 89, "eil51    /    51 城市    ·    最优长度 426    ·    种群 16    ·    种子 0", 18, MUTED)
    for i, rows in enumerate(logs):
        a = 817 + 253*i
        chart.polyline([(a, 40), (a+39, 40)], COLORS[i], 4, ("none", "8 4", "none")[i])
        chart.text(a+50, 47, names[i], 21, COLORS[i], True)
        chart.text(a, 85, f'{rows[-1]["state"]["best"]:.0f}  /  {rows[-1]["gap_percent"]:.2f}%', 23, bold=True)

    for i, generation in enumerate(STEPS):
        a = x(generation)
        chart.polyline([(a, 117), (a, 797)], "#dfe7ee" if i%2==0 else "#edf2f6", 1.3)
        if i%2==0:
            chart.text(a, 828, generation, 18, MUTED, anchor="middle")

    gap = panel(chart, "最优 Gap", "% · log(1+Gap)", 123, 305, [0, 2, 6, 20, 70, 250], log1p)
    div = panel(chart, "种群多样性", "120 代均值", 350, 463, [0, .2, .4, .6])
    pc = panel(chart, "交叉概率", "每个子代", 516, 576, [0, .5, 1])
    pm = panel(chart, "变异概率", "每个子代", 623, 704, [0, .5, 1])
    details = []
    for i, rows in enumerate(logs):
        chart.parts.append(f'<g id="series{i}">')

        points = [(LEFT, gap(rows[0]["gap_percent"]))]
        for g in range(1, END+1):
            if rows[g]["gap_percent"] != rows[g-1]["gap_percent"]:
                points.extend([(x(g), points[-1][1]), (x(g), gap(rows[g]["gap_percent"]))])
        points.append((x(END), points[-1][1]))
        dash = ("none", "7 4", "none")[i]
        chart.polyline(points, COLORS[i], 4.8 if i==0 else 3, dash)
        means = [fmean(r["state"]["diversity"] for r in rows[g:g+120]) for g in range(0, END+1, 120)]
        chart.polyline([(x(j*120+59.5), div(v)) for j, v in enumerate(means)], COLORS[i], 2.8, dash)
        periods = list(decision_periods(rows))
        for d in periods:
            g, stop = d["start"], d["end"]
            if i == 2:
                y = 741
                mode = LABEL[d["strategy"]]
                fill, color = {"探索":("#c5e8e2", "#095c56"), "开发":("#ffdfa8", "#804600"),
                               "维持":("#e9eef4", "#455972")}[mode]
                chart.parts.append(f'<rect x="{x(g)+1}" y="{y}" width="{x(stop)-x(g)-2}" height="36" rx="4" fill="{fill}"/>')
                chart.text((x(g)+x(stop))/2, y+25, mode, 18, color, True, "middle")
        details.append(periods)

        for key, axis in [("crossover_rate", pc), ("mutation_rate", pm)]:
            points = [(x(d[k]), axis(d[key])) for d in periods for k in ("start", "end")]
            chart.polyline(points, COLORS[i], (7, 5, 3.4)[i], ("none", "5 7", "none")[i])
        chart.parts.append("</g>")
    chart.text(38, 766, "模型策略", 21, COLORS[2], True)
    chart.text(38, 828, "迭代代数", 18, MUTED)
    chart.text(38, 878, "每格为一个决策周期（480 代，末段 479 代）  ·  策略标签为模型自述  ·  固定与人工规则的交叉概率均为 0.90", 18, MUTED)
    chart.text(1542, 878, "图例数值为最终长度 / Gap", 18, MUTED, anchor="end")
    return chart.svg(), details, names[2]


def render(effort, output=FIGURES / "effort", data=RESULTS / "effort"):
    groups = ("fixed", "adaptive", effort)
    svg, details, model = draw(list(map(replay, groups)), effort)
    target = output / effort
    target.mkdir(parents=True, exist_ok=True)
    (target / "eil51.svg").write_text(svg)
    template = (Path(__file__).parent / "templates" / "eil51.html").read_text()
    payload = json.dumps(details, ensure_ascii=False).replace("<", r"\u003c")
    html = template.replace("__MODEL__", model).replace("__PERIODS__", payload).replace("{{chart}}", svg)
    (target / "eil51.html").write_text(html)

    (data / effort).mkdir(parents=True, exist_ok=True)
    with (data / effort / "eil51-periods.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", *details[0][0]])
        writer.writeheader()
        for group, periods in zip(groups, details):
            writer.writerows(dict(group=group, **p) for p in periods)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--effort", choices=EFFORTS, default="low")
    render(parser.parse_args().effort)
