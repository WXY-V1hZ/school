from math import ceil, floor, log1p
from statistics import mean

from ga.graphics import Canvas
from ga.analysis import PAIRS, STRATEGIES, convergence as timeline, deltas, load_runs, wins
from ga.records import END, FIGURES, GROUPS, INSTANCES, SEEDS, STEPS

INK, MUTED = "#142f42", "#526778"
COLORS = ("#526782", "#db7327", "#007d79")


def legend(chart, names, colors, x, y, dx):
    for i, (name, color) in enumerate(zip(names, colors)):
        chart.box(x+i*dx, y-19, 21, 21, color, 4)
        chart.text(x+i*dx+33, y, name, 24, INK, True)


def start(chart, title, show_groups=True):
    chart.text(60, 77, title, 40, INK, True)
    if show_groups:
        legend(chart, ("Fixed", "Adaptive", "LLM · High"), COLORS, 944, 69, 194)
    chart.polyline([(60, 113), (1540, 113)])


def ticks(chart, left, right, top, bottom, values, scale=float):
    def y(v):
        return bottom-(bottom-top)*(scale(v)-scale(values[0]))/(scale(values[-1])-scale(values[0]))
    for v in values:
        chart.polyline([(left, y(v)), (right, y(v))])
        chart.text(left-18, y(v)+8, f"{v:g}", 22, MUTED, anchor="end")
    return y


def final_gap(runs):
    chart = Canvas()
    start(chart, "平均最终 Gap（%）")
    values=[[mean(runs[n, s, k]["gap"] for n, s in PAIRS if name in (n, "平均")) for k in GROUPS]
            for name in (*INSTANCES, "平均")]
    top=ceil(max(map(max, values))*1.1/5)*5
    chart.box(1357, 148, 185, 707, "#eef5f6", 12)
    y=ticks(chart, 100, 1541, 190, 778, [i*top/5 for i in range(6)])
    for i, (name, row) in enumerate(zip((*INSTANCES, "平均"), values)):
        center=190+i*180
        chart.text(center, 828, name, 25, INK, True, "middle")
        for j, v in enumerate(row):
            x=center+(j-1)*54
            chart.box(x-22, y(v), 44, 778-y(v), COLORS[j], 3)
            chart.text(x, y(v)-13, f"{v:.2f}", 19, COLORS[j], True, "middle")
    return chart.svg()


def convergence(runs):
    chart = Canvas()
    start(chart, "平均 Gap（%）")
    gens=sorted(set(range(0, END, 12))|{END})
    _, *series = zip(*timeline(runs, gens))
    for left, right, begin, end in [(110, 713, 0, 2400), (833, 1530, 2400, END)]:
        indices=[i for i, g in enumerate(gens) if begin<=g<=end]
        peak=max(v[indices[0]] for v in series)
        if begin==0:
            axis=[20, 40, 80, 160, 320, 640]
            y=ticks(chart, left, right, 204, 760, axis, log1p)
            chart.text(left, 166, "log(1 + Gap)", 21, MUTED)
            marks=range(0, 2401, 480)
        else:
            chart.text(left, 166, "线性", 21, MUTED)
            low=5*floor(min(v[-1] for v in series)/5)
            increment=5
            y=ticks(chart, left, right, 204, 760, [low+i*increment for i in range(ceil((peak-low)/increment)+1)])
            marks=[2400, 3840, 5280, 6720, 8160, END]
        x=lambda g:left+(g-begin)*(right-left)/(end-begin)
        for g in marks:
            chart.text(x(g), 804, g, 22, MUTED, anchor="middle")
        for j, values in enumerate(series):
            chart.polyline([(x(gens[i]), y(values[i])) for i in indices], COLORS[j], 4.5, ("none", "12 5", "none")[j])
        chart.text((left+right)/2, 858, "迭代代数", 23, INK, anchor="middle")
    return chart.svg()


def paired(runs):
    chart = Canvas()
    start(chart, "配对 Gap 差值（百分点）", False)
    legend(chart, ("LLM 更低", "持平", "LLM 更高"), ("#007d79", "#e5eaf0", "#c45522"), 981, 70, 195)
    for j, ref in enumerate(GROUPS[:2]):
        a=62+759*j
        diff=deltas(runs, ref)
        w, t, l=wins(diff)
        chart.text(a, 179, f"LLM − {ref}", 29, INK, True)
        chart.text(a+687, 179, f"{w} 胜   {t} 平   {l} 负", 23, MUTED, anchor="end")
        chart.text(a, 240, "种子", 21, MUTED)
        for s in SEEDS:
            chart.text(a+188+s*112, 240, s, 22, MUTED, anchor="middle")
        for i, n in enumerate(INSTANCES):
            y=266+81*i
            chart.text(a, y+46, n, 24, INK, True)
            for s in SEEDS:
                v=diff[i*len(SEEDS)+s]
                x=a+134+s*112
                color="#007d79" if v<0 else "#c45522"
                opacity=min(1, 0.08+abs(v)/9)
                fill="#e9edf1" if not v else "#"+"".join(f"{round(255+(int(color[k:k+2], 16)-255)*opacity):02x}" for k in (1, 3, 5))
                chart.box(x, y, 107, 75, fill, 5)
                chart.text(x+53.5, y+46, f"{v:+.2f}" if v else "0", 23, "white" if opacity>.78 else INK, True, "middle")
    return chart.svg()


def behavior(runs):
    chart = Canvas()
    start(chart, "LLM · High 调参轨迹", False)
    legend(chart, ("探索", "开发", "维持"), ("#007d79", "#d57a31", "#9daec2"), 1060, 70, 166)
    x=lambda g:118+1412*g/END
    actions=[[runs[n, s, "LLM"]["periods"][i]["action"] for n, s in PAIRS] for i in range(len(STEPS) - 1)]
    chart.text(65, 170, "平均概率", 26, INK, True)
    legend(chart, ("交叉", "变异"), ("#3455a4", "#b34670"), 1150, 170, 171)
    y=ticks(chart, 118, 1530, 208, 429, [0, .25, .5, .75, 1])
    for key, color in (("crossover_rate", "#3455a4"), ("mutation_rate", "#b34670")):
        chart.polyline([(x(g), y(mean(a[key] for a in row))) for i, row in enumerate(actions) for g in STEPS[i:i+2]], color, 5)
    chart.text(65, 506, "策略占比（%）", 26, INK, True)
    y=ticks(chart, 118, 1530, 549, 772, [0, 25, 50, 75, 100])
    for i, row in enumerate(actions):
        count=0
        for mode, color in zip(STRATEGIES, ("#007d79", "#d57a31", "#9daec2")):
            before=count
            count+=sum(a["strategy"]==mode for a in row)
            chart.box(x(STEPS[i])+4, y(100*count/len(row)), x(STEPS[i+1])-x(STEPS[i])-8, 223*(count-before)/len(row), color)
    for g in STEPS[::2]:
        chart.text(x(g), 816, g, 22, MUTED, anchor="middle")
    chart.text(825, 867, "迭代代数", 23, INK, anchor="middle")
    return chart.svg()


def render(runs, output=FIGURES / "formal"):
    output.mkdir(parents=True, exist_ok=True)
    for name, draw in (("gap", final_gap), ("paired", paired), ("convergence", convergence), ("behavior", behavior)):
        (output / f"{name}.svg").write_text(draw(runs))


if __name__ == "__main__":
    render(load_runs())
