from math import ceil, floor

from ga.graphics import Canvas
from ga.analysis import BASELINES, collect, summarize_effort
from ga.control import EFFORTS
from ga.records import FIGURES, RESULTS

NAVY, MUTED = "#142e43", "#506778"
COLORS = dict(zip(EFFORTS, ("#50637d", "#00847b", "#3067cc", "#9651ae")))


def header(chart, number, title):
    chart.text(68, 55, "遗传算法实验   /   EIL51     +     DEEPSEEK FLASH", 19, "#00766f", True)
    chart.text(1530, 55, f"0{number}   /   02", 20, MUTED, True, "end")
    chart.text(65, 124, title, 44, NAVY, True)
    chart.text(68, 169, "51 个城市    ·    最优路径长度 426    ·    每档 5 个配对种子    ·    每次 9,599 代，20 次模型调用", 22, MUTED)
    chart.line(68, 198, 1530, 198)


def finish(chart, footer):
    chart.line(68, 805, 1530, 805)
    chart.text(68, 855, footer, 21, MUTED)
    return chart.svg()


def overview(stats):
    chart = Canvas()
    header(chart, 1, "思考强度如何影响求解质量和 Token 用量？")
    chart.text(68, 260, "最终 Gap  /  %", 28, NAVY, True)
    chart.text(915, 260, "越低越好", 20, MUTED, False, "end")
    chart.text(1010, 260, "平均用量  /  万 Token", 28, NAVY, True)
    chart.line(966, 232, 966, 765)
    top = ceil(max(max(d["worst"], d["avg"]+d["sd"]) for d in stats.values())/2)*2
    y = lambda v: 682-365*v/top
    for i in range(5):
        v = i*top/4
        chart.line(122, y(v), 914, y(v))
        chart.text(105, y(v)+7, f"{v:g}", 19, MUTED, anchor="end")
    for k, c, dash in [("fixed", "#bf5a17", "10 6"), ("adaptive", "#68717d", "3 5")]:
        chart.line(122, y(stats[k]["avg"]), 914, y(stats[k]["avg"]), c, 2.5, dash)
        a=125 if k=="fixed" else 510
        chart.line(a, 769, a+42, 769, c, 3, dash)
        chart.text(a+53, 777, f'{BASELINES[k]}均值  {stats[k]["avg"]:.2f}%', 21, c, True)
    peak=max(d["tokens"] for d in stats.values())
    for i, k in enumerate(EFFORTS):
        d, c=stats[k], COLORS[k]
        x=220+i*198
        for j, v in enumerate(d["gaps"]):
            chart.dot(x-60+15*j, y(v), 6, c)
        x+=31
        low, high=y(d["avg"]-d["sd"]), y(d["avg"]+d["sd"])
        chart.line(x, low, x, high, c, 3)
        for b in [low, high]:
            chart.line(x-10, b, x+10, b, c, 3)
        chart.dot(x, y(d["avg"]), 11, "white")
        chart.dot(x, y(d["avg"]), 8, c)
        chart.text(x-31, 725, f'{k.title()}  {d["avg"]:.2f}', 23, c, True, "middle")
        b=326+i*113
        chart.text(1010, b, k.title(), 24, c, True)
        chart.text(1528, b, f'{d["tokens"]/10000:.2f}', 26, NAVY, True, "end")
        chart.box(1010, b+15, 518, 24, "#edf2f6", 5)
        chart.box(1010, b+15, 518*d["tokens"]/peak, 24, c, 5)
    chart.text(1010, 777, "含输入、输出及推理用量", 20, MUTED)
    return finish(chart, "每档左侧 5 个点依次对应种子 0–4，右侧圆点与误差线为均值 ± 1 个样本标准差。虚线为两组传统基线。")


def tradeoff(stats):
    chart = Canvas()
    header(chart, 2, "消耗更多 Token 能否换来更短的路线？")
    chart.text(68, 259, "平均 Gap  /  %", 28, NAVY, True)
    chart.text(937, 259, "按种子对照最终 Gap  /  %", 28, NAVY, True)
    chart.line(893, 230, 893, 760)
    lo=floor(min(stats[e]["avg"] for e in EFFORTS))
    hi=ceil(max(stats[e]["avg"] for e in EFFORTS))
    peak=ceil(max(r["tokens"] for r in stats.values())/50000)*5+5
    x=lambda v:145+665*v/peak
    y=lambda v:683-354*(v-lo)/(hi-lo)
    for i in range(5):
        value=lo+(hi-lo)*i/4
        chart.line(145, y(value), 810, y(value))
        chart.text(129, y(value)+7, f"{value:.2f}", 19, MUTED, anchor="end")
    for tick in range(0, peak+1, 10):
        chart.text(x(tick), 718, tick, 20, MUTED, anchor="middle")
    chart.text(476, 772, "平均用量 / 万 Token（越靠左下越好）", 21, MUTED, anchor="middle")
    for k in EFFORTS:
        a, b=x(stats[k]["tokens"]/10000), y(stats[k]["avg"])
        chart.dot(a, b, 10, COLORS[k])
        chart.text(a, b-21, k.title(), 22, COLORS[k], True, "middle")
    for j in range(5):
        chart.text(1090+99*j, 318, f"种子 {j}", 18, MUTED, anchor="middle")
    for i, k in enumerate((*BASELINES, *EFFORTS)):
        b=372+i*66
        if i==2:
            chart.line(935, b-40, 1530, b-40)
        chart.text(937, b, BASELINES.get(k, k.title()), 22, COLORS.get(k, NAVY), True)
        for j, v in enumerate(stats[k]["gaps"]):
            best=v==min(r["gaps"][j] for r in stats.values())
            a=1090+99*j
            if best:
                chart.box(a-45, b-32, 90, 44, "#d5f3e9", 7)
            chart.text(a, b, f"{v:.2f}", 22, "#006758" if best else NAVY, best, "middle")
    chart.text(938, 772, "浅绿色表示该种子下的最低 Gap（含并列）", 20, MUTED)
    return finish(chart, "同一列使用相同的 GA 种子。每档仅在一个实例上运行 5 次，结果用于选参，不能代表其他实例。")


def render(stats, output=FIGURES / "effort"):
    output.mkdir(parents=True, exist_ok=True)
    (output / "overview.svg").write_text(overview(stats))
    (output / "tradeoff.svg").write_text(tradeoff(stats))


if __name__ == "__main__":
    render(summarize_effort(collect(), RESULTS / "effort"))
