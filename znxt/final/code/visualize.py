"""从实验 CSV 绘制加速比与各轮计时，不重新计算性能指标。"""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "output"
BLUE, GREEN, RUST, INK = "#295EAC", "#007461", "#B74B16", "#213548"
SIZES = [512, 1024, 2048, 4096]


def read(device, n, initial=False):
    folder = OUT / "initial" if initial else OUT
    with (folder / f"{device}_{n}.csv").open() as f:
        return {r["algorithm"]: r for r in csv.DictReader(f)}


@lru_cache(None)
def font(size, bold):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{style}.ttc", size, index=2)


def chart(name, labels, series, ticks, unit, baseline=None):
    image = Image.new("RGB", (1800, 860), "white")
    d = ImageDraw.Draw(image)

    def text(x, y, s, color=INK, size=36, anchor="mm", bold=False):
        d.text((x, y), str(s), font=font(size, bold), fill=color, anchor=anchor)

    def height(v):
        return round(715 - 530 * (v-ticks[0]) / (ticks[-1]-ticks[0]))

    def mark(x, y, i, color):
        box = (x-13, y-13, x+13, y+13)
        if i == 0:
            d.ellipse(box, color)
        elif i == 1:
            d.rectangle(box, color)
        else:
            d.polygon([(x, y-17), (x+16, y+12), (x-16, y+12)], color)

    text(40, 66, unit, size=40, anchor="lm", bold=True)
    for v in ticks:
        y = height(v)
        d.line((172,y,1750,y), "#8B9EAD" if v == baseline else "#DCE4EB",
               5 if v == baseline else 3)
        text(144, y, f"{v:.2f}" if baseline else str(v), anchor="rm")
    xs = [round(172+(i+.5)*1578/len(labels)) for i in range(len(labels))]
    for x, label in zip(xs, labels):
        text(x, 793, label, size=40, bold=True)
    for i, (title, color, values) in enumerate(series):
        lx = 490 + i*440
        mark(lx, 66, i, color)
        text(lx+33, 66, title, color, 36, "lm", True)
        points = [(x, height(v)) if v is not None else None for x,v in zip(xs, values)]
        # 缺测规模不插值，避免暗示存在初版 2048 阶数据。
        for p,q in zip(points, points[1:]):
            if p and q:
                d.line((*p,*q), color, 7)
        for p,v in zip(points,values):
            if p is None:
                continue
            x,y = p
            mark(x,y,i,color)
            offset = -48 if i == 1 else 46
            if baseline is None and i == 1 and p == points[0]:
                offset = 46
            if baseline is None and i == 0:
                offset = -48
            value = Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            text(x,y+offset,value,color,35,bold=True)
    image.save(OUT / name, dpi=(240,240))


def speeds(device, alg):
    return [float(read(device,n)[alg]["speedup"]) for n in SIZES]


if __name__ == "__main__":
    chart("cpu_speedup.png", SIZES, [
        ("显式 AVX2", BLUE, speeds("cpu","avx2")),
        ("AVX2 + FMA", GREEN, speeds("cpu","avx2_fma"))],
        [.90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.25, 1.30], "加速比（倍）", 1.)
    initial = [float(read("gpu",n,True)["async_double"]["speedup"])
               if n != 2048 else None for n in SIZES]
    chart("gpu_speedup.png", SIZES, [
        ("宽访存单缓冲", BLUE, speeds("gpu","async_single")),
        ("宽访存双缓冲", GREEN, speeds("gpu","async_double")),
        ("初版双缓冲", RUST, initial)],
        [.90,.95,1.,1.05,1.10,1.15,1.20], "加速比（倍）", 1.)
    rows = read("gpu",4096)
    chart("gpu_rounds.png", ["第一轮","第二轮","第三轮"], [
        (title,color,[float(rows[key][f"ms{r}"]) for r in (1,2,3)])
        for title,color,key in [("异步单缓冲",BLUE,"async_single"),
                                ("V5",RUST,"v5"),("异步双缓冲",GREEN,"async_double")]],
        [28,29,30,31,32,33,34,35], "单次耗时（ms）")
