import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "output"


# 对应 TASK.pdf 实验要求，长名称分行显示。
LABELS = {
    "Baseline": "基础版本",
    "Unroll 1x4": "1×4 循环展开",
    "Register 1x4": "1×4 循环展开 + 寄存器",
    "Register 4x4": "4×4 循环展开 + 寄存器",
    "IKJ": "优化连续访存",
    "Blocking": "Cache Blocking / 矩阵分块",
    "Combined": "Cache Blocking + 优化连续访存\n+ 4×4 循环展开 + 寄存器",
}


def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    # Noto CJK 字体集合的第 3 个字体为简体中文。
    return ImageFont.truetype(f"NotoSansCJK-{style}.ttc", size, index=2)


def chart(rows, field, title, unit, direction, target):
    # 只对已有指标做绘图坐标映射。
    values = [float(row[field]) for row in rows]
    maximum = max(values)
    image = Image.new("RGB", (1920, 1140), "white")
    draw = ImageDraw.Draw(image)
    ink, muted = "#142C45", "#50677A"
    draw.text((90, 55), title, font=font(62, True), fill=ink)
    first = rows[0]
    subtitle = (f"CPU 矩阵乘法    /    N = {first['n']}    /    "
                f"Runs: {first['runs']}    /    {direction} is better")
    draw.text((94, 160), subtitle, font=font(32), fill=muted)
    draw.line((90, 251, 1830, 251), fill="#CFDCE6", width=3)
    for index, (row, value) in enumerate(zip(rows, values)):
        y = 335 + index * 111
        color = "#00796D" if value == (min(values) if direction == "Lower" else maximum) else "#396EA7"
        label = LABELS.get(row["algorithm"], row["algorithm"])
        draw.multiline_text((94, y), label, anchor="lm", font=font(31), fill=ink)
        draw.rectangle((565, y-25, 1470, y+25), fill="#EFF3F7")
        draw.rectangle((565, y-25, 565+905*value/maximum, y+25), fill=color)
        draw.text((1825, y), f"{value:.5g}{unit}", anchor="rm", font=font(36, True), fill=color)
    image.save(target, dpi=(200, 200))
    print(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="绘制验证数据")
    check = parser.parse_args().check
    source = OUTPUT / ("check.csv" if check else "results.csv")
    if not source.exists():
        parser.error(f"未找到 {source}，请先运行 C 实验程序")
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    prefix = "check_" if check else ""
    for field, title, unit, direction, name in [
        ("mean_s", "运行时间均值", " s", "Lower", "execution_time"),
        ("speedup", "Speedup over Baseline", "x", "Higher", "speedup"),
        ("gflops", "Floating-point throughput", " GFLOPS", "Higher", "gflops"),
    ]:
        chart(rows, field, title, unit, direction, OUTPUT / f"{prefix}{name}.png")


if __name__ == "__main__":
    main()
