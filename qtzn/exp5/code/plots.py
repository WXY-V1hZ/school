from base64 import b64encode
from math import ceil, floor, log10
from subprocess import run

from pso import BOUND, STEPS, rastrigin_term

INK = "#142638"
MUTED = "#4B6070"
GRID = "#DCE5E9"
COLORS = {"fixed": "#176D82", "linear": "#B24D26"}
LABELS = {"fixed": "Fixed w = 0.5", "linear": "Linear w = 0.9 to 0.4"}


def text(x, y, label, size=14, color=INK, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}">{label}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def points(coordinates):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)


def circle(x, y, radius, fill, edge, width=1):
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{fill}" '
            f'stroke="{edge}" stroke-width="{width}"/>')


def save_png(magick, path, width, height, elements):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           '<rect width="100%" height="100%" fill="white"/>'
           '<g font-family="DejaVu Sans, sans-serif">' + "".join(elements) + "</g></svg>")
    run([magick, "-units", "PixelsPerInch", "-density", "180", "svg:-",
         "-units", "PixelsPerInch", "-density", "180", str(path)],
        input=svg.encode("utf-8"), check=True)


def plot_convergence(magick, output, curves, dimensions, repetitions):
    top, bottom, width, height = 101, 348, 1150, 450
    values = [value for (dimension, _), curve in curves.items() if dimension in dimensions
              for row in curve for value in row]
    # 只在对数图中对零值或低于显示精度的值使用绘图下限。
    floor_value = 1e-12
    low = floor(log10(max(min(values), floor_value)))
    high = ceil(log10(max(values)))

    def y_at(value):
        return bottom - (log10(max(value, floor_value)) - low) / (high - low) * (bottom - top)

    elements = [
        text(50, 34, "PSO convergence on Rastrigin", 24),
        text(50, 59, f"Median and interquartile range across {repetitions} paired seeds", color=MUTED),
        '<g transform="translate(19 225) rotate(-90)">'
        + text(0, 0, "Best objective (log scale)", anchor="middle") + "</g>",
        text(width / 2, 402, "Iteration", anchor="middle"),
    ]
    for index, dimension in enumerate(dimensions):
        left = 88 + 352 * index
        right = left + 300

        def x_at(step):
            return left + step / STEPS * (right - left)

        elements.append(text((left + right) / 2, 87, f"{dimension} dimensions", 16, anchor="middle"))
        for exponent in range(low, high + 1):
            y = y_at(10 ** exponent)
            elements.append(line(left, y, right, y))
            if index == 0:
                elements.append(text(left - 9, y + 4, f"1e{exponent}", 12, MUTED, "end"))
        for step in range(0, STEPS + 1, 20):
            x = x_at(step)
            elements.extend([line(x, top, x, bottom),
                             text(x, bottom + 20, str(step), 12, MUTED, "middle")])

        for inertia, color in COLORS.items():
            curve = curves[dimension, inertia]
            lower = [(x_at(i), y_at(row[0])) for i, row in enumerate(curve)]
            upper = [(x_at(i), y_at(row[2])) for i, row in enumerate(curve)]
            elements.append(f'<polygon points="{points(lower + upper[::-1])}" '
                            f'fill="{color}" fill-opacity=".15"/>')
        for inertia, color in COLORS.items():
            middle = [(x_at(i), y_at(row[1])) for i, row in enumerate(curves[dimension, inertia])]
            elements.append(f'<polyline points="{points(middle)}" fill="none" stroke="{color}" '
                            'stroke-width="2.6" stroke-linejoin="round"/>')
        elements.extend([line(left, top, left, bottom, MUTED),
                         line(left, bottom, right, bottom, MUTED)])

    for index, (inertia, color) in enumerate(COLORS.items()):
        x = 390 + 160 * index
        elements.extend([line(x, 426, x + 24, 426, color, 3),
                         text(x + 31, 431, LABELS[inertia])])
    save_png(magick, output / "convergence.png", width, height, elements)


def landscape_png(magick):
    size = 180
    terms = [rastrigin_term(-BOUND + (k + 0.5) / size * 2 * BOUND) for k in range(size)]
    maximum = 2 * max(terms)
    pixels = bytearray()
    for y in terms:
        for x in terms:
            shade = (x + y) / maximum
            pixels.extend(round(light - shade * span) for light, span in
                          ((248, 66), (251, 49), (248, 37)))
    ppm = f"P6\n{size} {size}\n255\n".encode("ascii") + pixels
    png = run([magick, "ppm:-", "png:-"], input=ppm, capture_output=True, check=True).stdout
    return b64encode(png).decode("ascii")


def plot_swarm(magick, output, examples):
    background = landscape_png(magick)
    top, size = 111, 252
    for inertia, result in examples.items():
        color = COLORS[inertia]
        elements = [
            text(50, 34, f"2D particle positions | {LABELS[inertia]}", 24),
            text(50, 60, f"Seed {result.seed} | Lighter background indicates lower objective",
                 color=MUTED),
        ]
        for index, (step, swarm) in enumerate(result.snapshots.items()):
            left = 72 + index * 308

            def xy(x, y):
                return (left + (x + BOUND) / (2 * BOUND) * size,
                        top + (BOUND - y) / (2 * BOUND) * size)

            center = left + size / 2
            elements.extend([
                text(center, 85, f"Iteration {step}", 16, anchor="middle"),
                text(center, 103, f"Best f = {result.history[step]:.4g}", 12, MUTED, "middle"),
                f'<image x="{left}" y="{top}" width="{size}" height="{size}" '
                f'xlink:href="data:image/png;base64,{background}"/>',
                f'<rect x="{left}" y="{top}" width="{size}" height="{size}" '
                f'fill="none" stroke="{MUTED}" stroke-width="1"/>',
                text(center, top + size + 40, "x1", anchor="middle"),
            ])
            for tick in (-4, -2, 0, 2, 4):
                x, y = xy(tick, tick)
                elements.extend([text(x, top + size + 18, str(tick), 12, MUTED, "middle"),
                                 text(left - 8, y + 4, str(tick), 12, MUTED, "end")])
            if index == 0:
                elements.append(f'<g transform="translate(35 {top + size / 2}) rotate(-90)">'
                                + text(0, 0, "x2", anchor="middle") + "</g>")
            elements.extend(circle(*xy(*particle), 4, color, "white") for particle in swarm)
            gx, gy = xy(*result.best_points[step])
            vertices = [(gx, gy - 7), (gx + 7, gy), (gx, gy + 7), (gx - 7, gy)]
            elements.append(f'<polygon points="{points(vertices)}" fill="#FDC64F" '
                            f'stroke="{INK}" stroke-width="1.3"/>')
        elements.extend([
            circle(405, 425, 4, color, "white"),
            text(416, 430, "Current particles"),
            '<polygon points="554,418 561,425 554,432 547,425" fill="#FDC64F" stroke="#142638"/>',
            text(567, 430, "Best position found so far"),
        ])
        save_png(magick, output / f"swarm_{inertia}.png", 980, 453, elements)
