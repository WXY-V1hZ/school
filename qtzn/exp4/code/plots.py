from math import exp, floor, log
from shutil import which
from statistics import quantiles
from subprocess import run
from xml.sax.saxutils import escape

COLORS = ("#156C63", "#B6552A", "#345B9E")
INK = "#202C3A"
MUTED = "#4A5B6A"
GRID = "#DBE3E9"


def text(x, y, label, size=13, color=INK, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}">{escape(label)}</text>')


def line(x1, y1, x2, y2, color, width=1, extra=""):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}" {extra}/>')


def points(data):
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in data)


def save_plot(output, name, width, height, elements):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">'
           f'<rect width="{width}" height="{height}" fill="white"/>'
           '<g font-family="DejaVu Sans, sans-serif">' + "".join(elements) + "</g></svg>")
    magick = which("magick")
    if magick:
        filename = f"{name}.png"
        run([magick, "-units", "PixelsPerInch", "-density", "180", "svg:-",
             "-units", "PixelsPerInch", "-density", "180", str(output / filename)],
            input=svg.encode("utf-8"), check=True)
    else:
        filename = f"{name}.svg"
        (output / filename).write_text(svg, encoding="utf-8")
    return filename


def plot_convergence(output, groups, target, batch_size):
    width, height = 920, 440
    left, right, top, bottom = 89, 885, 67, 347
    quartiles = {
        method: [quantiles(values, n=4, method="inclusive")
                 for values in zip(*(result.history for result in results))]
        for method, results in groups.items()
    }
    rounds = len(next(iter(quartiles.values())))
    # 对数纵轴给后期的细小改善保留空间。
    shortest = min(rows[-1][0] for rows in quartiles.values())
    longest = max(rows[0][2] for rows in quartiles.values())
    low, high = log(shortest) - 0.055, log(longest) + 0.055

    def x_at(round_number):
        return left + (right - left) * (round_number - 1) / (rounds - 1)

    def y_at(length):
        return bottom - (log(length) - low) / (high - low) * (bottom - top)

    chart = [
        text(left, 33, "TSP convergence by tour evaluations", 22),
        text(left, 53, "Median and interquartile range across 10 seeds", 12, MUTED),
    ]
    for value in (6200, 6500, *range(7000, floor(exp(high)) + 1, 2000)):
        if value >= exp(low):
            y = y_at(value)
            chart.extend([line(left, y, right, y, GRID),
                          text(left - 9, y + 4, f"{value:,}", 12, MUTED, "end")])
    chart.append(f'<g transform="translate(23 {(top + bottom) / 2}) rotate(-90)">'
                 + text(0, 0, "Best-so-far tour length (log scale)", anchor="middle") + "</g>")
    for number in (1, 20, 40, 60, 80, 100):
        x = x_at(number)
        chart.extend([line(x, bottom, x, bottom + 5, MUTED),
                      text(x, bottom + 20, f"{number * batch_size:,}", 12, MUTED, "middle")])
    chart.extend([line(left, top, left, bottom, MUTED), line(left, bottom, right, bottom, MUTED),
                  text((left + right) / 2, bottom + 42, "Tour evaluations", anchor="middle")])

    for rows, color in zip(quartiles.values(), COLORS):
        lower = [(x_at(i), y_at(row[0])) for i, row in enumerate(rows, 1)]
        upper = [(x_at(i), y_at(row[2])) for i, row in enumerate(rows, 1)]
        chart.append(f'<polygon points="{points(lower + upper[::-1])}" '
                     f'fill="{color}" fill-opacity=".14"/>')
    chart.append(line(left, y_at(target), right, y_at(target), MUTED, 1, 'stroke-dasharray="5 4"'))

    for index, ((method, rows), color) in enumerate(zip(quartiles.items(), COLORS)):
        median = [(x_at(i), y_at(row[1])) for i, row in enumerate(rows, 1)]
        chart.append(f'<polyline points="{points(median)}" fill="none" stroke="{color}" '
                     'stroke-width="2.5" stroke-linejoin="round"/>')
        x = left + index * 137
        chart.extend([line(x, 414, x + 21, 414, color, 2.5), text(x + 28, 418, method)])
    x = left + len(quartiles) * 137
    chart.extend([line(x, 414, x + 21, 414, MUTED, 1, 'stroke-dasharray="5 4"'),
                  text(x + 28, 418, f"Shared target ({target:,.1f})")])
    return save_plot(output, "convergence", width, height, chart)


def plot_routes(output, cities, groups):
    chart = [text(24, 34, "Shortest observed tours", 22)]
    for index, ((method, results), color) in enumerate(zip(groups.items(), COLORS)):
        result = min(results, key=lambda run_result: run_result.length)
        origin_x = 24 + index * 367
        origin_y = 346
        scale = 0.176

        def xy(x, y):
            return origin_x + 38 + x * scale, origin_y - y * scale

        chart.append(text(origin_x, 69, method, 16, color))
        chart.append(text(origin_x, 90, f"Length {result.length:,.2f}  |  Seed {result.seed}", 12, MUTED))
        for value in (0, 500, 1000, 1500):
            x, y = xy(value, 0)
            chart.extend([line(x, y, x, xy(0, 1250)[1], GRID),
                          text(x, y + 18, f"{value:,}", 11, MUTED, "middle")])
        for value in (0, 400, 800, 1200):
            x, y = xy(0, value)
            chart.extend([line(x, y, xy(1650, 0)[0], y, GRID),
                          text(x - 6, y + 4, f"{value:,}", 11, MUTED, "end")])
        chart.append(text(xy(825, 0)[0], origin_y + 39, "X coordinate", 12, MUTED, "middle"))
        chart.append(f'<g transform="translate({origin_x - 9} {xy(0, 625)[1]}) rotate(-90)">'
                     + text(0, 0, "Y coordinate", 12, MUTED, "middle") + "</g>")
        route = result.route + result.route[:1]
        chart.append(f'<polyline points="{points(xy(*cities[i]) for i in route)}" '
                     f'fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for city in cities:
            x, y = xy(*city)
            chart.append(f'<circle cx="{x}" cy="{y}" r="3.2" fill="{INK}" '
                         'stroke="white" stroke-width=".9"/>')
    return save_plot(output, "routes", 1110, 402, chart)


def plot_results(output, cities, groups, target, batch_size):
    return (plot_convergence(output, groups, target, batch_size),
            plot_routes(output, cities, groups))
