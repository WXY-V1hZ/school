from collections import deque
from random import Random
from statistics import mean

W = [5, 6, 7, 4, 3, 8, 2, 9, 10, 1]
V = [10, 15, 20, 8, 5, 25, 3, 30, 35, 1]
CAP = 30
LENGTHS = (3, 5, 10)
SEEDS = range(100)


def items(x):
    return [i for i in range(len(W)) if x & (1 << i)]


# 状态的第 i 位表示是否装入物品 i
states = range(1 << len(W))
weight = [sum(W[i] for i in items(x)) for x in states]
value = [sum(V[i] for i in items(x)) for x in states]


def greedy():
    x = 0
    for i in sorted(range(len(W)), key=lambda i: -V[i] / W[i]):
        if weight[x] + W[i] <= CAP:
            x |= 1 << i
    return x


def search(length, seed, aspiration=True):
    rng = Random(seed)
    x = best = 0
    recent = deque([x], maxlen=length)
    path, curve = [x], [0]
    hits = 0
    for _ in range(100):
        # 有放回地抽取 20 次，按抽样顺序去重
        neighbors = dict.fromkeys(x ^ (1 << rng.randrange(len(W))) for _ in range(20))
        allowed = []
        for y in neighbors:
            if weight[y] > CAP:
                continue
            if y in recent:
                if not aspiration or value[y] <= value[best]:
                    continue
                hits += 1
            allowed.append(y)
        # 允许下降，无可用候选时原地等待一轮
        x = max(allowed, key=value.__getitem__, default=x)
        recent.append(x)
        if value[x] > value[best]:
            best = x
        path.append(x)
        curve.append(value[best])
    return best, path, curve, hits


def experiment():
    exact = max((x for x in states if weight[x] <= CAP), key=value.__getitem__)
    target = value[exact]
    for name, x in [('Exact', exact), ('Greedy', greedy())]:
        print(name, items(x), weight[x], value[x])
    runs = {}
    for length in LENGTHS:
        group = runs[length] = [search(length, seed) for seed in SEEDS]
        for seed, run in enumerate(group):
            assert run == search(length, seed, False)
        scores = [value[r[0]] for r in group]
        times = [r[2].index(target) for r in group if target in r[2]]
        print('tenure, min, mean, max, successes, mean first hit, aspirations') 
        print(length, min(scores), mean(scores), max(scores), len(times),
              mean(times) if times else None, sum(r[3] for r in group))
        x, path, curve, _ = group[0]
        print('seed 0', items(x), weight[x], value[x], curve.index(value[x]),
              [value[y] for y in path[:21]])
    return runs, target


def chart(filename, title, curves, start, end, low, high, step, stairs=False):
    from pathlib import Path
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new('RGB', (1600, 880), 'white')
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=30, anchor='mm', color='#20344a'):
        draw.text((x, y), str(text), font=ImageFont.load_default(size=size),
                  fill=color, anchor=anchor)

    def px(t):
        return 140 + 1380 * (t-start) / (end-start)

    def py(v):
        return 735 - 530 * (v-low) / (high-low)

    label(75, 65, title, 46, 'lm')
    for v in range(low, high+1, step):
        draw.line((140, py(v), 1520, py(v)), '#dce4ed', 2)
        label(110, py(v), v, anchor='rm')
    for t in range(start, end+1, (end-start)//10):
        label(px(t), 777, t)
    label(830, 841, 'Iteration')
    for i, (name, data) in enumerate(curves.items()):
        color = ['#087881', '#c54a18', '#5744b4'][i]
        left = 140 + 420*i
        draw.line((left, 142, left+60, 142), color, 8)
        label(left+80, 142, name, 32, 'lm', color)
        points = []
        for t in range(start, end+1):
            if stairs and points:
                points.append((px(t), py(data[t-1])))
            points.append((px(t), py(data[t])))
        draw.line(points, color, 10-3*i)
        if not stairs:
            for point in points:
                draw.circle(point, 7, fill=color)
        offset = ([10, 0, -4] if stairs else [8, -6])[i]
        label(1550, points[-1][1] + offset, data[end], 25, 'lm', color)
    out = Path(__file__).resolve().parents[1] / 'output'
    out.mkdir(exist_ok=True)
    image.save(out / filename, dpi=(200, 200))


if __name__ == '__main__':
    runs, target = experiment()
    rates = {}
    for length, group in runs.items():
        rates[f'Tenure {length}'] = [
            100 * sum(r[2][t] == target for r in group) // len(group) for t in range(101)
        ]
        print(length, 'mean distinct states', mean(len(set(r[1])) for r in group))
    chart('success.png', 'Runs reaching the exact optimum (%)',
          rates, 0, 100, 0, 100, 20, True)
    _, path, curve, _ = runs[5][1]
    chart('trajectory.png', 'Knapsack value   /   Tenure 5, seed 1',
          {'Current value': [value[x] for x in path], 'Best so far': curve},
          4, 34, 60, 100, 5)
