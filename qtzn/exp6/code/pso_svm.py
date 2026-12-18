from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
LOW, HIGH = np.array([-1., -2.]), np.array([2., 1.])
OUTPUT = Path(__file__).resolve().parents[1] / "output"


def prepare(x, y, train, valid):
    # 每折只用训练部分拟合标准化器
    scaler = StandardScaler().fit(x[train])
    return scaler.transform(x[train]), y[train], scaler.transform(x[valid]), y[valid]


def accuracy(params, folds):
    c, gamma = params
    correct = total = 0
    for x, y, xv, yv in folds:
        model = SVC(kernel="rbf", C=c, gamma=gamma).fit(x, y)
        correct += np.count_nonzero(model.predict(xv) == yv)
        total += len(yv)
    return correct / total


def pso(evaluate):
    # 两个参数均跨越三个数量级，在对数空间更新位置
    rng = np.random.default_rng(SEED)
    pos = rng.uniform(LOW, HIGH, (20, 2))
    velocity = np.zeros_like(pos)
    best = pos.copy()
    scores = np.full(len(pos), -np.inf)
    for step in range(50):
        current = np.array([evaluate(pair) for pair in 10**pos])
        improved = current > scores
        scores[improved] = current[improved]
        best[improved] = pos[improved]
        if step == 49:
            break
        leader = best[scores.argmax()]
        velocity = (0.7 * velocity
                    + 1.5 * rng.random(pos.shape) * (best - pos)
                    + 1.5 * rng.random(pos.shape) * (leader - pos))
        pos = np.clip(pos + velocity, LOW, HIGH)


def grid(evaluate):
    for pair in product(np.geomspace(0.1, 100, 25), np.geomspace(0.01, 10, 40)):
        evaluate(pair)


def plot(histories):
    image = Image.new("RGB", (1600, 840), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=30, anchor="mm", color="#20344a"):
        draw.text((x, y), value, font=ImageFont.load_default(size=size),
                  fill=color, anchor=anchor)

    label(70, 70, "Iris SVM   /   Best validation accuracy (%)", 44, "lm")
    bottom = int(min(h[0] for h in histories.values()) * 100) - 1
    def height(value):
        return 690 - (value - bottom) * 520 / (100 - bottom)

    for value in np.linspace(bottom, 100, 6):
        y = height(value)
        draw.line((150, y, 1510, y), "#dce4ed", 2)
        label(130, y, f"{value:.1f}", anchor="rm")
    for count in range(0, 1001, 200):
        label(150 + 1.36 * count, 730, str(count))
    label(830, 795, "Candidate evaluations")
    for i, (name, history) in enumerate(histories.items()):
        color = ["#087881", "#cb5420"][i]
        label(1130 + 220*i, 75, name, 34, color=color)
        points = []
        previous = height(history[0] * 100)
        for j, score in enumerate(np.maximum.accumulate(history), 1):
            x = 150 + 1.36*j
            y = height(score * 100)
            points.extend([(x, previous), (x, y)])
            previous = y
        draw.line(points, color, 11 if i == 0 else 5)
    OUTPUT.mkdir(exist_ok=True)
    image.save(OUTPUT / "search.png", dpi=(200, 200))


COLORS = ["#087881", "#cb5420"]


def canvas(title):
    image = Image.new("RGB", (1800, 940), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=30, anchor="mm", color="#20344a"):
        draw.text((x, y), value, font=ImageFont.load_default(size=size),
                  fill=color, anchor=anchor)

    label(70, 70, title, 44, "lm")
    return image, draw, label


def plot_space(samples, winners):
    image, draw, label = canvas("Iris SVM   /   Parameter search")
    label(1720, 70, "1,000 evaluations each   |   Ring = first best", 29, "rm")
    for i, (name, pairs) in enumerate(samples.items()):
        left = 160 + 870*i
        label(left+330, 155, name, 38, color=COLORS[i])
        label(left+330, 885, "C (log scale)")
        label(left-20, 188, "Gamma (log scale)", 26, "lm")
        for k in range(4):
            x = left + 220*k
            y = 780 - 180*k
            draw.line((x, 240, x, 780), "#dce4ed", 2)
            draw.line((left, y, left+660, y), "#dce4ed", 2)
            label(x, 824, f"{10**(k-1):g}")
            label(left-24, y, f"{10**(k-2):g}", anchor="rm")

        def point(pair):
            c, gamma = np.log10(pair) - LOW
            return left + 220*c, 780 - 180*gamma

        for pair in pairs:
            draw.circle(point(pair), 5, fill=COLORS[i])
        center = point(winners[name])
        draw.circle(center, 19, outline="white", width=9)
        draw.circle(center, 17, outline="#172338", width=5)
    image.save(OUTPUT / "parameter_space.png", dpi=(200, 200))


def plot_comparison(results):
    image, draw, label = canvas("Iris SVM   /   Search results")
    for i, name in enumerate(results):
        label(1390+220*i, 70, name, 34, color=COLORS[i])
    # 准确率共用百分比坐标，时间和次数分别从零起绘制
    groups = ["5-fold CV", "Test", "Search time (s)", "First best (evaluations)"]
    maxima = [100, 100, np.ceil(max(r[2] for r in results.values())),
              50*np.ceil(max(r[3] for r in results.values())/50)]
    for j, title in enumerate(groups):
        x = [140, 510, 955, 1430][j]
        label(x+135, 840, title, 29)
        for fraction in (0, 0.5, 1):
            y = 770 - fraction*540
            if j == 1:
                continue
            draw.line((x, y, x+(640 if j == 0 else 270), y), "#dce4ed", 2)
            label(x-14, y, f"{fraction*maxima[j]:g}", 25, "rm")
        for i, row in enumerate(results.values()):
            value = row[j]
            top = 770 - value/maxima[j]*540
            mid = x+70+130*i
            draw.rectangle((mid-51, top, mid+51, 770), COLORS[i])
            label(mid, top-32, ["%.2f%%", "%.2f%%", "%.3f", "%d"][j] % value, 28)
    image.save(OUTPUT / "comparison.png", dpi=(200, 200))


def main():
    x, y = load_iris(return_X_y=True)
    train, test = train_test_split(np.arange(len(y)), test_size=0.3,
                                   random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = [prepare(x, y, train[a], train[b]) for a, b in cv.split(x[train], y[train])]
    histories, winners = {}, {}
    samples, results = {}, {}
    for name, search in [("PSO", pso), ("Grid", grid)]:
        trials = []

        def evaluate(pair):
            score = accuracy(pair, folds)
            trials.append((score, pair))
            return score

        start = perf_counter()
        search(evaluate)
        elapsed = perf_counter() - start
        history = histories[name] = [score for score, _ in trials]
        # 并列时保留首次达到最高分的组合
        index = int(np.argmax(history))
        score, winners[name] = trials[index]
        c, gamma = winners[name]
        samples[name] = [pair for _, pair in trials]
        results[name] = [100*score, None, elapsed, index+1]
        print(f"{name}: C={c:.8g}, gamma={gamma:.8g}, CV={score:.2%}, "
              f"time={elapsed:.3f}s, first best={index+1}/{len(history)}")

    held_out = [prepare(x, y, train, test)]
    for name, pair in winners.items():
        test_score = accuracy(pair, held_out)
        results[name][1] = 100*test_score
        print(f"{name} test accuracy: {test_score:.2%}")
    plot(histories)
    plot_space(samples, winners)
    plot_comparison(results)


if __name__ == "__main__":
    main()
