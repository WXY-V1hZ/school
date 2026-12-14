"""Run with .venv/bin/python pilot.py from this directory. Standard library only."""
import csv
import json
import math
import multiprocessing
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from itertools import product

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SPLITS = json.loads((ROOT / "data/optimal.json").read_text())
OPT = SPLITS["pilot"]
SEEDS = range(101, 121)
# label: population, generations, decision period
CONFIG = {"A": (50, 300, 10), "B": (50, 100, 10), "D": (50, 100, 10),
          "small": (26, 201, 10), "large": (98, 49, 10),
          "B5": (50, 100, 5), "B20": (50, 100, 20),
          "low": (50, 100, 10), "high": (50, 100, 10)}


def distances(name):
    lines = (ROOT / "data" / f"{name}.tsp").read_text().split("NODE_COORD_SECTION")
    fields = dict(line.split(":", 1) for line in lines[0].splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in fields.items()}
    assert meta["TYPE"] == "TSP" and meta["EDGE_WEIGHT_TYPE"] == "EUC_2D"
    n = int(meta["DIMENSION"])
    coords = [line.split() for line in lines[1].splitlines() if len(line.split()) == 3]
    assert [int(i) for i, _, _ in coords] == list(range(1, n + 1))
    xy = [(float(x), float(y)) for _, x, y in coords]
    return [[int(math.dist(p, q)+.5) for p in xy] for q in xy]


def ox(a, b, l, r):
    keep = set(a[l:r])
    rest = [v for v in b[r:]+b[:r] if v not in keep]
    cut = len(a)-r
    return rest[cut:]+a[l:r]+rest[:cut]


def diversity(pop):
    # Each edge shared by c tours contributes c*(c-1)/2 common pairs.
    n = len(pop[0])
    freq = Counter(u*n+v if u<v else v*n+u for x in pop for u,v in zip(x, x[1:]+x[:1]))
    return 1-sum(c*(c-1) for c in freq.values())/(len(pop)*(len(pop)-1)*n)


def run(task, initial=None, *, observe=None):
    name, seed, group, config = task
    size, limit, period = config
    d = distances(name)
    optimum = OPT[name] if name in OPT else SPLITS["test"][name]
    cities = range(len(d))
    init, sel, trigger, cuts, flips, params = [random.Random(seed*10+i) for i in range(6)]

    def evaluate(x):
        assert len(x) == len(d) == len(set(x))
        return sum(d[u][v] for u,v in zip(x, x[1:]+x[:1])), x

    pop = [evaluate(init.sample(cities, len(d))) for _ in range(size)]
    pc, pm = initial or ((.6, .6) if group == "static" else (.8, .2))
    best, last = math.inf, 0
    changes = 0
    rows = []
    for t in range(limit+1):
        pop.sort(key=lambda pair: pair[0])
        if pop[0][0] < best:
            changes += int(t > 0)
            best, last = pop[0][0], t
        if t % (period if observe else 5) == 0 or t == limit:
            div = diversity([x for _,x in pop])
            stall = t-last
            old = pc, pm
            action = "-"
            if observe:
                pc, pm = observe(t, len(d), old, best, mean(p[0] for p in pop),
                                 div, stall, changes)
                changes = 0
            elif t and t < limit and t % period == 0:
                if group.startswith("B") or group.startswith("new"):
                    explore = stall >= 20 or div < .15
                    if group.startswith("new"):
                        explore = stall >= 10 or (div < .05 and stall >= 5)
                    if group == "Bstrict":
                        explore = stall >= 20 or div < .05
                    if explore:
                        pc, pm, action = .6, .6, "explore"
                    elif t >= .7*limit:
                        pc, pm, action = .9, .1, "late"
                    else:
                        pc, pm, action = .8, .2, "base"
                elif group == "D":
                    pc, pm = params.uniform(.5,1), params.uniform(.05,.8)
                elif group in ("low","high"):
                    pc, pm = (.9,.1) if group=="low" else (.6,.6)
            assert best >= optimum
            rows.append([name, seed, group, t, size+t*(size-2), best,
                         mean(p[0] for p in pop), 100*(best/optimum-1),
                         div, stall, *old, action, pc, pm])
        if t == limit:
            break
        new = pop[:2]
        while len(new)<size:
            a,b = [pop[min(sel.sample(range(size),3))][1] for _ in range(2)]
            l,r = sorted(cuts.sample(cities,2))
            children = (ox(a,b,l,r+1),ox(b,a,l,r+1)) if trigger.random()<pc else (a,b)
            for x in children:
                i,j = sorted(flips.sample(cities,2))
                if trigger.random()<pm:
                    x = x[:i]+x[i:j+1][::-1]+x[j+1:]
                new.append(evaluate(x))
        pop = new
    return rows


if __name__ == "__main__":
    import sys
    output = "runs.csv"
    if "--static" in sys.argv:
        output = "static.csv"
        CONFIG = {"static":(26,1000,100)}
    if "--long" in sys.argv:
        output = "long.csv"
        CONFIG = {g:(26,1000,100) for g in ("fixed","B100","Bstrict","high","D")}
    if "--extended" in sys.argv:
        output = "extended.csv"
        CONFIG = {g:(26,400,p) for g,p in [("long",40),("B40",40),("new40",40),("new20",20),("new10",10),("D",40)]}
        CONFIG["medium"] = (50,199,10)
    assert ox(list(range(1,9)),[5,7,2,1,8,4,6,3],2,5)==[1,8,3,4,5,6,7,2]
    assert diversity([[0,1,2,3],[2,1,0,3]]) == 0
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool, (RESULTS / output).open("w", newline="") as file:
        out = csv.writer(file)
        out.writerow("name seed group gen evals best avg gap D stall pc pm action next_pc next_pm".split())
        for rows in pool.map(run, ((n,s,g,CONFIG[g]) for n,s,g in product(OPT, SEEDS, CONFIG))):
            out.writerows(rows)
