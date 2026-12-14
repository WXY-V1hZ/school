"""Exact dynamic programming on a discretized grid for level 1."""
from math import sin, cos, pi
for scale in [1, 100]:
    grid = [i / scale for i in range(-5 * scale, 5 * scale + 1)]
    cost = {u: u*u + 10*(1-cos(2*pi*u)) for u in grid}
    prev = cost.copy()
    for i in range(1,100):
        target = sin(i)
        prev = {v: cost[v]+min(f+5*(v*u-target)**2 for u,f in prev.items())
                for v in grid}
    print(scale, min(prev.values()))
