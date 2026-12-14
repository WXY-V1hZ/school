"""Reproduce the pilot and check the four non-LLM arms on fresh seeds."""
import csv
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean
from pilot import OPT, RESULTS, run
import sys

MERGED = "--merged" in sys.argv

GROUPS = {"A":"fixed", "B":"Bstrict", "D":"D", "E":"static"}
if MERGED:
    del GROUPS["E"]
CONFIG = (26, 1000, 100)


def experiment(task):
    name, seed, arm = task
    rows = run((name, seed, GROUPS[arm], CONFIG), initial=(.6,.6) if MERGED else None)
    for row in rows:
        row[2] = arm
    return rows


if __name__ == "__main__":
    tasks = list(product(OPT, range(101,141), GROUPS))
    results = {}
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        for task, rows in zip(tasks, pool.map(experiment, tasks)):
            assert rows[-1][4] == 24026
            assert all(r[5] >= s[5] for r,s in zip(rows,rows[1:]))
            results[task] = rows
    previous = {}
    for path in ("long.csv","static.csv"):
        with (RESULTS / path).open() as f:
            for r in csv.DictReader(f):
                if int(r["gen"]) == 1000:
                    previous[r["name"],int(r["seed"]),r["group"]] = int(r["best"])
    for (name,seed,arm), rows in results.items():
        ref = results[name,seed,"A"]
        assert rows[0][5:10] == ref[0][5:10]
        if arm != "E":
            assert [r[5:10] for r in rows[:21]] == [r[5:10] for r in ref[:21]]
        if MERGED and arm == "A" and seed <= 120:
            assert rows[-1][5] == previous[name,seed,"static"]
        if not MERGED and seed <= 120:
            assert rows[-1][5] == previous[name,seed,GROUPS[arm]]
    output = RESULTS / ("merged.csv" if MERGED else "rerun.csv")
    with output.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow("name seed group gen evals best avg gap D stall pc pm action next_pc next_pm".split())
        for rows in results.values():
            out.writerows(rows)
    for start in (101,121):
        for arm in GROUPS:
            gaps = [[results[n,s,arm][-1][7] for s in range(start,start+20)] for n in OPT]
            print(start,arm,*(round(mean(v),3) for v in gaps),round(mean(map(mean,gaps)),3))
        if MERGED:
            continue
        for other in "ABD":
            diffs = [results[n,s,other][-1][7]-results[n,s,"E"][-1][7]
                     for n in OPT for s in range(start,start+20)]
            print("E vs",other,"wins",sum(x>0 for x in diffs),"ties",diffs.count(0))
