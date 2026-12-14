"""One complete paired run. The policy never receives a problem identifier or optimum."""

from time import perf_counter

from pilot import run
from search import CONFIG


def adjust(row, current, base, rule):
    if row["gain_pct"] >= rule["gain"]:
        target, weight = base, 0.5
    else:
        pressure = max(row["stall"] / rule["stall"] - 1, 1 - row["div"] / rule["div"])
        target, weight = rule["target"], min(1, max(0, pressure))
    return tuple(round(x + weight * (y - x), 6) for x, y in zip(current, target))


def simulate(name, seed, arm, base, rule=None, client=None, replay=None):
    history, decisions = [], []
    start = perf_counter()

    def observe(t, n, current, best, avg, div, stall, changes):
        pc, pm = current if t else (None, None)
        previous = history[-1]["best"] if t else None
        row = {
            "gen": t,
            "pc": pc,
            "pm": pm,
            "best": best,
            "avg": avg,
            "div": div,
            "stall": stall,
            "gain_pct": 100 * (previous - best) / previous if t else None,
            "improvements": changes if t else None,
        }
        history.append(row)
        if not t or t == CONFIG[1] or arm == "A":
            return current
        log = {}
        if replay is not None:
            saved = replay[len(decisions)]
            current = saved["next_pc"], saved["next_pm"]
        elif arm == "B":
            current = adjust(row, current, base, rule)
        elif arm in ("C", "D"):
            from flash import ask

            current, log = ask(client, arm, n, history, current)
        else:
            raise ValueError(arm)
        decisions.append(dict(gen=t, next_pc=current[0], next_pm=current[1], **log))
        return current

    rows = run((name, seed, arm, CONFIG), base, observe=observe)
    elapsed = perf_counter() - start
    for row, sample in zip(history, rows, strict=True):
        row.update(evals=sample[4], gap=sample[7])
    return {
        "name": name,
        "seed": seed,
        "arm": arm,
        "history": history,
        "decisions": decisions,
        "ga_s": elapsed - sum(d.get("wait_s", 0) for d in decisions),
    }
