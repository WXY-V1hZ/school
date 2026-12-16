import json
from bisect import bisect_right
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .control import EFFORTS, Parameters
from .core import Action, State
from .prompts import SYSTEM, TSP_CONTEXT
from .tsp import TSP, known_optimum

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "exp1"
FIGURES = ROOT / "figures" / "exp1"
INSTANCES = ("berlin52", "pr76", "rat99", "kroC100", "kroD100", "eil101", "lin105")
GROUPS = ("Fixed", "Adaptive", "LLM")
SEEDS = range(5)
SIZE, END, INTERVAL = 16, 9599, 480
STEPS = (*range(0, END, INTERVAL), END)
MODEL = "deepseek-flash"


def fingerprint(config):
    return sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(payload)
    Path(f.name).replace(path)


def gap(best, optimal):
    return 100 * (best - optimal) / optimal


def gap_at(record, generation):
    index = bisect_right(record["times"], generation) - 1
    if index < 0 or generation > record["generations"]:
        raise ValueError("generation outside run")
    return gap(record["lengths"][index], record["optimal"])


@dataclass(frozen=True)
class Job:
    instance: str
    seed: int
    group: str
    effort: str | None = None
    size: int = SIZE
    generations: int = END
    interval: int = INTERVAL

    def __post_init__(self):
        if self.group not in GROUPS or self.effort not in (EFFORTS if self.group == "LLM" else (None,)):
            raise ValueError("invalid group or effort")
        if self.size < 2 or min(self.generations, self.interval) < 1:
            raise ValueError("invalid search budget")

    @property
    def path(self):
        return ROOT / "data" / f"{self.instance}.tsp"

    @property
    def settings(self):
        return dict(size=self.size, generations=self.generations, interval=self.interval, seed=self.seed)

    @property
    def identity(self):
        data = asdict(self)
        data["algorithm"] = "ox-inversion-v1"
        data["instance_sha256"] = sha256(self.path.read_bytes()).hexdigest()
        if self.effort:
            data.update(model=MODEL, prompt=sha256((SYSTEM+TSP_CONTEXT).encode()).hexdigest())
        return data

    def check_periods(self, periods, partial=False):
        expected = range(0, self.generations, self.interval)
        if len(periods) > len(expected) or (not partial and len(periods) != len(expected)):
            raise ValueError("incomplete decision history")
        for g, p in zip(expected, periods):
            state = p["state"]
            if state["generation"] != g or state["remaining"] != self.generations-g:
                raise ValueError(f"incorrect decision at generation {g}")
            if self.effort:
                Parameters.model_validate(p["action"])
                if p["usage"]["total_tokens"] <= 0:
                    raise ValueError("invalid token usage")
            else:
                Action(**p["action"])

    def validate(self, r):
        optimal = known_optimum(self.path)
        if not optimal or TSP.from_tsplib(self.path).evaluate(tuple(r["solution"])) != r["best"] or r["best"] < optimal:
            raise ValueError("invalid final tour")
        if "decisions" in r:
            periods = []
            for d in r["decisions"]:
                state = dict(generation=d["generation"], remaining=self.generations-d["generation"], best=d["best"])
                action = {k: d[k] for k in Parameters.model_fields}
                periods.append(dict(state=state, action=action, usage=d["usage"]))
            r.update(periods=periods, optimal=optimal, generations=self.generations)
        else:
            if r["optimal"] != optimal:
                raise ValueError("incorrect optimum")
            times, lengths = zip(*r["curve"])
            if (times[0] != 0 or times[-1] > self.generations or lengths[-1] != r["best"]
                    or any(a >= b for a, b in zip(times, times[1:]))
                    or any(a <= b for a, b in zip(lengths, lengths[1:]))):
                raise ValueError("invalid convergence curve")
            r.update(times=times, lengths=lengths)
            for p in r["periods"]:
                state = State(**p["state"])
                if gap_at(r, state.generation) != gap(state.best, optimal):
                    raise ValueError("curve and decision disagree")
        self.check_periods(r["periods"])
        r["gap"] = gap(r["best"], optimal)
        r["tokens"] = sum(p.get("usage", {}).get("total_tokens", 0) for p in r["periods"])
        return r

    def read(self, path):
        raw = path.read_bytes()
        r = json.loads(raw)
        if "config" in r:
            matches = r["config"] == self.identity and all(r[k] == v for k, v in asdict(self).items() if k != "interval")
            matches = matches and r["model"] == self.identity.get("model") and "decisions" not in r
        else:
            legacy = json.loads((RESULTS / "legacy.json").read_text())
            key = sha256(raw).hexdigest()
            matches = legacy.get(key) == fingerprint(self.identity)
        if not matches:
            raise ValueError(f"{path}: 配置不匹配或历史记录已改动，保留原文件")
        return self.validate(r)


def formal_job(name, seed, group):
    return Job(name, seed, group, "high" if group == "LLM" else None), RESULTS / "formal/runs" / f"{name}-{seed}-{group}.json"


def effort_job(effort, seed):
    return Job("eil51", seed, "LLM", effort), RESULTS / "effort/runs" / f"{effort}-{seed}.json"
