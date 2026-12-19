"""One isolated inspection or GA run. No candidate code runs in the parent."""
import ast
import builtins
import ctypes
import errno
import hashlib
import json
import resource
import sys
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from ga.core import Action, Operators, run
from ga.tsp import TSP, baseline, known_optimum


def isolate(seconds):
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x50000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp init")
    for name in ("write close brk mmap munmap mremap madvise mprotect futex "
                 "clock_gettime rt_sigreturn exit exit_group").split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
            raise RuntimeError(name)
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")


SAFE = {k: getattr(builtins, k) for k in (
    "abs all any bool dict enumerate float int len list max min next iter range "
    "reversed round set sorted sum tuple zip map filter frozenset slice").split()}
METHODS = set(("append extend insert remove discard pop add update index count copy "
               "reverse sort get items keys values clear setdefault union intersection "
               "difference sample choice choices randint randrange random shuffle uniform").split())


def compile_operator(source, line):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected one function")
    fn = tree.body[0]
    args = fn.args
    signature = ['a', 'b', 'rng'] if line == 'crossover' else ['tour', 'rng']
    if (fn.name != line or [a.arg for a in args.args] != signature or
            args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or
            args.defaults or fn.decorator_list):
        raise ValueError("incorrect signature")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
            raise ValueError("forbidden statement")
        if isinstance(node, ast.Attribute) and (
                node.attr not in METHODS or not isinstance(node.ctx, ast.Load)):
            raise ValueError("forbidden attribute")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("forbidden name")
    fn.returns = None
    for arg in args.args:
        arg.annotation = None
    digest = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
    env = {"__builtins__": SAFE}
    exec(compile(tree, "<operator>", "exec"), env)
    return env[line], digest


def checked(fn):
    def apply(first, *rest):
        result = fn(first, *rest)
        if (type(result) is not tuple or len(result) != len(first)
                or any(type(x) is not int for x in result) or set(result) != set(first)):
            raise ValueError("invalid tour")
        return result
    return apply


def edges(tour):
    return {frozenset(pair) for pair in zip(tour, tour[1:] + tour[:1])}


def inspect_operator(fn, line):
    rng = Random(42)
    same, inherited, changed = [], [], []
    for n in (3, 4, 10, 51, 130):
        for i in range(100):
            a = tuple(rng.sample(range(n), n))
            b = (tuple(rng.sample(a, n)), a, a[::-1], a[1:] + a[:1])[i % 4]
            parents = (a, b) if line == "crossover" else (a,)
            child = fn(*parents, Random(i))
            if child != fn(*parents, Random(i)):
                raise ValueError("not reproducible")
            if n == 3:
                continue
            x, y = edges(a), edges(child)
            pool = [edges(p) for p in parents]
            same.append(y in pool)
            inherited.append(len(y & set.union(*pool)) / n)
            changed.append(len(x - y))
    return dict(same_edges=fmean(same), inherited=fmean(inherited), changed=fmean(changed))


def evaluate(job, problem, optimum):
    ops = baseline
    if job["source"] is not None:
        line = job["line"]
        raw, digest = compile_operator(job["source"], line)
        fn = checked(raw)
        if problem is None:
            if job.get("probe") and line == "mutate":
                return probe(fn)
            return dict(digest=digest, **inspect_operator(fn, line))
        ops = Operators(fn, baseline.mutate) if line == "crossover" else Operators(baseline.crossover, fn)
    action = Action(0.9, 0.2)
    trace = []
    start = perf_counter()
    for step in run(problem, ops, lambda _: action, generations=job["generations"], seed=job["seed"], checkpoints_only=True):
        s = step.state
        if s.generation % 480 == 0 or not s.remaining:
            trace.append([s.generation, s.best, s.diversity, perf_counter() - start])
    return dict(best=s.best, gap=100 * (s.best / optimum - 1), seconds=perf_counter() - start, trace=trace)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    problem = optimum = None
    if job.get("instance"):
        path = Path("data") / (job["instance"] + ".tsp")
        problem, optimum = TSP.from_tsplib(path), known_optimum(path)
    ast.dump(ast.parse("pass"))
    if job.get("probe"):
        from experiments.exp3.probes import probe
    isolate(job["limit"])
    try:
        result = evaluate(job, problem, optimum)
    except Exception as exc:
        result = {"error": type(exc).__name__, "detail": str(exc)[:100]}
    print(json.dumps(result, allow_nan=False))
