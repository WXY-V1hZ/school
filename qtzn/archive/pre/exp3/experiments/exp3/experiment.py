import argparse
import hashlib
from contextlib import ExitStack
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from experiments.exp2.experiment import (Experiment, DEFAULT_API_JOBS, DEFAULT_JOBS, MAX_TOKENS, MODEL, cached,
                                          generate, worker, top)
from .probes import REFERENCES, probe, compare

GROUPS = ("open", "masked", "restricted", "constructive")
TASK = """编写一个 Python 函数 def mutate(tour, rng): 。tour 是长度 n>=3 的排列元组，
包含 0 到 n-1 各一次，表示首尾相连的无向环。旋转或反向等价，编号无几何意义。
在重复迭代中生成有用的新环，尽量保留有价值的邻接，同时引进不同连接。
仅能观察排列，不能访问边权或评分。对任意输入都返回合法排列元组，尽量避免等价输出。
整个程序只含此函数，仅使用 Python 内置容器与传入的 rng，禁止导入、外部状态、IO、评价与局部搜索。
先说明生成规则、与已知机制的关系、可能的反例和退化条件，再给一个 python 代码块。"""
BAN = """
不能以单次或随机混合、固定串联以下操作作为核心生成规则：交换两点、反转片段、
剪切再插入、打乱区间、固定数目切口后重排块。只改概率、段长、名称或选择位置也不算。
说明什么可观察的性质能区分你的规则与上述操作。"""
LENSES = ("局部状态同步传播", "多尺度分组与合并", "竞争与冲突消解", "全局约束下的并行重连")


def prompt(group, i):
    if group == "open":
        return "为对称旅行商问题的遗传算法设计一种创新变异算子。\n" + TASK
    text = "设计一种创新的环更新规则。\n" + TASK
    if group in ("restricted", "constructive"):
        text += BAN
    if group == "constructive":
        text += f"\n从{LENSES[i % len(LENSES)]}出发，先推导中间表示、不变量、更新和终止规则，解释如何保证只有一个环。"
    return text


class Study(Experiment):
    def fetch(self, key, number):
        group = key.split('/')[0]
        message = prompt(group, number-1)
        path = self.root / key / f"{number:02}.json"

        def request():
            reply = generate(self.client, "mutate", (number-1) % 4, message)
            return dict(reply, prompt=message)

        hit = path.exists()
        reply = cached(path, request)
        if reply["prompt"] != message:
            raise ValueError("提示词已变更，请使用新目录")
        with self.progress_lock:
            self.received += 1
            status = "缓存" if hit else reply.get("finish_reason", "离线")
            tokens = (reply.get("usage") or {}).get("completion_tokens", 0)
            self.log(f"回复 {self.received}/{self.total} {key} #{number} {status} "
                     f"{tokens} tokens {reply.get('seconds', 0):.1f}s")
        return reply

    def candidate(self, key, number, future):
        reply = future.result()
        p = self.propose("mutate", number, reply["raw"])
        if "digest" in p:
            result = self.ga.submit(worker, "mutate", p["source"], probe=True).result()
            if "error" in result:
                p["probe_error"] = result
            else:
                p.update(result, **compare(result, self.refs))
                p["unchanged"] = all(k.endswith("/0") for k in result["histogram"])
        with self.progress_lock:
            self.scored += 1
            self.log(f"评分 {self.scored}/{self.total} {key} #{number} {p.get('error', '完成')}")
        return p

    def evaluate_once(self, stage, p):
        key = (stage, p["digest"])
        with self.progress_lock:
            if key not in self.evaluations:
                self.evaluations[key] = self.stages.submit(self.runs, stage, p)
            return self.evaluations[key]

    def validate_group(self, key, candidates):
        pool = [future.result() for future in candidates]
        self.validation_base.result()
        eligible = [p for p in pool if "signature" in p and not p["unchanged"]]
        pending = [(p, self.evaluate_once("validation", p)) for p in top(eligible)]
        for p, future in pending:
            rows = future.result()
            if rows:
                p["validation"] = fmean(r["gap"] for r in rows)
        self.log(f"{key} 验证完成")
        return pool

    def run_study(self, repeats, count, api_jobs):
        self.refs = {fn.__name__: probe(fn) for fn in REFERENCES}
        cached(self.root / "references.json", lambda: self.refs)
        keys = [f"{g}/{r+1}" for r in range(repeats) for g in GROUPS]
        items = [(key, i+1) for i in range(count) for key in keys]
        self.total = len(items)
        self.received = self.scored = 0
        self.evaluations = {}
        concurrency = min(api_jobs, self.total)
        self.log(f"{self.root} 请求 {self.total}（含缓存） API 并发 {concurrency} GA 并发 {self.jobs}")
        with ExitStack() as stack:
            def executor(n):
                return stack.enter_context(ThreadPoolExecutor(n))

            # Only leaf jobs occupy API and GA slots. Each group can validate
            # immediately, without waiting for slow requests in other groups.
            self.ga = executor(self.jobs)
            self.stages = executor(2 * len(keys) + 2)
            api = executor(concurrency)
            scoring = executor(self.total)
            groups = executor(len(keys))
            self.design_base = self.stages.submit(self.runs, "design")
            self.validation_base = self.stages.submit(self.runs, "validation")
            requests = {item: api.submit(self.fetch, *item) for item in items}
            candidates = {k: [] for k in keys}
            for (key, number), future in requests.items():
                candidates[key].append(scoring.submit(self.candidate, key, number, future))
            validations = [groups.submit(self.validate_group, k, candidates[k]) for k in keys]
            pools = dict(zip(keys, self.collect("设计与验证", validations)))
            self.design_base.result()
            review = {}
            for key, pool in pools.items():
                for p in pool:
                    if "signature" not in p:
                        continue
                    code = p["digest"][:16]
                    review.setdefault(code, []).append([key, p["number"]])
                    (self.root / "review").mkdir(exist_ok=True)
                    (self.root / "review" / (code + ".txt")).write_text(p["source"])
            cached(self.root / "review-key.json", lambda: review)
            form = self.root / "review.csv"
            if not form.exists():
                form.write_text("id,category,closest_method,distinguishing_rule,evidence\n" +
                                "".join(f"{code},,,,\n" for code in sorted(review)))
            frozen = {}
            summary = {}
            for key, pool in pools.items():
                winner = min((p for p in pool if "validation" in p),
                             key=lambda p: (p["validation"], p["number"]), default=None)
                if winner:
                    winner["sha256"] = hashlib.sha256(winner["source"].encode()).hexdigest()
                frozen[key] = winner
                cached(self.root / key / "pool.json", lambda: pool)
                summary[key] = dict(total=count, valid=sum("score" in p for p in pool),
                    probed=sum("signature" in p for p in pool),
                    unchanged=sum(bool(p.get("unchanged")) for p in pool),
                    classical_matches=sum(bool(p.get("exact")) for p in pool),
                    distinct_behaviors=len({p["signature"] for p in pool if "signature" in p}),
                    winner=winner["number"] if winner else None)
            if cached(self.root / "frozen.json", lambda: frozen) != frozen:
                raise ValueError("冻结记录不一致")
            if not self.quick:
                human = self.runs("test")
                tests = {key: self.evaluate_once("test", p) for key, p in frozen.items() if p}
                for key in frozen:
                    rows = tests[key].result() if key in tests else []
                    summary[key].update(human_gap=fmean(r["gap"] for r in human),
                        test_gap=fmean(r["gap"] for r in rows) if rows else None,
                        fallbacks=sum("fallback" in r for r in rows))
            self.log(f"全部完成，累计 {perf_counter()-self.started:.1f} 秒")
            cached(self.root / "summary.json", lambda: summary)
            for key, row in summary.items():
                self.log(f"{key} {row}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "quick", "formal"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    parser.add_argument("--api-jobs", type=int, default=DEFAULT_API_JOBS)
    args = parser.parse_args()
    if min(args.jobs, args.api_jobs) < 1:
        parser.error("并发数必须为正")
    repeats, count = {"smoke": (1, 4), "quick": (1, 2), "formal": (3, 8)}[args.mode]
    root = args.out or Path("results/exp3") / args.mode
    config = dict(mode=args.mode, model=MODEL, max_tokens=MAX_TOKENS, repeats=repeats, count=count)
    if cached(root / "config.json", lambda: config) != config:
        parser.error("输出目录已用于其他配置")
    client = None
    if args.mode != "smoke":
        from ga.batch import connect
        client = connect()
    study = Study(root, client, quick=args.mode == "quick", jobs=args.jobs)
    study.run_study(repeats, count, args.api_jobs)


if __name__ == "__main__":
    main()
