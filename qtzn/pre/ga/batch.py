import json
import os
from contextlib import ExitStack
from dataclasses import asdict
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

from .control import LLMController, adaptive, fixed
from .core import Action, run
from .prompts import TSP_CONTEXT
from .records import MODEL, ROOT, save
from .tsp import TSP, baseline, known_optimum


def connect():
    load_dotenv(ROOT / ".env")
    return OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com",
                  timeout=240, max_retries=0)


def execute(task, client_factory=connect):
    job, path = task
    if path.exists():
        job.read(path)
        return

    problem = TSP.from_tsplib(job.path)
    checkpoint = path.with_suffix(".partial")
    config = job.identity
    data = dict(config=config, periods=[], seconds=0, resumes=[])
    if checkpoint.exists():
        data = json.loads(checkpoint.read_text())
        if data["config"] != config:
            raise ValueError(f"{checkpoint}: 检查点与实验配置不符")
        job.check_periods(data["periods"], partial=True)
        data["resumes"].append(len(data["periods"]))

    periods = data["periods"]
    start, elapsed = perf_counter(), data["seconds"]
    curve = []
    controller = {"Fixed": fixed, "Adaptive": adaptive}.get(job.group)

    def decide(state):
        nonlocal controller
        index = state.generation // job.interval
        if index < len(periods):
            saved = periods[index]
            if saved["state"] != asdict(state):
                raise ValueError(f"{checkpoint}: 第 {state.generation} 代回放不一致")
            return Action(**saved["action"])

        if controller is None:
            context = TSP_CONTEXT.format(cities=len(problem.cities), size=job.size)
            controller = LLMController(MODEL, context, interval=job.interval, effort=job.effort,
                                       client=stack.enter_context(client_factory()))
            if periods:
                controller.restore(periods)

        action = controller(state)
        record = dict(state=asdict(state), action=asdict(action))
        if job.effort:
            record["usage"] = controller.last_usage
        periods.append(record)
        if job.effort:
            data["seconds"] = elapsed + perf_counter() - start
            save(checkpoint, data)
        return action

    with ExitStack() as stack:
        for step in run(problem, baseline, decide, **job.settings):
            if not curve or step.state.best < curve[-1][1]:
                curve.append((step.state.generation, step.state.best))

    data.update(instance=job.instance, group=job.group, seed=job.seed, size=job.size,
                generations=job.generations, model=MODEL if job.effort else None, effort=job.effort,
                optimal=known_optimum(job.path), best=step.state.best, solution=step.solution,
                curve=curve, seconds=round(elapsed + perf_counter() - start, 3))
    job.validate(data.copy())
    save(path, data)
    checkpoint.unlink(missing_ok=True)
