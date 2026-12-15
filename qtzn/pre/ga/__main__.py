import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from random import Random

from dotenv import load_dotenv
from openai import OpenAI

from .control import EFFORTS, LLMController, adaptive, fixed
from .core import run
from .prompts import TSP_CONTEXT
from .tsp import TSP, baseline, known_optimum


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Euclidean TSP baseline")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cities", type=int, default=50)
    source.add_argument("--tsplib", type=Path, help="TSPLIB EUC_2D 实例文件")
    parser.add_argument("--instance-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--generations", type=int, default=9599)
    parser.add_argument("--controller", choices=["fixed", "adaptive", "llm-basic"],
                        default="fixed")
    parser.add_argument("--effort", choices=EFFORTS, default="low")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--interval", type=int, default=480)
    parser.add_argument("--budget", type=int, default=20)
    args = parser.parse_args()

    if args.interval < 1:
        parser.error("--interval 必须为正数")
    if args.tsplib:
        try:
            problem = TSP.from_tsplib(args.tsplib)
            optimal = known_optimum(args.tsplib)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        rng = Random(args.instance_seed)
        problem = TSP([(rng.random(), rng.random()) for _ in range(args.cities)])

    controller = adaptive if args.controller == "adaptive" else fixed
    if args.controller.startswith("llm-"):
        calls = (args.generations + args.interval - 1) // args.interval
        if calls > args.budget:
            parser.error(f"本次需要 {calls} 次调用，超出预算，请增大 --interval 或 --budget")
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        if not os.getenv("DEEPSEEK_API_KEY"):
            parser.error("请在 qtzn/pre/.env 中填写 DEEPSEEK_API_KEY")
        controller = LLMController(
            args.model,
            TSP_CONTEXT.format(cities=len(problem.cities), size=args.size),
            interval=args.interval,
            effort=args.effort,
            client=OpenAI(
                api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url="https://api.deepseek.com",
                timeout=90,
                max_retries=0,
            ),
        )

    for step in run(
        problem, baseline, controller,
        interval=max(1, args.generations) if args.controller == "fixed" else args.interval,
        size=args.size, generations=args.generations, seed=args.seed,
    ):
        record = dict(asdict(step), controller=args.controller, seed=args.seed)
        if args.tsplib:
            record["instance"] = args.tsplib.name

            if optimal is not None:
                record["optimal"] = optimal
                record["gap_percent"] = 100 * (step.state.best - optimal) / optimal

        if step.decision and isinstance(controller, LLMController):
            record["usage"] = controller.last_usage
            record.update(model=args.model, reasoning_effort=controller.effort)
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
