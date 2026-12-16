import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

from ga.batch import execute
from ga.records import GROUPS, INSTANCES, SEEDS, formal_job


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["baselines", "llm"])
    llm = parser.parse_args().phase == "llm"
    groups = GROUPS[2:] if llm else GROUPS[:2]
    tasks = (formal_job(*args) for args in product(INSTANCES, SEEDS, groups))
    with ProcessPoolExecutor(max_workers=12 if llm else 6, mp_context=get_context("spawn")) as pool:
        list(pool.map(execute, tasks))
