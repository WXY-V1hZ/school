from concurrent.futures import ThreadPoolExecutor
from itertools import product

from ga.batch import execute
from ga.control import EFFORTS
from ga.records import SEEDS, effort_job


if __name__ == "__main__":
    tasks = (effort_job(*args) for args in product(reversed(EFFORTS), SEEDS))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(execute, tasks))
