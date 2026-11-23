import os
import sys
import time
from pathlib import Path

# 让脚本无论从哪个目录启动，都能按 RayCloudSim 的相对路径读取数据与配置
_CODE_DIR = Path(__file__).resolve().parent
_WORKSPACE_DIR = _CODE_DIR.parents[1]
_RAY_ROOT = _WORKSPACE_DIR / "RayCloudSim-main"
# 注意顺序：先加入 RayCloudSim 根目录，再加入本实验代码目录，
# 确保 policy3 导入的是 exp3/code/policy3.py 而不是仓库根目录的同名模板
for _path in (str(_CODE_DIR), str(_RAY_ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
sys.path.insert(0, str(_RAY_ROOT))
sys.path.insert(0, str(_CODE_DIR))
os.chdir(_RAY_ROOT)

import pandas as pd

from core.env import Env
from core.task import Task
from eval.metrics.metrics import SuccessRate, AvgLatency

from examples.scenarios.scenario_3 import Scenario
from policy3 import DemoRandom

# 错误类型与 CSV/JSON 字段的对应关系
ERROR_TYPES = [
    "DuplicateTaskIdError",
    "NetworkXNoPathError",
    "IsolatedWirelessNode",
    "NetCongestionError",
    "InsufficientBufferError",
    "TimeoutError",
]


def make_error_handler(error_lists):
    """构造带本地错误计数列表的错误处理器，避免多次运行时统计串扰。"""

    def error_handler(error: Exception):
        message = error.args[0]
        if message[0] == "DuplicateTaskIdError":
            error_lists["dup_task_id_error"].append(message[2])
        elif message[0] == "NetworkXNoPathError":
            error_lists["net_no_path_error"].append(message[2])
        elif message[0] == "IsolatedWirelessNode":
            error_lists["isolated_wireless_node_error"].append(message[2])
        elif message[0] == "NetCongestionError":
            error_lists["net_cong_error"].append(message[2])
        elif message[0] == "InsufficientBufferError":
            error_lists["insufficient_buffer_error"].append(message[2])
        elif message[0] == "TimeoutError":
            error_lists["timeout_error"].append(message[2])
        else:
            raise NotImplementedError(error)

    return error_handler


def main(seed=None, verbose=False,
         config_file="examples/scenarios/configs/config_3.json",
         dataset_file="examples/dataset/demo3_dataset.csv"):
    """运行一次完整仿真，返回两个评估指标、错误计数与节点选择分布。"""
    started_at = time.perf_counter()

    error_lists = {
        "dup_task_id_error": [],
        "net_no_path_error": [],
        "isolated_wireless_node_error": [],
        "net_cong_error": [],
        "insufficient_buffer_error": [],
        "timeout_error": [],
    }
    error_handler = make_error_handler(error_lists)

    # 创建场景与仿真环境
    scenario = Scenario(config_file=config_file)
    env = Env(scenario, config_file="core/configs/env_config_null.json")
    # 批量实验时关闭逐条日志打印，只保留指标统计
    env.logger.is_open = verbose

    # 读取模拟任务
    data = pd.read_csv(dataset_file)
    simulated_tasks = list(data.iloc[:].values)
    n_tasks = len(simulated_tasks)

    # 初始化随机策略
    policy = DemoRandom(seed=seed)

    # 按任务的生成时刻依次注入仿真
    until = 1
    for task_info in simulated_tasks:
        generated_time = task_info[1]
        task = Task(task_id=task_info[2],
                    task_size=task_info[3],
                    cycles_per_bit=task_info[4],
                    trans_bit_rate=task_info[5],
                    ddl=task_info[6],
                    src_name=task_info[7],
                    task_name=task_info[0])

        while True:
            # 取出已完成任务的信息，避免缓冲区堆积
            while env.done_task_info:
                env.done_task_info.pop(0)

            if env.now == generated_time:
                dst_id = policy.act(env, task)  # 卸载决策
                dst_name = env.scenario.node_id2name[dst_id]
                env.process(task=task, dst_name=dst_name)
                break

            try:
                env.run(until=until)
            except Exception as e:
                error_handler(e)

            until += 1

    # 继续推进仿真，直到全部任务成功或失败
    while env.process_task_cnt < len(simulated_tasks):
        until += 1
        try:
            env.run(until=until)
        except Exception as e:
            error_handler(e)

    # 评估两个指标
    task_info = env.logger.task_info
    if len(task_info) == 0:
        success_rate = 0.0
        avg_latency = float("nan")
        n_success = 0
    else:
        success_rate = SuccessRate().eval(task_info)
        n_success = sum(1 for val in task_info.values() if val[0] == 0)
        avg_latency = AvgLatency().eval(task_info) if n_success > 0 else float("nan")

    caught_error_counts = {
        "DuplicateTaskIdError": len(error_lists["dup_task_id_error"]),
        "NetworkXNoPathError": len(error_lists["net_no_path_error"]),
        "IsolatedWirelessNode": len(error_lists["isolated_wireless_node_error"]),
        "NetCongestionError": len(error_lists["net_cong_error"]),
        "InsufficientBufferError": len(error_lists["insufficient_buffer_error"]),
        "TimeoutError": len(error_lists["timeout_error"]),
    }

    # 统计成功任务的时延构成：传输、排队等待与执行时间
    success_info = [val[1] for val in task_info.values() if val[0] == 0]
    logged_failure_counts = {}
    for val in task_info.values():
        if val[0] != 0:
            error_name = val[1][0]
            logged_failure_counts[error_name] = (
                logged_failure_counts.get(error_name, 0) + 1
            )
    # 以 logger 中逐任务的记录为准统计错误，避免同一仿真时刻多个失败事件
    # 只有部分异常被驱动循环捕获而造成的漏计
    error_counts = {
        error_type: logged_failure_counts.get(error_type, 0)
        for error_type in ERROR_TYPES
    }
    if success_info:
        latency_components = {
            "trans_time_mean": sum(v[0] for v in success_info) / len(success_info),
            "wait_time_mean": sum(v[1] for v in success_info) / len(success_info),
            "exe_time_mean": sum(v[2] for v in success_info) / len(success_info),
        }
    else:
        latency_components = {
            "trans_time_mean": float("nan"),
            "wait_time_mean": float("nan"),
            "exe_time_mean": float("nan"),
        }

    # 把每个任务的执行结果按随机选中的目标节点归因，用于分析节点差异
    node_outcomes = {}
    for task_id, node_id in policy.decision_log:
        key = str(node_id)
        record = node_outcomes.setdefault(key, {
            "attempts": 0,
            "successes": 0,
            "latency_sum": 0.0,
            "error_counts": {},
        })
        record["attempts"] += 1
        info = task_info.get(task_id)
        if info is None:
            continue
        if info[0] == 0:
            record["successes"] += 1
            record["latency_sum"] += info[1][1] + info[1][2]
        else:
            error_name = info[1][0]
            record["error_counts"][error_name] = (
                record["error_counts"].get(error_name, 0) + 1
            )
    for record in node_outcomes.values():
        record["success_rate"] = record["successes"] / record["attempts"]
        record["avg_latency"] = (
            record["latency_sum"] / record["successes"]
            if record["successes"] > 0 else float("nan")
        )

    result = {
        "seed": seed,
        "n_tasks": n_tasks,
        "n_logged": len(task_info),
        "n_success": n_success,
        "success_rate": success_rate,
        "avg_latency": avg_latency,
        "latency_components": latency_components,
        "error_counts": error_counts,
        "caught_error_counts": caught_error_counts,
        "logged_failure_counts": logged_failure_counts,
        "n_errors": sum(error_counts.values()),
        "node_choice_count": {
            str(k): v for k, v in sorted(policy.node_choice_count.items())
        },
        "node_outcomes": node_outcomes,
        "wall_time_sec": time.perf_counter() - started_at,
    }

    if verbose:
        print("\n===============================================")
        print("Evaluation:")
        print("===============================================\n")
        print("-----------------------------------------------")
        print(f"Done simulation with {n_tasks} tasks!\n\n"
              f"DuplicateTaskIdError   : {error_counts['DuplicateTaskIdError']}\n"
              f"NetworkXNoPathError    : {error_counts['NetworkXNoPathError']}\n"
              f"IsolatedWirelessNode   : {error_counts['IsolatedWirelessNode']}\n"
              f"NetCongestionError     : {error_counts['NetCongestionError']}\n"
              f"InsufficientBufferError: {error_counts['InsufficientBufferError']}\n"
              f"TimeoutError           : {error_counts['TimeoutError']}")
        print("-----------------------------------------------\n")
        print("-----------------------------------------------")
        print(f"The success rate of all tasks: {success_rate:.4f}")
        print(f"The average latency per task: {avg_latency:.4f}")
        print("-----------------------------------------------\n")

    env.close()
    return result


if __name__ == "__main__":
    main(seed=0, verbose=True)
