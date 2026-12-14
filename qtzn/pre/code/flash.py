"""DeepSeek transport and the boundary between observed and hidden state."""

import json
import os
from time import perf_counter

from dotenv import dotenv_values
from openai import APIError, APIStatusError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pilot import ROOT

MODEL = "deepseek-flash"
BASE = "https://api.deepseek.com"
SYSTEM = """你为对称欧氏 TSP 的遗传算法选择下一阶段参数，目标是在剩余预算内得到尽可能短的闭合路线。
距离逐边四舍五入为整数，含回程。种群由 26 条路线组成，每条是全部城市的排列，三元锦标赛选择，保留 2 个精英，
每代评价 24 个子代。共 1000 代，每 100 代决策一次。pc 是每对父代执行顺序交叉 OX
的概率，pm 是每个子代执行一次区间逆序变异的概率。历史中 gen 是已完成代数，pc、pm
为刚完成区间的实际概率。请自主选择接下来 100 代的两个绝对概率，均可取 [0,1]。
只返回 JSON 对象，字段 pc、pm 是数值，reason 是不超过 100 字的简短中文理由。"""
FEEDBACK = """
best 和 avg 是最短与平均路线长度，div 是路线对不共有的无向边比例均值，stall 为连续未改善代数，
gain_pct 为本区间最短长度降幅百分比，improvements 为本区间刷新最短长度的代数。"""
OPTIONS = {
    "model": MODEL,
    "temperature": 0,
    "max_tokens": 384,
    "extra_body": {"thinking": {"type": "disabled"}},
    "response_format": {"type": "json_object"},
}
TIMEOUT = 45


class Decision(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    pc: float = Field(ge=0, le=1)
    pm: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=100)


def connect():
    key = os.getenv("DEEPSEEK_API_KEY") or dotenv_values(ROOT / ".env").get(
        "DEEPSEEK_API_KEY"
    )
    if not key or not key.strip():
        raise SystemExit("请先在 code/.env 中填写 DEEPSEEK_API_KEY")
    return OpenAI(api_key=key.strip(), base_url=BASE, timeout=TIMEOUT, max_retries=0)


def messages(arm, n, history):
    visible = [
        {
            k: v
            for k, v in row.items()
            if k in ("gen", "pc", "pm")
            or (
                arm == "C"
                and k in ("best", "avg", "stall", "div", "gain_pct", "improvements")
            )
        }
        for row in history
    ]
    return [
        {"role": "system", "content": SYSTEM + (FEEDBACK if arm == "C" else "")},
        {"role": "user", "content": json.dumps({"cities": n, "history": visible})},
    ]


def ask(client, arm, n, history, current):
    start = perf_counter()
    log = {
        "error": "",
        "raw": "",
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
    }
    try:
        response = client.chat.completions.create(
            messages=messages(arm, n, history), **OPTIONS
        )
        log.update(raw=response.model_dump_json(), model=response.model)
        if u := response.usage:
            log.update(
                input_tokens=u.prompt_tokens,
                output_tokens=u.completion_tokens,
                cached_tokens=getattr(u, "prompt_cache_hit_tokens", 0) or 0,
            )
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError("incomplete")
        result = Decision.model_validate_json(choice.message.content or "")
        current = result.pc, result.pm
        log["reason"] = result.reason
    except APIStatusError as e:
        if e.status_code in (400, 401, 402, 403, 404, 422):
            raise RuntimeError(
                f"DeepSeek HTTP {e.status_code}，请检查密钥、余额或请求配置"
            ) from None
        log["error"] = f"HTTP {e.status_code}"
    except (APIError, ValidationError, IndexError, ValueError) as e:
        log["error"] = type(e).__name__
    log["wait_s"] = perf_counter() - start
    # Official off-peak / peak tariffs, CNY per million tokens.
    log["cny_low"] = (
        log["input_tokens"] - 0.98 * log["cached_tokens"] + 4 * log["output_tokens"]
    ) / 1e6
    log["cny_high"] = 2 * log["cny_low"]
    return current, log
