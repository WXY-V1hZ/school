import json
from dataclasses import asdict
from typing import Literal, get_args

from openai import OpenAI
from pydantic import BaseModel

from .core import Action, Rate, State, Strategy
from .prompts import SYSTEM

Effort = Literal["none", "low", "high", "max"]
EFFORTS = get_args(Effort)
TOOL = "adjust_parameters"


class Parameters(BaseModel, extra="forbid", strict=True):
    crossover_rate: Rate
    mutation_rate: Rate
    reason: str
    strategy: Strategy


def fixed(state: State) -> Action:
    return Action(0.9, 0.2, "fixed")


def adaptive(state: State) -> Action:
    if state.stagnation >= 10:
        return Action(0.9, 0.3, "连续至少 10 代未改进，提高变异率")
    return Action(0.9, 0.2, "保持基线参数")


def observation(state: State, previous: State | None, interval: int) -> dict:
    data = asdict(state)
    data.pop("improvements")
    data["progress"] = state.generation / (state.generation + state.remaining)
    data["duration"] = min(interval, state.remaining)
    if previous:
        for field in ("best", "mean"):
            start = getattr(previous, field)
            data[field + "_improvement"] = (start - data[field]) / abs(start) if start else None
        data["diversity_change"] = state.diversity - previous.diversity
        data["improvement_count"] = state.improvements - previous.improvements
    return data


class LLMController:
    def __init__(
        self, model: str, context: str, *, client: OpenAI, interval: int,
        effort: Effort = "low",
    ):
        if effort not in EFFORTS:
            raise ValueError(f"unknown reasoning effort: {effort}")
        self.effort = effort
        self.model = model
        self.client = client
        self.interval = interval

        self.last_usage = None
        self.call_id = None
        self.previous = None
        prompt = SYSTEM.format(context=context)
        self.messages = [{"role": "system", "content": prompt}]

    def restore(self, periods):
        history = []
        for period in periods:
            state = State(**period["state"])
            history.append(dict(observation=observation(state, self.previous, self.interval),
                                action=period["action"]))
            self.previous = state
        self.messages.append(dict(role="user", content="此前已完成的调参记录：" + json.dumps(history, ensure_ascii=False)))

    def __call__(self, state: State) -> Action:
        snapshot = json.dumps(observation(state, self.previous, self.interval))

        feedback = {"role": "user", "content": snapshot}
        if self.call_id is not None:
            feedback.update(role="tool", tool_call_id=self.call_id)

        result = self.client.chat.completions.create(
            model=self.model,
            messages=[*self.messages, feedback],
            reasoning_effort=self.effort,
            max_tokens=8192,
            tools=[{"type": "function", "function": {"name": TOOL, "parameters": Parameters.model_json_schema()}}],
            tool_choice={"type": "function", "function": {"name": TOOL}},
        )

        calls = result.choices[0].message.tool_calls or []
        if len(calls) != 1 or calls[0].type != "function" or calls[0].function.name != TOOL:
            raise ValueError(f"expected exactly one {TOOL} call")
        call = calls[0]

        args = Parameters.model_validate_json(call.function.arguments)
        action = Action(**args.model_dump())

        self.messages.extend([feedback, result.choices[0].message.model_dump(exclude_none=True)])
        self.previous = state
        self.call_id = call.id
        self.last_usage = result.usage.model_dump() if result.usage else None
        return action
