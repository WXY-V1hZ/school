import itertools
import json

import httpx2 as http
import pandas as pd
import pytest
from openai import OpenAI

import experiment
import flash
from engine import simulate
from pilot import run


def mock_client(handler):
    return OpenAI(
        api_key="offline",
        base_url=flash.BASE,
        max_retries=0,
        http_client=http.Client(transport=http.MockTransport(handler)),
    )


def response(content):
    return http.Response(
        200,
        json={
            "id": "mock",
            "object": "chat.completion",
            "created": 1,
            "model": flash.MODEL,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "prompt_cache_hit_tokens": 20,
                "completion_tokens": 30,
                "total_tokens": 130,
            },
        },
    )


def test_sdk_and_batch(tmp_path, monkeypatch):
    requests = []

    def handler(req):
        payload = json.loads(req.content)
        requests.append(payload)
        return response('{"pc":0,"pm":1,"reason":"测试"}')

    monkeypatch.setattr(experiment, "STAGES", {"test": ("ABCD", [101])})
    monkeypatch.setitem(experiment.SPLITS, "test", {"berlin52": 7542})
    monkeypatch.setattr(experiment, "OUT", tmp_path)
    cfg = {
        "base": [0.2, 0.6],
        "rule": {"gain": 1, "div": 0.05, "stall": 20, "target": [0.7, 0.4]},
    }
    experiment.freeze(tmp_path, cfg)
    with mock_client(handler) as client:
        for _ in range(2):
            experiment.batch(tmp_path, "test", cfg, client)
    assert len(requests) == 18
    for i, p in enumerate(requests):
        assert p["model"] == "deepseek-flash" and p["thinking"] == {"type": "disabled"}
        assert p["response_format"] == {"type": "json_object"}
        history = json.loads(p["messages"][1]["content"])["history"]
        assert len(history) == i % 9 + 2
        assert all("gap" not in row for row in history)
        assert ("best" in history[-1]) == (i < 9)
        if i >= 9:
            assert all(set(row) == {"gen", "pc", "pm"} for row in history)
        assert "berlin52" not in str(p)
    folder = tmp_path / "test"
    df = pd.read_csv(folder / "history.csv")
    assert df[df.gen <= 100].groupby("gen").best.nunique().eq(1).all()
    assert (df[df.gen == 1000].evals == 24026).all()
    assert df.groupby("arm").best.diff().dropna().le(0).all()
    assert df[(df.arm == "C") & (df.gen == 200)].pm.item() == 1
    assert pd.read_csv(folder / "pairs.csv")["C-D"].item() == 0
    assert pd.read_csv(folder / "cost.csv").cached_tokens.sum() == 360
    experiment.replay()


@pytest.mark.parametrize(
    "content",
    [
        None,
        "{}",
        '{"pc":1.2,"pm":0,"reason":"a"}',
        '{"pc":false,"pm":0,"reason":"a"}',
        "invalid",
    ],
)
def test_fallback(content):
    def handler(req):
        if content is None:
            raise http.ReadTimeout("offline", request=req)
        return response(content)

    with mock_client(handler) as client:
        pair, log = flash.ask(client, "C", 51, [], (0.2, 0.6))
    assert pair == (0.2, 0.6) and log["error"]


def test_per_generation():
    saved = simulate("eil51", 101, "A", (0.6, 0.6))["history"]
    full = run(
        ("eil51", 101, "fixed", (26, 100, 1)), (0.6, 0.6), observe=lambda t, n, p, *_: p
    )
    assert saved[1]["improvements"] == sum(
        a[5] > b[5] for a, b in itertools.pairwise(full)
    )
    legacy = run(("eil51", 101, "fixed", (26, 1000, 100)), (0.6, 0.6))
    assert [x["best"] for x in saved] == [x[5] for x in legacy[::20]]
