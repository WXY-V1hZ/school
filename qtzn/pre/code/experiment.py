"""Run from code/ with .venv/bin/python experiment.py run."""

import json
from hashlib import sha256
from itertools import product

import typer

import flash
from calibrate import prepare
from engine import simulate
from pilot import ROOT, SPLITS
from search import CONFIG, OUT

app = typer.Typer(no_args_is_help=True, add_completion=False)
STAGES = {"pilot": ("CD", range(461, 464)), "test": ("ABCD", range(101, 111))}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def freeze(folder, cfg):
    inputs = ["pilot.py", "engine.py", "flash.py", "experiment.py", "requirements.txt"]
    versions = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
    manifest = {
        "calibration": cfg,
        "ga": CONFIG,
        "model": flash.OPTIONS,
        "timeout": flash.TIMEOUT,
        "retries": 0,
        "prompt": flash.SYSTEM,
        "feedback": flash.FEEDBACK,
        "stages": {
            s: {"names": list(SPLITS[s]), "arms": a, "seeds": list(seeds)}
            for s, (a, seeds) in STAGES.items()
        },
        "versions": versions,
    }
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(
        json.dumps(manifest)
    ):
        raise SystemExit("配置或代码已变化，请先归档旧结果，避免混用。")
    save(path, manifest)


def batch(folder, stage, cfg, client):
    from report import report

    arms, seeds = STAGES[stage]
    dest = folder / stage
    dest.mkdir(exist_ok=True)
    tasks = list(product(SPLITS[stage], seeds, arms))
    for i, (name, seed, arm) in enumerate(tasks, 1):
        path = dest / f"{name}-{seed}-{arm}.json"
        if path.exists():
            continue
        print(f"{stage} {i}/{len(tasks)} {path.stem}", flush=True)
        result = simulate(name, seed, arm, cfg["base"], cfg["rule"], client)
        save(path, result)
        if arm in "CD" and all(d["error"] for d in result["decisions"]):
            raise SystemExit(
                f"本轮模型请求全部失败，已保存回退记录，请检查网络或响应：{path}"
            )
    report(dest)


@app.command()
def calibrate():
    """离线筛选 A、B，绘制热力图。"""
    from report import heatmap

    cfg = prepare()
    heatmap(OUT)
    print("A:", cfg["base"], "B:", cfg["rule"])


@app.command()
def run(pilot_only: bool = False):
    """运行模型预实验，通过后继续正式测试。自动跳过已保存的运行。"""
    with flash.connect() as client:
        from report import heatmap

        cfg = prepare()
        heatmap(OUT)
        freeze(OUT, cfg)
        batch(OUT, "pilot", cfg, client)
        pilot = [json.loads(p.read_text()) for p in (OUT / "pilot").glob("*.json")]
        if pilot_only:
            return
        for arm in "CD":
            failures = sum(
                bool(d["error"])
                for r in pilot
                if r["arm"] == arm
                for d in r["decisions"]
            )
            if failures > 5:
                raise SystemExit(
                    f"预实验 {arm} 组失败 {failures}/54 次，请检查响应后再进行正式测试。"
                )
        batch(OUT, "test", cfg, client)


@app.command()
def replay():
    """离线重放已有运行并核验完整轨迹。"""
    base = json.loads((OUT / "manifest.json").read_text())["calibration"]["base"]
    count = 0
    for stage in STAGES:
        for path in (OUT / stage).glob("*.json"):
            r = json.loads(path.read_text())
            actual = simulate(
                r["name"], r["seed"], r["arm"], base, replay=r["decisions"]
            )
            if actual["history"] != r["history"]:
                raise ValueError(f"轨迹不一致：{path}")
            count += 1
    print("已验证运行数", count)


if __name__ == "__main__":
    app()
