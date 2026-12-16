# 实验一 · LLM 动态调参

在项目根目录 `qtzn/pre/` 运行以下命令。参见[环境配置](../../README.md)和[算法框架](../../ga/README.md)。模型调用可能产生费用。

## 控制器

提示词集中在 `ga/prompts.py`。固定参数组 `fixed` 只在第 0 代设置参数。人工规则组 `adaptive` 和模型组 `llm-basic` 由引擎按相同的 `--interval` 调度。模型只返回交叉率、变异率、策略和理由。

默认调用 deepseek-flash，通过 `--effort none|low|high|max` 指定思考强度，默认 low。none 关闭思考。每次输出上限 8192 tokens。完整工具对话只在内存中维护。密钥读取自环境变量 DEEPSEEK_API_KEY 或项目根目录的 `.env`。

```bash
uv run python -m ga --tsplib data/eil51.tsp --controller adaptive > adaptive.jsonl
uv run python -m ga --tsplib data/eil51.tsp --controller llm-basic --effort high --budget 20 > high.jsonl
```

决策日志中 strategy 表示模型声明的探索、开发或维持意图，只执行交叉率与变异率。模型收到当前预算进度、路径长度变异系数和上周期的最优值及均值相对降幅、多样性变化、刷新最优值次数。初次调用省略周期变化，分母为零的比率记为 null。日志中 improvements 是累计刷新次数。

模型调用次数为总代数除以间隔后向上取整。超过 `--budget` 时在发起请求前退出。日志仅在决策代记录 API 用量。

## 传统 GA 校准


运行 `uv run python -m experiments.exp1.calibrate` 和 `uv run python -m experiments.exp1.calibrate --extended` 重建两轮 CSV。详见[校准记录](../../results/exp1/calibration/calibration.md)。默认 16 个体、9599 代、每 480 代调参一次，共 20 个决策点。短试跑请同时缩短间隔，例如 50 代使用 `--interval 10`。

人工规则采用停滞阈值 10 代、正常变异率 0.2、触发变异率 0.3。见[校准与独立验证](../../results/exp1/adaptive/adaptive.md)。

## 思考强度对照

[课堂图表](../../figures/exp1/effort/effort.pdf) · [统计汇总](../../results/exp1/effort/calibration.csv) · [逐种子结果](../../results/exp1/effort/scores.csv)

在 `qtzn/pre` 下运行 `uv run python -m experiments.exp1.calibrate_effort` 仅补齐缺失的模型运行，已有结果保存在 `results/exp1/effort/runs/`。该脚本固定使用 eil51 和种子 0–4，改变实验配置时需另设输出目录。运行 `uv run python -m experiments.exp1.plot_effort` 从决策记录和两份传统基线校准 CSV 重建统计表和两张 SVG。运行 `uv run python -m experiments.exp1.plot_eil51 --effort high` 离线重放种子 0 的指定档位，重建逐周期对照图。

每档 5 次，按平均最终 Gap 选档，误差线为样本标准差。种子 0 复用原实验，无计时信息，耗时只统计种子 1–4 的并发运行墙钟时间。Token 统计包含全部 5 次。Fixed 和 Adaptive 复用原校准结果，未参与模型档位选择。测试集应独立于 eil51。

## 批量运行与离线分析

[图表索引](../../figures/README.md) · [实验数据](../../results/README.md) · [术语](../../docs/GLOSSARY.md)

在 `qtzn/pre` 下运行 `uv run python -m experiments.exp1.experiment baselines` 或 `uv run python -m experiments.exp1.experiment llm` 补齐正式实验。后者和思考强度校准可能产生 API 费用。两个入口都会校验现有记录，配置冲突时停止，保留原文件。旧记录缺少完整配置，`results/exp1/legacy.json` 按原文件摘要绑定整理时的实验配置。更改搜索算法或基线规则时应同步更新 `Job.identity` 的算法版本。

LLM 每次有效决策后保存同名 `.partial`。中断后重跑同一命令即可。程序从相同种子重放并核对已保存的状态，用历史观测和动作恢复对话，不保存密钥或模型内部推理。后续输出可能与连续运行不同，`resumes` 记录续跑位置。计时包含回放耗时，不含中断等待时间。

以下命令只读取本地运行记录，会更新对应统计表或图表。最后一步使用装有 Pycairo、PyGObject 和 librsvg 的系统 Python 导出 PNG 和 PDF。

```bash
uv run python -m experiments.exp1.analyze_formal
uv run python -m experiments.exp1.plot_formal
uv run python -m experiments.exp1.plot_effort
for effort in none low high max; do
    uv run python -m experiments.exp1.plot_eil51 --effort "$effort"
done
python scripts/export_figures.py
```
