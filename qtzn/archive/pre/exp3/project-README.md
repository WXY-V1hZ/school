# 当遗传算法遇见 LLM

[研讨任务](docs/TASK.md) · [术语表](docs/GLOSSARY.md) · [实验结果](results/README.md) · [图表索引](figures/README.md)

## 三个实验

- [实验一 · 动态调参](experiments/exp1/README.md)比较固定参数、人工规则和模型调参。可直接查看[正式报告](results/exp1/formal/report.md)和[课堂展示 PDF](figures/exp1/formal/formal.pdf)。
- [实验二 · 设计与进化算子](experiments/exp2/README.md)研究模型生成的交叉与变异算子。已完成正式实验。
- [实验三 · 算子新颖性](experiments/exp3/README.md)比较四种提示条件下产生的变异机制，已通过离线自检。

## 快速开始

使用 Python 3.10+ 和 uv。所有命令均在 `qtzn/pre/` 下运行。

```bash
uv sync --frozen
uv run python -m unittest discover -s tests -v
uv run python -m ga --tsplib data/eil51.tsp --controller fixed --generations 50 --interval 10
```

以上命令无需模型密钥。调用模型时，在环境变量或项目根目录的 `.env` 中设置 `DEEPSEEK_API_KEY`，模型调用可能产生费用。

## 项目资料

- [算法框架](ga/README.md)介绍控制器和问题接口。两个实验共用 [TSPLIB 数据](data/)。
- [论文原文](docs/papers/)和[阅读笔记](docs/notes/)按论文对应。[汇报材料](slides/)存放课件。
- [辅助脚本](scripts/)用于导出图表和整理笔记格式。
