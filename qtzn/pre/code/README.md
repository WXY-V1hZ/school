# 实验一 · 在线调整 GA 参数

当前方案见 [实验设计](../experiment-1-design.md)。A 固定，B 人工连续调节，C 使用种群反馈，D 只使用进度和历史参数。

## 运行

在本目录的 [.env](.env) 中填写 `DEEPSEEK_API_KEY=` 等号右侧的值。该文件已被 Git 忽略，进程环境中同名变量优先。本机已安装依赖，从项目目录执行以下命令即可完成模型预实验与正式测试。

```sh
cd code
.venv/bin/python experiment.py run
```

**会产生 API 费用。** 先运行 108 次预实验请求，再运行 1,080 次正式请求。只想先看预实验时用 `.venv/bin/python experiment.py run --pilot-only`。之后执行完整命令会跳过已保存的运行。请勿同时启动多个批次写入同一目录。中断时未完成的一次 GA 运行会从头计算，最多重复该次的 9 个请求。

新环境从本目录执行（本机验证使用 Python 3.15）：

```sh
uv venv --python 3.15
uv pip install -r requirements.txt
# 若没有 .env，创建它并填写 DEEPSEEK_API_KEY
.venv/bin/python -m pytest -q
```

## 运行约定

- `.venv/bin/python experiment.py calibrate` 仅离线选参，完整命令也会自动执行并复用结果。网格粗筛种子 401–410，前五名复测 411–440，同分按 pc、pm 升序。人工规则用 441–460，模型预实验用 461–463，正式测试用 101–110。
- 本机复测选出 A 为 (0.2, 0.6)，Mean Gap 18.93%。B 在最近 100 代改善至少 1% 时向 A 恢复一半。其余情况下取停滞代数除以 20 再减 1、以及 1 减多样性除以 0.05 的较大值，限制在 [0,1] 作为向 (0.7, 0.4) 移动的比例。B 的筛选成绩和 A 的复测使用不同种子，不作正式比较。
- 通过 [OpenAI Python SDK](https://api-docs.deepseek.com/zh-cn/) 调用 deepseek-flash，关闭思考，温度 0，JSON 输出，最多 384 个输出 Token。超时设置 45 秒，关闭 SDK 重试。鉴权、余额或配置错误会中止。超时、临时请求错误或不合规 JSON 会沿用原参数并记录失败。
- 一次运行的 9 次请求全部失败时保存记录并暂停。预实验 C 或 D 任一组失败超过 5/54 时暂停正式测试。排查时先查看对应运行的 JSON。若需修复配置后重做，先将整个 experiment1-results 目录改名归档，再重新运行，避免混用。仅网络中断则直接续跑。
- 主要报告配对差值及逐例分布，不默认进行显著性检验。费用按[官方定价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing)给出已返回用量的空闲和高峰估算（元）。每百万 Token 空闲时缓存命中 0.02、未命中 1、输出 4，高峰翻倍。未返回用量的调用未计入，以账单为准。

## 查看结果

`experiment1-results/` 保存离线网格、复测、人工规则明细、热力图及选定配置。首次模型运行写入 manifest.json，记录模型选项、提示词、种子与版本摘要。pilot 和 test 分开保存：

| 文件 | 内容 |
|---|---|
| summary.csv、pairs.csv | 实例均值、总均值与每个种子的配对 Gap 差，C 减对照为负表示 C 更好 |
| runs.csv、history.csv | 每次运行结果及每 100 代的状态，pc、pm 对应刚完成的区间 |
| decisions.csv | 决策点、下一阶段参数、理由、失败与用量 |
| convergence.png、cost.csv | 收敛曲线、GA 耗时、模型等待时间、调用与失败次数、Token 和估算费用 |
| 每次运行的 JSON | 完整轨迹、原始响应与重放所需决策 |

运行 `.venv/bin/python experiment.py replay` 可离线核对已保存的轨迹。新实验的输出与下方历史预实验完全分开。

---

## 历史记录 · 无 LLM 预实验

[TSPLIB 镜像](https://github.com/mastqe/tsplib) 的 14 个实例均采用 EUC_2D 逐边取整，含回程。预实验仅运行 eil51 和 kroA100。[分组与最优长度](data/optimal.json) 依据[公开基准表](https://www.mat.uc.pt/preprints/ps/p2453.pdf#page=6)及 [berlin52 参考值](https://tachsin.github.io/genoxide/examples/tsp_berlin52/)。

原始实例放在 [data/](data/)，所有 CSV 统一读写 [results/](results/)。当前四组方案的预实验记录见 [merged.csv](results/merged.csv)，其余为历史对照。

## 复现

在本目录运行，已有 .venv 可跳过首行。各批次覆盖同名结果文件。

```sh
uv --no-cache venv --python /usr/bin/python3
.venv/bin/python pilot.py
.venv/bin/python pilot.py --extended
.venv/bin/python pilot.py --long
.venv/bin/python pilot.py --static
.venv/bin/python summary.py
```

CSV 每 5 代及末代记录一次。pc、pm 为已用参数，next_pc、next_pm 为下一阶段参数。stall 为连续未刷新历史最短长度的代数。summary 输出各例平均 Gap（%）和配对严格胜次数。

## 首轮（runs.csv）

| 50 个体，100 代 | eil51 | kroA100 |
|---|---:|---:|
| A 固定 (0.8, 0.2) | 51.15 | 230.26 |
| B 每 10 代人工调整 | 54.78 | 232.17 |
| D 每 10 代随机调整 | 61.21 | 239.35 |
| B5 每 5 代 | 50.72 | 233.97 |
| B20 每 20 代 | 53.15 | 233.11 |

B 的 360 次决策中，停滞 ≥ 20 代为 0 次，多样性 D < 0.15 为 96 次。low、high 在第 10 代后分别固定 (0.9, 0.1)、(0.6, 0.6)。

A 延长到 300 代后降至 14.31%、100.64%。与 A 第 100 代等预算（4,850 次评价）的 small（26 × 201）为 41.54%、181.25%，40 对中胜 39 对。large（98 × 49）用 4,802 次评价，为 84.17%、305.21%。

## 扩展（extended.csv）

26 × 400 固定组 long 为 21.36%、114.67%，50 × 199 的 medium 为 25.52%、144.10%。B40 沿用原阈值，D 为随机组，均每 40 代决策。new10/20/40 在停滞 ≥ 10 或（D < 0.05 且停滞 ≥ 5）时提高变异率。所有人工策略的后期分支从总进度 70% 开始，探索优先。

## 长程（long.csv、static.csv）

26 个体、1,000 代，每 100 代决策一次，共 9 次。每次运行 24,026 次评价。表内为平均 Gap（%）。

| 组别 | eil51 | kroA100 |
|---|---:|---:|
| fixed 固定 (0.8, 0.2) | 8.24 | 52.40 |
| B100 原规则 | 6.28 | 34.58 |
| Bstrict 仅将 D 阈值降至 0.05 | 6.16 | 41.23 |
| D 随机 | 7.16 | 44.20 |
| high 第 100 代后固定 (0.6, 0.6) | 6.09 | 34.58 |
| static 从第 1 代固定 (0.6, 0.6) | 7.22 | 35.25 |

B100 有 356/360 次进入探索，Bstrict 为 231/360 次。后者能保留三种行为，但平均成绩未超过原规则。建议保留 high 作为无状态对照。长程试验同时改变代数和决策间隔，不能据此断定每 100 代调参最优。结果仅用于选参，未使用正式测试集。

## 更新后复跑

执行 `.venv/bin/python rerun.py` 生成 rerun.csv。每组每例 40 次，26 个体，1,000 代，每 100 代决策。A、B、D、E 对应旧脚本的 fixed、Bstrict、D、static。原种子 101–120 的 160 次最终最短长度与旧结果逐条一致。另用种子 121–140 在同两例上运行 160 次。

| Mean Gap | A 默认 | B 人工 | D 随机 | E 强固定 |
|---|---:|---:|---:|---:|
| 原种子 | 30.32% | 23.70% | 25.68% | 21.23% |
| 新种子 | 31.24% | 25.08% | 26.08% | 20.68% |

新种子下 E 对 A、B、D 的配对胜次分别为 32、27、25（各 40 对）。仅检验随机种子变化，未检验新实例或 LLM。

## 当前四组方案的无 LLM 预实验

执行 `.venv/bin/python rerun.py --merged` 生成 merged.csv。A 沿用原 E 的固定参数，B、D 同样从 (0.6, 0.6) 起步。每例 40 个种子（101–140）。C 暂未运行。

| 组别 | eil51 | kroA100 | Mean Gap |
|---|---:|---:|---:|
| A | 7.23% | 34.68% | 20.96% |
| B | 6.80% | 43.50% | 25.15% |
| D | 7.89% | 45.30% | 26.59% |
