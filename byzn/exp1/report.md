# 1 实验概述

本实验是《边缘智能计算》课程实验的第一部分，主题为环境配置。后续的网络拓扑结构实验、随机策略实验与启发式策略实验均依赖统一的 Python 运行环境、深度学习框架以及边缘计算仿真平台，因此本实验的任务是在个人计算机上完成 Anaconda、PyTorch 与 RayCloudSim 的安装和配置，并通过运行官方示例验证环境的完整性。

## 1.1 实验目的

通过本实验了解 Python 虚拟环境管理的基本机制，学会使用 conda 创建、激活与管理相互隔离的运行环境；了解 PyTorch 的基本定位与安装方式，能够在 CPU 平台上完成框架的部署和导入验证；了解 RayCloudSim 这一面向云、雾、边缘计算的 Python 仿真平台，掌握其依赖安装与示例程序的运行方法；同时熟悉 Git 与 GitHub 的基本使用，为后续获取课程代码和进行版本管理建立基础。

## 1.2 实验环境

实验在 Windows 操作系统上完成，以 Anaconda Prompt 作为命令行入口。Anaconda 提供 conda 包管理器与虚拟环境管理能力；虚拟环境命名为 `aics`，解释器版本为 Python 3.8，激活后命令提示符显示为 `(aics)`，环境中安装的 Python 实际版本为 3.8.19。PyTorch 按照官网稳定版本 2.4.0 的 CPU 构建进行安装，不依赖 NVIDIA GPU 与 CUDA。RayCloudSim 从 GitHub 获取源码，并在 `aics` 环境中安装其 `requirements.txt` 所列依赖。Git 用于克隆 RayCloudSim 仓库，GitHub 账号用于访问和托管代码。

## 1.3 实验任务

实验任务包括四个部分：安装 Anaconda 并创建指定版本的虚拟环境；在虚拟环境中安装 PyTorch 并验证其可以被正常导入；安装 Git、注册 GitHub 账号并获取 RayCloudSim 源码；安装 RayCloudSim 的运行依赖并执行示例程序 `examples/demo1.py`。此外还需要回答与 conda 环境管理相关的思考题，并可选安装 VSCode 等集成开发环境。

# 2 实验原理与工具认识

## 2.1 Anaconda 与虚拟环境管理

Anaconda 是一个面向数据科学与机器学习的 Python 发行版，其核心组件是 conda 包管理器。与只管理 Python 包的 pip 不同，conda 以二进制包的形式管理依赖，能够同时处理 Python 解释器本身、编译好的科学计算库以及非 Python 的本地依赖，因此可以避免因系统库版本不一致而产生的安装失败。conda 的另一个核心能力是虚拟环境管理：每个环境拥有独立的解释器、包目录和依赖集合，环境之间互不干扰。当不同项目分别要求 Python 3.8 与 Python 3.10，或者要求同一库的不同版本时，虚拟环境可以将这些冲突隔离开来，而不必反复卸载和重装全局包。

conda 默认存在一个名为 `base` 的基础环境，安装完成后命令行提示符前会显示 `(base)`。新建环境时通过 `-n` 指定环境名称，并通过 `python=3.8` 这样的版本约束指定解释器版本，conda 会解析依赖并给出待安装的包列表，确认后写入该环境独立的目录。激活环境时，conda 修改当前 shell 的 `PATH`，使该环境的解释器和可执行程序优先被找到，同时把环境名加入提示符，提示符的变化是判断环境是否切换成功的最直接依据。退出环境使用 `conda deactivate`，环境本身及其中的包仍然保留，可以在需要时再次激活。

## 2.2 PyTorch

PyTorch 是一个开源的深度学习框架，以张量作为基本数据结构，通过自动微分机制记录张量上的运算并反向传播梯度。它采用动态计算图，计算图在每次前向执行时即时构建，因此网络结构可以包含条件分支和循环，调试时也能像普通 Python 程序一样逐行检查中间结果。这一特性使 PyTorch 适合快速原型设计，也便于将神经网络与仿真环境中的其他 Python 逻辑结合。

PyTorch 提供 CPU 与 CUDA 两种构建。CUDA 构建可以把张量运算卸载到 NVIDIA GPU 上，在大规模训练中显著提高吞吐，但要求机器具备受支持的显卡、驱动与 CUDA 运行库。CPU 构建仅依赖处理器，安装体积和配置复杂度更低，对于本课程中以小规模网络和强化学习策略为主的实验已经足够，因此选择 CPU 版本可以避免因硬件条件导致的额外配置工作。安装时同时安装的 torchvision 面向计算机视觉，提供数据集与预训练模型；torchaudio 面向音频处理，本实验虽然不涉及音频任务，但按官方命令一并安装不会影响后续使用。

## 2.3 RayCloudSim

RayCloudSim 是一个用 Python 编写的轻量级云、雾、边缘计算仿真平台，主要用于任务卸载、资源管理与调度策略的建模和分析。它基于 SimPy 构建进程式离散事件仿真：仿真时间不会按固定步长推进，而是直接从一个事件跳转到下一个事件，因此在没有事件发生的区间内不消耗计算资源，可以在墙钟时间内快速完成大时间跨度的仿真。平台使用 NetworkX 描述节点与链路构成的拓扑，使用 pandas 组织仿真数据，并使用 matplotlib、OpenCV 与 TensorBoard 等工具完成结果可视化。

RayCloudSim 将仿真对象划分为场景、环境与任务等层次。场景描述节点位置、计算能力、链路带宽等静态配置；环境维护仿真时钟、事件队列、节点状态与能量统计，并负责调度任务；任务记录数据量、每比特所需计算周期、传输速率与源节点等信息。任务被提交到环境后，平台按照传输时延与计算时延推进事件，最终输出任务完成情况以及各节点的能耗。源码结构紧凑，便于按研究需要修改策略，也便于与 PyTorch 等机器学习框架集成。其依赖中的 networkx、simpy、numpy、pandas 支撑拓扑建模、事件调度与数据处理，matplotlib、opencv-python、tensorboard 支撑结果展示，tqdm 与 PyQt5 分别用于进度显示和图形界面。PyTorch 不在 `requirements.txt` 中，需要在同一虚拟环境中单独安装。

## 2.4 Git 与 GitHub

Git 是分布式版本控制系统，每次提交都会在本地保存完整的项目快照，分支操作只涉及指针移动，因而成本很低。GitHub 是基于 Git 的代码托管平台，课程实验所需的 RayCloudSim 源码即通过 GitHub 发布。使用 `git clone` 可以把远程仓库的完整历史复制到本地，形成可直接运行的工作目录；后续若需要更新，可以使用 `git pull` 拉取远程改动。将代码托管在 GitHub 上还便于在不同设备之间同步，并为实验代码的版本回溯提供依据。

# 3 实验步骤与结果

## 3.1 安装 Anaconda 与创建虚拟环境

从 Anaconda 官方网站下载 Windows 安装包并按照安装向导完成安装。安装完成后，系统中新增 Anaconda Prompt 与 Anaconda PowerShell Prompt 两个命令行入口，本实验使用 Anaconda Prompt，因为它会自动初始化 conda 环境，避免在普通终端中手动配置环境变量。打开后提示符显示 `(base)`，说明 conda 已可用。

在 `base` 环境中创建名为 `aics`、解释器版本为 3.8 的虚拟环境，命令如下。

```bash
conda create -n aics python=3.8
```

conda 解析依赖后会列出即将安装的包，输入 `y` 确认并等待安装完成。随后激活该环境。

```bash
conda activate aics
```

激活后提示符由 `(base)` 变为 `(aics)`，如图 1 所示。此时执行的 `python`、`pip` 与后续安装的包均来自该环境，不会影响系统解释器与其他 conda 环境。

![虚拟环境激活后的命令提示符](../images/slide15_image1.png)

图 1 执行 `conda activate aics` 后提示符变为 `(aics)`

## 3.2 安装 PyTorch 并验证

打开 PyTorch 官方网站的本地安装页面，在版本选择器中依次选择稳定版 2.4.0、操作系统 Windows、包管理器 Conda、语言 Python 以及计算平台 CPU，页面给出了对应的安装命令。该选择表示只安装 CPU 构建，不引入 CUDA 相关的依赖。在已激活的 `aics` 环境中执行该命令。

```bash
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

命令中的 `cpuonly` 是 PyTorch 官方频道提供的约束包，它确保解析到的是 CPU 版本而不是 CUDA 版本；`-c pytorch` 指定从 PyTorch 官方 conda 频道获取软件包，以保证版本与构建的对应关系。安装过程需要下载较大的二进制包，conda 会同时完成依赖解析与环境登记。

安装完成后，在 Anaconda Prompt 中进入 Python 交互界面并导入 torch。

```bash
python
import torch
```

导入过程没有出现 `ModuleNotFoundError` 或其他异常，命令提示符正常返回，说明 PyTorch 已安装在 `aics` 环境中且其动态库可以被正确加载，验证结果如图 2 所示。此时 `python` 显示的版本为 3.8.19，与创建环境时指定的 3.8 主版本一致。

![PyTorch 导入验证](../images/slide13_image2.png)

图 2 在 `aics` 环境中执行 `import torch` 无报错

## 3.3 安装 Git 与注册 GitHub 账号

从 Git 官方网站下载 Windows 安装包并按照默认选项完成安装。安装后 Git 的命令行工具被加入系统路径，可以在任意终端中调用。随后在 GitHub 官网注册账号，用于访问 RayCloudSim 仓库以及后续托管实验代码。Git 与 GitHub 的配合使源码获取不再依赖手动下载压缩包，也保留了仓库的提交历史。

## 3.4 配置 RayCloudSim 运行环境

在 Anaconda Prompt 中确认当前环境仍为 `aics`，即提示符显示 `(aics)`，从而保证 RayCloudSim 的依赖与 PyTorch 安装在同一个解释器中。将 RayCloudSim 仓库克隆到本地。

```bash
git clone https://github.com/ZhangRui111/RayCloudSim.git
cd RayCloudSim
```

进入源码目录后安装依赖。

```bash
pip install -r requirements.txt
```

`requirements.txt` 中列出了 networkx、simpy、numpy、pandas、tensorboard、matplotlib、opencv-python、tqdm 与 PyQt5 等包，它们分别承担拓扑建模、离散事件调度、数值计算、数据处理、训练日志可视化、绘图、图像处理、进度显示与图形界面等功能。依赖安装完成后，RayCloudSim 的运行条件即已具备。整个配置流程如图 3 所示。

```mermaid
flowchart TD
    A[安装 Anaconda] --> B[创建虚拟环境 aics<br/>python=3.8]
    B --> C[激活虚拟环境]
    C --> D[安装 CPU 版 PyTorch]
    D --> E[导入 torch 验证]
    E --> F[克隆 RayCloudSim 源码]
    F --> G[安装 requirements.txt 依赖]
    G --> H[运行 examples/demo1.py]
```

图 3 环境配置与验证流程

## 3.5 运行示例程序

在 RayCloudSim 源码目录下执行官方示例。

```bash
python examples/demo1.py
```

该示例根据 `examples/scenarios/configs/config_1.json` 构造场景，再根据 `core/configs/env_config_null.json` 创建仿真环境，随后生成一个编号为 0 的任务，其数据量为 20、每比特所需计算周期为 10、传输速率为 20，源节点为 `n0`，目标节点为 `n1`。任务被提交给环境后，仿真推进到第 20 个时间单位并输出各节点的能耗统计。运行结果如图 4 所示。

![RayCloudSim 示例程序运行结果](../images/slide16_image2.png)

图 4 `examples/demo1.py` 的运行日志与能耗统计

终端输出的仿真日志完整记录了任务的生命周期。

```text
[0.00]: Task {0} generated in Node {n0}
[0.00]: Task {0}: {n0} --> {n1}
[1.00]: Task {0} arrived Node {n1} with {1.00}s
[1.00]: Processing Task {0} in {n1}
[11.00]: Task {0} accomplished in Node {n1} with {10.00}s

-----------------------------------------------
Energy consumption during simulation:

n0: 0.000
n1: 0.072
Averaged: 0.036
-----------------------------------------------

[20.00]: Simulation completed!
```

从日志可以看出，任务在第 0 个时间单位于 `n0` 生成并立即开始向 `n1` 传输；数据量为 20、传输速率为 20，因此经过 1 个时间单位后任务到达 `n1`；随后任务在 `n1` 上执行，计算过程持续 10 个时间单位，于第 11 个时间单位完成。仿真设定运行至第 20 个时间单位，结束时输出能耗统计。`n0` 仅承担任务的生成与发送，没有执行计算，因此其记录的能量为 0.000；`n1` 执行了任务计算，能量为 0.072；两节点的平均能耗为 0.036。日志中的时间推进与任务参数所决定的理论时延一致，输出格式与官方文档给出的示例结果一致，表明 RayCloudSim 的依赖安装、模块导入、场景加载、事件调度与能量统计均工作正常。

## 3.6 安装 VSCode

可选任务为安装 VSCode 等集成开发环境。VSCode 通过扩展支持 Python 解释器选择、代码补全、调试与 Jupyter Notebook，并可将 Anaconda 创建的 `aics` 环境指定为工作区解释器。本实验的环境创建、包安装与示例运行均在 Anaconda Prompt 中完成，命令行环境的配置不依赖图形化编辑器；若使用 VSCode，只需将其 Python 解释器指向 `aics` 环境，即可与已完成的配置衔接。

# 4 思考题

## 4.1 激活环境

激活名为 `myenv` 的虚拟环境使用

```bash
conda activate myenv
```

执行后当前 shell 的 `PATH` 被修改，提示符前出现 `(myenv)`，此后调用的 Python 与相关命令均来自该环境。退出当前环境使用 `conda deactivate`，回到激活前的环境。在 Windows 的 Anaconda Prompt 中可以直接使用上述命令；在部分 Linux 或 macOS 的旧版本 conda 中，激活命令写作 `source activate myenv`。

## 4.2 克隆环境

创建某个环境的精确副本使用

```bash
conda create --name myenv_clone --clone myenv
```

其中 `--clone` 指定被复制的源环境，`--name` 指定新环境的名称。该命令会复制源环境的解释器版本、已安装包及其版本信息，使新环境与源环境保持一致，适用于需要在保留原环境的同时开展独立修改的场景。克隆得到的环境在磁盘上占用独立空间，之后对任一环境的包进行增删都不会影响另一个。

## 4.3 查看全部环境

列出所有 conda 环境使用

```bash
conda env list
```

也可以使用等价命令

```bash
conda info --envs
```

输出中每一行对应一个环境及其所在目录，当前激活的环境前带有星号标记。借助该列表可以确认环境名称，避免在创建、激活或删除时拼写错误。

## 4.4 删除环境

删除名为 `myenv` 的环境及其全部包使用

```bash
conda remove --name myenv --all
```

也可以使用语义更明确的

```bash
conda env remove --name myenv
```

删除操作会移除该环境目录下的解释器与所有已安装包，且不可恢复，因此执行前应确认环境名称，并先通过 `conda deactivate` 退出该环境。若只是暂时不用，保留环境比删除更为稳妥。

# 5 实验结论

本实验完成了边缘智能计算课程所需的基础环境配置。Anaconda 安装成功，并创建了 Python 3.8 的 `aics` 虚拟环境，激活后提示符正确切换，环境隔离机制得到验证。PyTorch 2.4.0 的 CPU 构建在同一虚拟环境中安装完成，`import torch` 无报错，说明框架及其依赖可以正常加载。Git 与 GitHub 账号配置完成，RayCloudSim 源码被克隆到本地，`requirements.txt` 中的仿真、数值计算与可视化依赖全部安装。官方示例 `examples/demo1.py` 顺利运行，任务从 `n0` 传输到 `n1` 并在 1 个时间单位后到达，经过 10 个时间单位计算后于第 11 个时间单位完成，能耗统计为 `n0` 0.000、`n1` 0.072、平均 0.036，与任务参数和官方示例一致。通过本实验，掌握了 conda 虚拟环境的创建、激活、克隆、查看与删除方法，理解了 PyTorch CPU 构建与 CUDA 构建的差异，认识了 RayCloudSim 基于离散事件仿真的组织方式与运行流程，为后续网络拓扑结构、随机策略与启发式策略实验建立了可复现的运行环境。
