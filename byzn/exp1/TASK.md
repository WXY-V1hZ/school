# 实验一：环境配置实验

## 概述

本实验属于《边缘智能计算》课程实验第一部分，主要目标是了解并学会使用 Python 环境管理工具、机器学习编程框架工具以及边缘计算仿真环境。

## 实验目的

了解并学会使用 Python 环境管理工具、机器学习编程框架工具以及边缘计算仿真环境。

## 主要依赖

1. **Anaconda**：Anaconda 允许用户创建隔离的工作环境，以避免不同项目间的依赖冲突。它包含了 conda 包管理器，可以轻松地安装、更新和管理 Python 包。
2. **RayCloudSim**：RayCloudSim 是一款用 Python 编写的用于云 / 雾 / 边缘计算的仿真平台。
3. **PyTorch**：PyTorch 是一个开源的机器学习库，主要用于深度学习研究和开发。它由 Facebook 的 AI 研究团队开发，特别适合快速原型设计和复杂的神经网络模型开发。

## 实验任务

安装 Anaconda、安装 PyTorch、配置 RayCloudSim 运行环境。

## 实验步骤

1. 安装 Anaconda
2. 安装 PyTorch
3. 安装 Git & 注册 Github 账号
4. 配置 RayCloudSim 运行环境
5. 完成实验报告：需要回答思考题，记录实验步骤，叙述对各个工具的理解与认识等

### 安装 Anaconda

从官网下载安装包并安装：https://www.anaconda.com/download/success ，支持 Windows、Mac、Linux 等多种系统（以下以 Windows 为例）。

安装好后系统中应当新增有软件“Anaconda Prompt”，或“Anaconda Powershell Prompt”。

![Image](../images/slide9_image1.png)

- 打开“Anaconda Prompt”创建一个新的虚拟环境，如 `conda create -n aics python=3.8`，这一命令创建了一个安装了 Python 3.8 的虚拟环境 aics。
- 激活刚刚创建的虚拟环境：`conda activate aics`。
- 接下来，就可以在虚拟环境 aics 中安装各种 Python 包，如 `conda install numpy`。
- 更多操作指令可参考：
  - Managing conda：https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-conda.html
  - Managing environments：https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html
  - User guide：https://docs.conda.io/projects/conda/en/latest/user-guide/index.html

### 安装 PyTorch

打开 Anaconda Prompt 激活指定的虚拟环境（需要先创建）：`conda activate aics`，注意命令提示符的变化。在 PyTorch 官网 https://pytorch.org/get-started/locally/ 选择合适的 PyTorch 版本，推荐选择 CPU 版本，CUDA 版本运算效率更高但需要 Nvidia GPU 支持，torchaudio 不必安装。

![Image](../images/slide11_image1.png)

根据网站指示输入指令安装 PyTorch，如：

![Image](../images/slide12_image1.png)

验证是否安装成功：依次输入 `python`、`import torch`，若无报错则安装成功。

![Image](../images/slide13_image2.png)

### 安装 Git & 注册 Github 账号

安装 Git：https://git-scm.com/downloads

注册 Github 账号：略。

### 配置 RayCloudSim

1. 打开 Anaconda Prompt。
2. 切换到指定的虚拟环境（需要先创建），如 `conda activate aics`，注意切换到的虚拟环境应当是安装了 PyTorch 的同一个虚拟环境。
3. 将 RayCloudSim（https://github.com/ZhangRui111/RayCloudSim）代码下载或 git clone 到本地。
4. Anaconda Prompt 切换到 RayCloudSim 代码目录下，执行 `pip install -r requirements.txt`。

![Image](../images/slide15_image1.png)

5. 运行示例程序：`python examples/demo1.py`，若配置成功，应当能够顺利运行。

![Image](../images/slide16_image2.png)

### 可选任务

安装 VSCode（https://code.visualstudio.com/）或者其他集成编译环境 IDE。

## 思考题

给出完成以下任务的 conda 指令。

示例 Q：create an environment with Python 3.8  
示例 A：`conda create -n myenv python=3.8`

- Q1：To activate an environment
- Q2：To make an exact copy of an environment by creating a clone of it
- Q3：To see a list of all of your environments
- Q4：To remove an environment

## 评分

课程实验部分共计 4 个上机实验，需要完成每个实验任务并提交 4 份实验报告。评分主要依据代码编写规范、模型表现、实验报告质量。

各实验占比：环境配置实验 15%、网络拓扑结构实验 20%、随机策略实验 25%、启发式策略实验 40%。
