import numpy as np

LOWER, UPPER = -32.0, 32.0


def ackley(x):
    # 最后一轴为变量维度，其余维度表示待评估的解。
    x = np.asarray(x, dtype=float)
    rms = np.sqrt(np.mean(x * x, axis=-1))
    mean_cos = np.mean(np.cos(2.0 * np.pi * x), axis=-1)
    return -20.0 * np.exp(-0.2 * rms) - np.exp(mean_cos) + 20.0 + np.e
