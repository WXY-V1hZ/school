#include "common.h"

void unroll(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    // 双精度数组累加，便于与下一阶段的寄存器变量对比
    double row[n];

    for (int i = 0; i < n; i++) {
        int j = 0;

        // 每次计算同一行的4个元素
        for (; j + 3 < n; j += 4) {
            row[j + 0] = 0.0;
            row[j + 1] = 0.0;
            row[j + 2] = 0.0;
            row[j + 3] = 0.0;

            for (int k = 0; k < n; k++) {
                row[j + 0] += (double)a[i * n + k] * b[k * n + j + 0];
                row[j + 1] += (double)a[i * n + k] * b[k * n + j + 1];
                row[j + 2] += (double)a[i * n + k] * b[k * n + j + 2];
                row[j + 3] += (double)a[i * n + k] * b[k * n + j + 3];
            }

            c[i * n + j + 0] = (float)row[j + 0];
            c[i * n + j + 1] = (float)row[j + 1];
            c[i * n + j + 2] = (float)row[j + 2];
            c[i * n + j + 3] = (float)row[j + 3];
        }

        // 处理不足4列的剩余元素
        for (; j < n; j++) {
            double t = 0.0;
            for (int k = 0; k < n; k++) {
                t += (double)a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = (float)t;
        }
    }
}
