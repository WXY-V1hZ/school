#include "common.h"

void ikj(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    // 双精度行缓冲区，保留Baseline的计算精度
    double row[n];

    for (int i = 0; i < n; i++) {

        // 初始化当前行的累加结果
        for (int j = 0; j < n; j++) {
            row[j] = 0.0;
        }

        // 将i-j-k改为i-k-j
        for (int k = 0; k < n; k++) {
            register double av = a[i * n + k];

            // 连续访问B和结果行
            for (int j = 0; j < n; j++) {
                row[j] += av * b[k * n + j];
            }
        }

        // 当前行计算完成后写回C
        for (int j = 0; j < n; j++) {
            c[i * n + j] = (float)row[j];
        }
    }
}
