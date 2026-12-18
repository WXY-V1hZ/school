#include "common.h"

void reg1(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    for (int i = 0; i < n; i++) {
        int j = 0;

        for (; j + 3 < n; j += 4) {
            // 4个独立的寄存器累加变量
            register double c0 = 0.0;
            register double c1 = 0.0;
            register double c2 = 0.0;
            register double c3 = 0.0;

            for (int k = 0; k < n; k++) {
                // A元素读取一次，复用4次
                register double av = a[i * n + k];

                c0 += av * b[k * n + j + 0];
                c1 += av * b[k * n + j + 1];
                c2 += av * b[k * n + j + 2];
                c3 += av * b[k * n + j + 3];
            }

            // 累加完成后写回C
            c[i * n + j + 0] = (float)c0;
            c[i * n + j + 1] = (float)c1;
            c[i * n + j + 2] = (float)c2;
            c[i * n + j + 3] = (float)c3;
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
