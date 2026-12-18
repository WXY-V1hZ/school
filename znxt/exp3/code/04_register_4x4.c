#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N 1024

// 静态分配矩阵内存
static float a[N * N];
static float b[N * N];
static float c[N * N];

// 随机生成矩阵
void generateMatrix(float* matrix, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i * cols + j] = rand() % 100;
        }
    }
}

// CPU 矩阵乘法：4×4 循环展开 + 寄存器
void cpu_implementation(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int full = n - n % 4;

    // 每次计算4行4列
    for (int i = 0; i < full; i += 4) {
        for (int j = 0; j < full; j += 4) {
            // 16个独立的寄存器累加变量
            register double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
            register double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
            register double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
            register double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;

            for (int k = 0; k < n; k++) {
                // 读取A的4个元素
                register double a0 = a[(i + 0) * n + k];
                register double a1 = a[(i + 1) * n + k];
                register double a2 = a[(i + 2) * n + k];
                register double a3 = a[(i + 3) * n + k];

                // 读取B的4个连续元素
                register double b0 = b[k * n + j + 0];
                register double b1 = b[k * n + j + 1];
                register double b2 = b[k * n + j + 2];
                register double b3 = b[k * n + j + 3];

                // 更新第0行的4个累加结果
                c00 += a0 * b0;
                c01 += a0 * b1;
                c02 += a0 * b2;
                c03 += a0 * b3;

                // 更新第1行的4个累加结果
                c10 += a1 * b0;
                c11 += a1 * b1;
                c12 += a1 * b2;
                c13 += a1 * b3;

                // 更新第2行的4个累加结果
                c20 += a2 * b0;
                c21 += a2 * b1;
                c22 += a2 * b2;
                c23 += a2 * b3;

                // 更新第3行的4个累加结果
                c30 += a3 * b0;
                c31 += a3 * b1;
                c32 += a3 * b2;
                c33 += a3 * b3;
            }

            // 写回16个累加结果
            c[(i + 0) * n + j + 0] = (float)c00;
            c[(i + 0) * n + j + 1] = (float)c01;
            c[(i + 0) * n + j + 2] = (float)c02;
            c[(i + 0) * n + j + 3] = (float)c03;

            c[(i + 1) * n + j + 0] = (float)c10;
            c[(i + 1) * n + j + 1] = (float)c11;
            c[(i + 1) * n + j + 2] = (float)c12;
            c[(i + 1) * n + j + 3] = (float)c13;

            c[(i + 2) * n + j + 0] = (float)c20;
            c[(i + 2) * n + j + 1] = (float)c21;
            c[(i + 2) * n + j + 2] = (float)c22;
            c[(i + 2) * n + j + 3] = (float)c23;

            c[(i + 3) * n + j + 0] = (float)c30;
            c[(i + 3) * n + j + 1] = (float)c31;
            c[(i + 3) * n + j + 2] = (float)c32;
            c[(i + 3) * n + j + 3] = (float)c33;
        }
    }

    // 处理右侧和底部不足4个元素的边界
    for (int i = 0; i < n; i++) {
        for (int j = (i < full ? full : 0); j < n; j++) {
            double t = 0.0;
            for (int k = 0; k < n; k++) {
                t += (double)a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = (float)t;
        }
    }
}

int main(void) {

    // 设置固定随机数种子
    srand(42);

    // 初始化输入矩阵
    generateMatrix(a, N, N);
    generateMatrix(b, N, N);

    // 开始计时
    clock_t start = clock();

    // 执行矩阵乘法
    cpu_implementation(a, b, c, N);

    // 结束计时
    clock_t end = clock();

    // 计算运行时间
    double elapsed =
        (double)(end - start) / CLOCKS_PER_SEC;

    // 计算浮点运算性能
    double gflops = (elapsed > 0.0)
        ? 2.0 * N * N * N / elapsed / 1e9
        : 0.0;

    // 计算结果矩阵的校验和
    double checksum = 0.0;

    for (int i = 0; i < N * N; i++) {
        checksum += c[i];
    }

    // 输出实验结果
    printf("Matrix size: %d x %d\n", N, N);
    printf("CPU time: %.6f seconds\n", elapsed);
    printf("Performance: %.3f GFLOPS\n", gflops);
    printf("C[0][0] = %.2f\n", c[0]);
    printf("Checksum: %.0f\n", checksum);

    return 0;
}
