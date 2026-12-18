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

// CPU 矩阵乘法：1×4 循环展开
void cpu_implementation(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    // 双精度数组累加，便于与下一阶段的寄存器变量对比
    double row[N];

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
