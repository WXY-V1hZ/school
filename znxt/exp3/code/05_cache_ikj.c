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

// CPU 矩阵乘法：连续访存优化（i-k-j）
void cpu_implementation(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    // 双精度行缓冲区，保留Baseline的计算精度
    double row[N];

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
