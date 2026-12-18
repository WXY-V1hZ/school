#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N 1024
#define BS 32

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

// CPU 矩阵乘法：Cache Blocking / 矩阵分块
void cpu_implementation(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    // 双精度Cache子块累加缓冲区
    double tile[BS][BS];

    for (int ii = 0; ii < n; ii += BS) {
        for (int jj = 0; jj < n; jj += BS) {

            // 确定当前子块的实际大小
            int im = (n - ii < BS) ? n - ii : BS;
            int jm = (n - jj < BS) ? n - jj : BS;

            // 初始化当前C子块
            for (int i = 0; i < im; i++) {
                for (int j = 0; j < jm; j++) {
                    tile[i][j] = 0.0;
                }
            }

            // 沿公共维度进行分块累加
            for (int kk = 0; kk < n; kk += BS) {
                int km = (n - kk < BS) ? n - kk : BS;

                // 子块内部采用i-k-j循环顺序
                for (int i = 0; i < im; i++) {
                    for (int k = 0; k < km; k++) {
                        register double av = a[(ii + i) * n + kk + k];

                        for (int j = 0; j < jm; j++) {
                            tile[i][j] += av * b[(kk + k) * n + jj + j];
                        }
                    }
                }
            }

            // 完成整个K维度的累加后写回C
            for (int i = 0; i < im; i++) {
                for (int j = 0; j < jm; j++) {
                    c[(ii + i) * n + jj + j] = (float)tile[i][j];
                }
            }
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
