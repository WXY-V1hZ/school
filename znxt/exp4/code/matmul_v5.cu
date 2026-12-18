#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 1024
#define BLOCK_SIZE 16
#define REPEAT 10
#define TM 4
#define TN 4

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

// GPU 矩阵乘法：2D Register Tiling
__global__ void gpu_implementation(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    __shared__ float sa[BLOCK_SIZE * TM][BLOCK_SIZE];
    __shared__ float sb[BLOCK_SIZE][BLOCK_SIZE * TN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int i = blockIdx.y * BLOCK_SIZE * TM + ty;
    int j = blockIdx.x * BLOCK_SIZE * TN + tx;

    float t[TM][TN] = {0.0f};

    for (int p = 0; p < n; p += BLOCK_SIZE) {

        // 协作加载矩阵 A 的分块
        for (int u = 0; u < TM; u++) {
            int row = i + u * BLOCK_SIZE;
            sa[ty + u * BLOCK_SIZE][tx] =
                (row < n && p + tx < n)
                ? a[row * n + p + tx] : 0.0f;
        }

        // 协作加载矩阵 B 的分块
        for (int v = 0; v < TN; v++) {
            int col = j + v * BLOCK_SIZE;
            sb[ty][tx + v * BLOCK_SIZE] =
                (p + ty < n && col < n)
                ? b[(p + ty) * n + col] : 0.0f;
        }

        __syncthreads();

        // 4×4 寄存器分块
        for (int k = 0; k < BLOCK_SIZE; k++) {
            float reg_a[TM];
            float reg_b[TN];

            #pragma unroll
            for (int u = 0; u < TM; u++) {
                reg_a[u] = sa[ty + u * BLOCK_SIZE][k];
            }

            #pragma unroll
            for (int v = 0; v < TN; v++) {
                reg_b[v] = sb[k][tx + v * BLOCK_SIZE];
            }

            #pragma unroll
            for (int u = 0; u < TM; u++) {
                #pragma unroll
                for (int v = 0; v < TN; v++) {
                    t[u][v] += reg_a[u] * reg_b[v];
                }
            }
        }

        __syncthreads();
    }

    // 写回计算结果
    #pragma unroll
    for (int u = 0; u < TM; u++) {
        #pragma unroll
        for (int v = 0; v < TN; v++) {
            int row = i + u * BLOCK_SIZE;
            int col = j + v * BLOCK_SIZE;

            if (row < n && col < n) {
                c[row * n + col] = t[u][v];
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

    // 分配 GPU 显存
    float *d_a, *d_b, *d_c;
    size_t bytes = N * N * sizeof(float);

    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // 将输入矩阵复制到 GPU
    cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);

    // 设置线程块和线程网格
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(
        (N + (BLOCK_SIZE * TN) - 1) / (BLOCK_SIZE * TN),
        (N + (BLOCK_SIZE * TM) - 1) / (BLOCK_SIZE * TM)
    );

    // GPU 预热
    gpu_implementation<<<grid, block>>>(d_a, d_b, d_c, N);
    cudaDeviceSynchronize();

    // 创建计时事件
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    // 开始计时
    cudaEventRecord(start);

    // 重复执行矩阵乘法
    for (int r = 0; r < REPEAT; r++) {
        gpu_implementation<<<grid, block>>>(d_a, d_b, d_c, N);
    }

    // 结束计时
    cudaEventRecord(end);
    cudaEventSynchronize(end);

    // 计算平均运行时间
    float milliseconds;
    cudaEventElapsedTime(&milliseconds, start, end);
    double elapsed = milliseconds / REPEAT / 1000.0;

    // 将结果矩阵复制到 CPU
    cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost);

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
    printf("GPU time: %.6f seconds\n", elapsed);
    printf("Performance: %.3f GFLOPS\n", gflops);
    printf("C[0][0] = %.2f\n", c[0]);
    printf("Checksum: %.0f\n", checksum);

    // 释放 GPU 资源
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    return 0;
}
