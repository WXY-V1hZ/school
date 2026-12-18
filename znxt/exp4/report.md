# 江南大学实验报告

**实验题目　GPU 上的矩阵乘法优化与性能分析**

## 目的及要求

在 GPU 上计算两个随机初始化的 $4096\times4096$ 单精度方阵的乘积，比较基础版本、合并访存、共享内存分块、一维寄存器分块和二维寄存器分块。保持输入、线程块大小和算术精度一致，检验五种实现的结果是否一致，并分析线程映射、数据复用和每个线程的计算量对执行时间的影响。

## 环境（软、硬件平台）

| 项目 | 实验条件 |
|---|---|
| CPU | 第 13 代 Intel Core i5-13500HX |
| 主机内存 | 系统可见物理内存 31.0 GiB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，24 个流式多处理器，计算能力 8.9 |
| 显存 | CUDA 驱动接口报告的设备总内存为 7834 MiB |
| 软件平台 | Fedora Linux 45，NVIDIA 驱动 620.85.02，GCC 16.2.1，NVRTC 12.9 |
| 计算配置 | C 主程序通过 CUDA 驱动接口启动核函数，NVRTC 针对本机架构编译 CUDA C 核函数，输入、累加和输出均为 FP32 |

## 内容及步骤（包括程序流程及说明）

### 矩阵布局与输入

设矩阵阶数为 $n=4096$，每个输出元素由一行与一列的点积得到。

$$
C_{ij}=\sum_{k=0}^{n-1} A_{ik}B_{kj}.
$$

矩阵均按行连续存储，每个元素占 4 字节，每个矩阵占 64 MiB。主机以 42 为随机种子，分别生成两个取值范围为 0 至 99 的矩阵。五种算法共用同一对显存输入，输出缓冲区在每组计时前重置。

```c
    srand(42);
    for (int i=0;i<N*N;++i) a[i]=rand()%100;
    for (int i=0;i<N*N;++i) b[i]=rand()%100;
```

### 线程映射与数据复用

每个线程块固定包含 $16\times16=256$ 个线程。下表中输出块按行数和列数表示，网格按横向和纵向的线程块数表示。共享内存用量按核函数显式声明的数组容量计算。

| 算法 | 每线程输出 | 每块输出 | 网格（x × y） | 每块共享内存 |
|---|---:|---:|---:|---:|
| 基础版本 | 1 | 16 × 16 | 256 × 256 | 0 |
| 合并访存 | 1 | 16 × 16 | 256 × 256 | 0 |
| 共享内存分块 | 1 | 16 × 16 | 256 × 256 | 2 KiB |
| 一维寄存器分块 | 1 × 4 | 16 × 64 | 64 × 256 | 5 KiB |
| 二维寄存器分块 | 4 × 4 | 64 × 64 | 64 × 64 | 8 KiB |

基础版本将线程的横向坐标映射到输出行号。同一组横向相邻线程在固定 $k$ 时读取的 $A$ 元素相隔一整行，即 16384 字节，写回的输出也相隔一行。合并访存版本交换行列映射，使横向相邻的 16 个线程复用同一个 $A$ 元素，并连续读取 $B$ 的 16 个元素、连续写回 16 个结果。两个版本每个线程执行的点积长度相同，因而可以直接比较映射方式对用时的影响。

共享内存版本把公共维度分为 256 段，每段长度为 16。线程协作装入两个 $16\times16$ 的输入块，在块内完成一次局部乘加。第一次同步确保数据全部就绪，第二次同步防止部分线程提前覆盖仍在使用的输入。每个输入元素在当前块内可参与 16 次乘加。

一维寄存器分块让单个线程负责相隔 16 列的四个输出。对固定的列组，横向相邻线程仍访问相邻位置。每次内层迭代中，一个 $A$ 元素参与四次乘加。二维版本进一步让每个线程处理相隔 16 行的四组结果，将四个 $A$ 元素和四个 $B$ 元素两两相乘并更新十六个部分和。完成同样的十六次乘加，一维版本需要四组各五个输入操作数，二维版本只需八个。这里统计的是从共享数组取出的逻辑操作数，实际指令和访存事务数还受编译器与硬件影响。

### 计时和正确性检验

每种算法先预热一次。程序保存基础版本的预热结果，并由 CPU 独立计算副对角线上 64 个等间距位置的点积，覆盖两个端点。正式实验按表中顺序执行三轮，每轮每种算法连续启动十次。CUDA 事件在同一条流中记录十次启动前后的时间戳，等待结束事件完成后读取时间差。编译、预热、主机与设备之间的数据传输及校验均在计时区间外。

```c
static void launch(CUfunction fn,int h,void **args) {
    int gx = h>=3 ? N/64 : N/16;
    int gy = h==4 ? N/64 : N/16;
    GPU(cuLaunchKernel(fn,gx,gy,1,16,16,1,0,0,args,NULL));
}
```

每组十次启动结束后，程序将最后一次输出的全部 16777216 个元素与基础版本的预热结果逐字节比较。五种实现均按递增的公共维度顺序累加。该检验覆盖全部输出位置的版本间一致性，独立 CPU 点积只覆盖抽查位置。

```c
GPU(cuMemsetD8(dc,0xff,sizeof c));
GPU(cuEventRecord(start,0));
for (int t=0;t<count;++t) launch(fn[h],h,args);
GPU(cuEventRecord(end,0));
GPU(cuEventSynchronize(end));
float ms;
GPU(cuEventElapsedTime(&ms,start,end));
times[h][r]=ms/count;
GPU(cuMemcpyDtoH(c,dc,sizeof c));
if (memcmp(c,ref,sizeof c)) { fprintf(stderr,"%s mismatch\n",labels[h]); return 1; }
```

令 $T_{h,r}$ 表示算法 $h$ 在第 $r$ 轮十次启动的总毫秒数，$t_{h,r}$ 为该轮单次用时，$\bar t_h$ 为三轮均值。以基础版本均值 $\bar t_0$ 为参照，按一次乘加计两次浮点运算，计算加速比 $S_h$ 和以 GFLOPS 表示的吞吐率 $P_h$。

$$
t_{h,r}=\frac{T_{h,r}}{10},\qquad
\bar t_h=\frac{1}{3}\sum_{r=1}^{3}t_{h,r}.
$$

$$
S_h=\frac{\bar t_0}{\bar t_h},\qquad
P_h=\frac{2n^3}{10^6\bar t_h}.
$$

```c
double base = 0;
for (int h = 0; h < COUNT; ++h) {
    double sum = 0;
    for (int r = 0; r < ROUNDS; ++r)
        sum += times[h][r];
    double mean = sum / ROUNDS;
    if (!h) base = mean;
    double speedup = base / mean;
    double rate = 2.0 * N * N * N / (mean * 1e6);
    printf("%.3f %.2f %.2f\n", mean, speedup, rate);
}
```

## 运行结果

全部 64 个 CPU 抽查点与基础版本一致，五种算法的 15 组计时结果均通过全矩阵校验。图 1 展示正式实验日志在终端中的输出。各轮数值均为单次核函数的平均用时。

![图 1 GPU 计算平台、三轮计时及全矩阵校验结果](output/benchmark_result.png)

| 算法 | 第一轮（ms） | 第二轮（ms） | 第三轮（ms） | 均值（ms） | 加速比 | GFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| 基础版本 | 743.521 | 736.957 | 752.364 | 744.281 | 1.00× | 184.66 |
| 合并访存 | 188.901 | 187.465 | 188.527 | 188.298 | 3.95× | 729.90 |
| 共享内存分块 | 142.351 | 143.295 | 142.556 | 142.734 | 5.21× | 962.90 |
| 一维寄存器分块 | 107.498 | 106.875 | 110.571 | 108.315 | 6.87× | 1268.89 |
| 二维寄存器分块 | 34.336 | 35.153 | 35.222 | 34.904 | 21.32× | 3937.67 |

### 合并访存对执行时间的影响

![图 2 五种算法的单次核函数运行时间均值](output/execution_time.png)

合并访存使平均耗时从 744.281 毫秒降至 188.298 毫秒，每次节省 555.983 毫秒，占从基础版本到二维寄存器分块全部时间降幅的 78.38%。这一步没有引入共享内存，也没有增加每个线程计算的元素数。仅调整线程坐标与行列下标的对应关系，就取得了五个版本中最大的相邻阶段绝对时间降幅。

### 共享内存分块与寄存器复用

![图 3 五种算法相对基础版本的加速比](output/speedup.png)

共享内存分块将用时从 188.298 毫秒降至 142.734 毫秒，减少约 24.20%。在本次输入规模下，线程协作复用数据带来的收益足以抵消新增的块内同步和共享数组访问开销。一维寄存器分块进一步将均值降至 108.315 毫秒，相对共享内存版本减少约 24.11%。

二维版本平均用时 34.904 毫秒。图 3 中的 21.32 倍以基础版本为参照，若以一维版本为参照，二维版本的速度约为其 3.10 倍。二维版本最慢的一轮为 35.222 毫秒，仍明显短于一维版本最快一轮的 106.875 毫秒。三个轮次中五种实现的快慢顺序均一致。

### 浮点吞吐率

![图 4 五种矩阵乘法核函数的浮点吞吐率](output/gflops.png)

按统一口径，每次矩阵乘法对应约 1374.39 亿次浮点运算。二维版本达到 3937.67 GFLOPS，一维版本为 1268.89 GFLOPS。二维版本的网格只有 4096 个线程块，为基础版本的十六分之一，但每个线程计算十六个结果，矩阵乘法总运算量保持不变。两种寄存器分块的吞吐率差异与二维版本同时复用两个输入矩阵元素的计算方式相符。

## 问题及心得

### 分块大小与资源占用

一维分块将每个线程的部分和由一个增加到四个，二维分块进一步增加到十六个。若继续扩大到每线程 16 × 16 个输出，仅部分和就需要保存 256 个标量，尚未计入输入暂存值和地址变量。更大的分块可能降低同一流式多处理器上的驻留线程束数量，也可能引发寄存器溢出。实验没有采集寄存器分配、缓存命中率或占用率计数，因此不能据此认定 4 × 4 是所有分块尺寸中的最优值。

### 结论

在本机 RTX 4060 Laptop GPU 上，合并访存贡献了最大的绝对时间降幅，二维寄存器分块在五种实现中取得最高吞吐率。对相同的 4096 阶随机矩阵，二维版本平均用时由基础版本的 744.281 毫秒降至 34.904 毫秒，获得 21.32 倍加速。该结论适用于本次设备端核函数计时范围，不包含编译及主机与显存之间的数据传输耗时。

## 附录　五种矩阵乘法的 CUDA C 核函数

五种实现共用以下分块参数。横向和纵向寄存器分块尺寸分别由 TN 和 TM 控制。

```c
#define BLOCK_SIZE 16
#define TM 4
#define TN 4
```

### 基础版本

```c
extern "C" __global__ void matmul_v1(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < n) {
        float t = 0.0f;

        for (int k = 0; k < n; k++) {
            t += a[i * n + k]
                 * b[k * n + j];
        }

        c[i * n + j] = t;
    }
}
```

### 合并访存

```c
extern "C" __global__ void matmul_v2(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && j < n) {
        float t = 0.0f;

        for (int k = 0; k < n; k++) {
            t += a[i * n + k]
                 * b[k * n + j];
        }

        c[i * n + j] = t;
    }
}
```

### 共享内存分块

```c
extern "C" __global__ void matmul_v3(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    __shared__ float sa[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float sb[BLOCK_SIZE][BLOCK_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int i = blockIdx.y * BLOCK_SIZE + ty;
    int j = blockIdx.x * BLOCK_SIZE + tx;

    float t = 0.0f;

    for (int p = 0; p < n; p += BLOCK_SIZE) {

        // 协作加载矩阵分块
        sa[ty][tx] = (i < n && p + tx < n)
            ? a[i * n + p + tx] : 0.0f;
        sb[ty][tx] = (p + ty < n && j < n)
            ? b[(p + ty) * n + j] : 0.0f;

        __syncthreads();

        // 计算当前分块
        for (int k = 0; k < BLOCK_SIZE; k++) {
            t += sa[ty][k] * sb[k][tx];
        }

        __syncthreads();
    }

    if (i < n && j < n) {
        c[i * n + j] = t;
    }
}
```

### 一维寄存器分块

```c
extern "C" __global__ void matmul_v4(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    __shared__ float sa[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float sb[BLOCK_SIZE][BLOCK_SIZE * TN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int i = blockIdx.y * BLOCK_SIZE + ty;
    int j = blockIdx.x * BLOCK_SIZE * TN + tx;

    float t[TN] = {0.0f};

    for (int p = 0; p < n; p += BLOCK_SIZE) {

        // 协作加载矩阵分块
        sa[ty][tx] = (i < n && p + tx < n)
            ? a[i * n + p + tx] : 0.0f;

        for (int v = 0; v < TN; v++) {
            int col = j + v * BLOCK_SIZE;
            sb[ty][tx + v * BLOCK_SIZE] =
                (p + ty < n && col < n)
                ? b[(p + ty) * n + col] : 0.0f;
        }

        __syncthreads();

        // 1×4 寄存器分块
        for (int k = 0; k < BLOCK_SIZE; k++) {
            float reg_a = sa[ty][k];

            #pragma unroll
            for (int v = 0; v < TN; v++) {
                t[v] += reg_a * sb[k][tx + v * BLOCK_SIZE];
            }
        }

        __syncthreads();
    }

    // 写回计算结果
    #pragma unroll
    for (int v = 0; v < TN; v++) {
        int col = j + v * BLOCK_SIZE;
        if (i < n && col < n) {
            c[i * n + col] = t[v];
        }
    }
}
```

### 二维寄存器分块

```c
extern "C" __global__ void matmul_v5(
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
```
