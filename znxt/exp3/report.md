# 江南大学实验报告

**实验题目　CPU 上的矩阵乘法优化与性能分析**

## 目的及要求

在单线程 CPU 上计算两个随机初始化的 $4096 \times 4096$ 方阵的乘积，考察循环展开、局部累加、连续访存和缓存分块如何影响计算时间。实验保持输入、矩阵布局和累加精度一致，用基础版本逐元素校验其他六种实现。每种算法测量三次，以运行时间均值、相对基础版本的加速比和浮点吞吐率评价性能。

## 环境（软、硬件平台）

| 项目 | 实验条件 |
|---|---|
| 处理器 | 第 13 代 Intel Core i5-13500HX，系统报告 20 个逻辑处理器，矩阵乘法使用单线程 |
| 内存 | 系统可见物理内存 31.0 GiB |
| 缓存 | 运行时查询的 L1 数据缓存为 32 KiB，L2 为 2048 KiB，L3 为 24576 KiB |
| 软件平台 | Fedora Linux 45，GCC 16.2.1，C11 |
| 编译优化 | 统一使用 `-O3`、`-march=native` 和 `-ffp-contract=off` |
| 数据布局 | 按行连续存储，输入和输出为单精度浮点数，中间结果以双精度累加 |

## 内容及步骤（包括程序流程及说明）

### 输入与计算模型

设矩阵阶数为 $n$，输出矩阵中第 $i$ 行、第 $j$ 列的元素为

$$
C_{ij}=\sum_{k=0}^{n-1} A_{ik}B_{kj}.
$$

程序以 42 为随机种子，依次生成两组取值为 0 至 99 的整数并以单精度保存。全部测试共用同一对输入。每个矩阵占 64 MiB，单个输入矩阵已超过本次记录的 L3 缓存容量。不同实现的乘加次数相同，主要区别在于读取元素的顺序和每次读取后可复用的次数。

```c
    srand(42);
    for (int i = 0; i < n*n; ++i) a[i] = rand()%100;
    for (int i = 0; i < n*n; ++i) b[i] = rand()%100;
```

### 七种算法的计算过程

基础版本按行、列、公共维度的顺序计算单个点积。内层循环依次读取 $A$ 的一行和 $B$ 的一列。相邻两次读取 $B$ 的地址相隔 $4096 \times 4=16384$ 字节，无法在同一次点积中连续使用一行内的相邻元素。

$1\times4$ 循环展开同时更新同一行的四个结果，利用行缓冲区累加。每个 $A_{ik}$ 可用于四个乘积，四个对应的 $B$ 元素在内存中连续。寄存器版本将这四个部分和改写为独立的局部变量，并显式保存本次使用的 $A_{ik}$。两种写法的数学运算完全相同。

$4\times4$ 展开在四行上同时执行上述计算。每个 $k$ 取出四个 $A$ 元素和四个 $B$ 元素，用它们的外积更新十六个部分和。与单行展开相比，同一个 $B$ 元素可在四行之间复用。

连续访存版本将循环顺序改为 $i,k,j$。固定 $A_{ik}$ 后，内层循环顺序读取 $B$ 的第 $k$ 行，并更新双精度结果行。不同列之间没有累加依赖，便于编译器并行处理相邻元素。

矩阵分块版本将三个维度按 32 划分，块内仍采用 $i,k,j$ 顺序。每个输出块跨越 128 个公共维度子块进行累加。两个单精度输入块和一个双精度输出块的有效数据合计为

$$
32^2(4+4+8)=16384\ \mathrm{B}=16\ \mathrm{KiB}.
$$

这一容量约为记录的 L1 数据缓存的一半，给出了分块大小的容量依据。实际驻留情况还取决于地址映射和替换过程。

组合优化在每个缓存块内将 $B$ 的四列打包为连续的 $32\times4$ 面板，供多组输出行复用。每组以十六个局部变量累加一个 $4\times4$ 输出块，完成当前公共维度子块后写回双精度缓冲区。缓存分块限制活跃数据范围，寄存器分块减少内层循环对部分和的反复读写。面板复制包含在该算法的计时中。七个算法的完整计算函数集中列于附录。

### 计时、校验与性能指标

每轮均按表中顺序执行七种算法，共取得 21 个时间样本。程序以单调时钟测量函数调用前后的时间差。输入初始化、输出内存预写、校验和统计均在计时区间外，独立进程负责刷新进度。首次基础计算的结果作为参照。

```c
static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(1);
    }
    return t.tv_sec + t.tv_nsec * 1e-9;
}

memset(c, 0xff, bytes);
double start = now();
methods[h].run(a, b, c, n);
double elapsed = now() - start;
stop_monitor(pid);
if (elapsed <= 0) {
    fprintf(stderr, "Timer resolution too low\n");
    return 1;
}
if (!h && !r) memcpy(ref, c, bytes);
// 输入为小整数，双精度累加精确，转成 float 后应逐项相同。
for (int l = 0; l < n*n; ++l)
    if (c[l] != ref[l]) {
        fprintf(stderr, "Mismatch at (%d,%d): %g vs %g\n", l/n,l%n,c[l],ref[l]);
        return 1;
    }
times[h][r] = elapsed;
sums[h] += elapsed;
```

单个点积最大为 $4096\times99^2=40144896$。这些整数乘积和部分和可以用双精度精确表示，各版本均在累加完成后才转换为单精度，因此对最终结果采用逐元素相等判断。该判断检验各实现与基础版本的一致性。

令第 $h$ 种算法第 $r$ 轮的耗时为 $t_{h,r}$，基础版本的平均耗时为 $\bar t_0$。按每次乘加计两次浮点运算，平均耗时、加速比和以 GFLOPS 表示的吞吐率分别为

$$
\bar t_h=\frac{1}{3}\sum_{r=1}^{3}t_{h,r},\qquad
S_h=\frac{\bar t_0}{\bar t_h},\qquad
P_h=\frac{2n^3}{10^9\bar t_h}.
$$

```c
double base = 0;
for (int h = 0; h < COUNT; ++h) {
    double mean = sums[h]/reps;
    if (!h) base = mean;
    double speedup = base/mean, rate = 2.0*n*n*n/mean/1e9;
    printf("%10.6f %9.2fx %9.3f\n", mean, speedup, rate);
}
```

## 运行结果

三轮测试共耗时 4430.1 秒。图 1 中的 REF 表示基础版本提供参照，六个 PASS 表示对应实现的三次计算均通过逐元素校验。

![图 1 计算平台、三轮运行时间及七种算法的校验结果](output/benchmark_result.png)

| 算法 | 第一轮（s） | 第二轮（s） | 第三轮（s） | 均值（s） | 加速比 | GFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| 基础版本 | 897.904 | 891.533 | 882.733 | 890.723 | 1.00× | 0.154 |
| 1×4 循环展开 | 218.784 | 220.497 | 218.728 | 219.336 | 4.06× | 0.627 |
| 1×4 循环展开＋寄存器 | 238.948 | 242.691 | 236.488 | 239.376 | 3.72× | 0.574 |
| 4×4 循环展开＋寄存器 | 91.188 | 93.201 | 91.168 | 91.852 | 9.70× | 1.496 |
| 优化连续访存 | 12.356 | 13.339 | 12.411 | 12.702 | 70.12× | 10.820 |
| 矩阵分块 | 12.146 | 13.546 | 12.386 | 12.693 | 70.18× | 10.828 |
| 组合优化 | 9.165 | 10.342 | 9.563 | 9.690 | 91.92× | 14.184 |

### 循环展开与局部累加的实测差异

![图 2 七种算法的三轮运行时间均值](output/execution_time.png)

图 2 中，单行四列展开将平均耗时从 890.723 秒降至 219.336 秒。引入四个显式累加变量后，平均耗时反而增加了 20.039 秒，增幅约为 9.14%。该版本最快的一轮仍比普通展开最慢的一轮多用 15.991 秒，说明本次观察到的差距并非由某一轮异常高值造成。扩展为四行四列后，平均耗时降至 91.852 秒，约为单行寄存器版本的 38.37%。

### 访存顺序与分块效果

![图 3 以基础版本为参照的加速比](output/speedup.png)

连续访存版本仅用 12.702 秒完成一次乘法，相对于基础版本加速 70.12 倍。它与基础版本都按递增的 $k$ 顺序累加每个输出元素，差别在于内层遍历方向。行优先布局下，沿列下标连续访问使相邻元素在较短时间内参与计算，这与图 3 中观察到的大幅加速相符。

分块版在第一轮比连续访存版快约 0.211 秒，第二轮慢约 0.207 秒，第三轮快约 0.025 秒。两者平均耗时仅相差约 0.010 秒，约占连续访存版均值的 0.08%。由于两者块内或行内均采用连续访问，分块带来的额外复用还需抵消分块循环和缓冲区管理的开销。三轮数据不足以说明单独分块能稳定提高性能。

### 组合优化的收益

![图 4 七种实现的浮点吞吐率](output/gflops.png)

组合优化在三轮中均取得最短耗时。即使取其最慢的一轮 10.342 秒，也快于其余六种算法中最短的 12.146 秒。与矩阵分块版相比，组合优化的平均耗时减少 3.003 秒，降幅约为 23.66%，吞吐率由 10.828 GFLOPS 提升至 14.184 GFLOPS。该结果已经计入面板打包开销。由于各算法采用相同的运算量口径，图 4 与图 3 的排序一致。

## 问题及心得

### 源码中的寄存器声明与实际性能

普通展开版本中的四个数组元素可能被优化编译器保存在寄存器中，C 语言的 `register` 声明也无法保证具体的寄存器分配。实验同时改变了累加变量的组织形式和输入元素的复用写法，未测量生成指令或寄存器溢出次数。因此可以确认显式寄存器版本在本次测试中较慢，但不能把差异单独归因于该关键字。

### 结论

对本机单线程 4096 阶矩阵乘法，改变内层访问方向取得了比单独展开更大的收益。组合优化把相邻列的连续读取与四行间的数据复用结合起来，在全部校验通过的条件下，将平均耗时从 890.723 秒降至 9.690 秒，达到基础版本的 91.92 倍速度。实验采用固定顺序和同一组输入，结果反映该平台与参数下七种完整实现的差异，无法单独量化面板打包和寄存器分块各自的贡献。

## 附录　七种矩阵乘法的 C 语言实现

分块算法共用以下块大小定义。

```c
#define BS 32
```

### 基础版本

```c
void baseline(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double t = 0.0;

            for (int k = 0; k < n; k++) {
                t += (double)a[i * n + k]
                     * b[k * n + j];
            }

            c[i * n + j] = (float)t;
        }
    }
}
```

### 1×4 循环展开

```c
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
```

### 1×4 循环展开与寄存器累加

```c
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
```

### 4×4 循环展开与寄存器累加

```c
void reg4(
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
```

### 优化连续访存

```c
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
```

### 矩阵分块

```c
void blocking(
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
```

### 矩阵分块、连续访存与 4×4 寄存器累加

```c
// 每次固定一个输出块，在双精度缓冲区中累加所有 K 块。
void combined(const float *a, const float *b, float *c, int n) {
    for (int ii = 0; ii < n; ii += BS) {
        int m = n - ii < BS ? n - ii : BS;
        for (int jj = 0; jj < n; jj += BS) {
            int w = n - jj < BS ? n - jj : BS;
            double tile[BS][BS] = {0};
            for (int kk = 0; kk < n; kk += BS) {
                int depth = n - kk < BS ? n - kk : BS;
                for (int j = 0; j < w; j += 4) {
                    // 按每行四列打包，边界补零，内层循环连续读取。
                    float panel[BS][4];
                    for (int k = 0; k < depth; ++k)
                        for (int t = 0; t < 4; ++t)
                            panel[k][t] = j+t < w ? b[(kk+k)*n+jj+j+t] : 0;

                    for (int i = 0; i < m; i += 4) {
                        register double c00 = tile[i+0][j], c01 = tile[i+0][j+1],
                                        c02 = tile[i+0][j+2], c03 = tile[i+0][j+3];
                        register double c10 = tile[i+1][j], c11 = tile[i+1][j+1],
                                        c12 = tile[i+1][j+2], c13 = tile[i+1][j+3];
                        register double c20 = tile[i+2][j], c21 = tile[i+2][j+1],
                                        c22 = tile[i+2][j+2], c23 = tile[i+2][j+3];
                        register double c30 = tile[i+3][j], c31 = tile[i+3][j+1],
                                        c32 = tile[i+3][j+2], c33 = tile[i+3][j+3];
                        for (int k = 0; k < depth; ++k) {
                            const float *p = a + (ii+i)*n + kk+k;
                            double a0 = p[0], a1 = i+1 < m ? p[n] : 0;
                            double a2 = i+2 < m ? p[2*n] : 0;
                            double a3 = i+3 < m ? p[3*n] : 0;
                            double b0 = panel[k][0], b1 = panel[k][1];
                            double b2 = panel[k][2], b3 = panel[k][3];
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
                        tile[i+0][j] = c00;   tile[i+0][j+1] = c01;
                        tile[i+0][j+2] = c02; tile[i+0][j+3] = c03;
                        tile[i+1][j] = c10;   tile[i+1][j+1] = c11;
                        tile[i+1][j+2] = c12; tile[i+1][j+3] = c13;
                        tile[i+2][j] = c20;   tile[i+2][j+1] = c21;
                        tile[i+2][j+2] = c22; tile[i+2][j+3] = c23;
                        tile[i+3][j] = c30;   tile[i+3][j+1] = c31;
                        tile[i+3][j+2] = c32; tile[i+3][j+3] = c33;
                    }
                }
            }
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < w; ++j)
                    c[(ii+i)*n+jj+j] = (float)tile[i][j];
        }
    }
}
```
