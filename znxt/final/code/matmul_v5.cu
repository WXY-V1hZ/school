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
