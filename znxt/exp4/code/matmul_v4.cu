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
