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
