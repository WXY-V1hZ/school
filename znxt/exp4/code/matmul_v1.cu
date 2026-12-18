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
