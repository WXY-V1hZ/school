// 越界时源地址回退到矩阵起点，复制零字节并将目的位置补零。
__device__ __forceinline__ void copy_one(float *dst, const float *src,
                                         int row, int col, int n) {
    bool valid = row < n && col < n;
    unsigned addr = (unsigned)__cvta_generic_to_shared(dst);
    const float *ptr = valid ? src + row*n + col : src;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(addr), "l"(ptr), "r"(valid ? 4 : 0) : "memory");
}

__device__ __forceinline__ void copy_four(float *dst, const float *src,
                                          int row, int col, int n) {
    bool valid = row < n && col < n;
    unsigned addr = (unsigned)__cvta_generic_to_shared(dst);
    const float *ptr = valid ? src + row*n + col : src;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(ptr), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void enqueue(float *sa, float *sb,
                                         const float *a, const float *b,
                                         int p, int n) {
    int x = threadIdx.x, y = threadIdx.y;
    // 行跨度对齐时，每线程搬运连续四个元素。整组越界则补零。
    if (n%4 == 0) {
        int tid = y*16+x;
        int ar = blockIdx.y*64+tid/4, ac = p+4*(tid%4);
        int br = p+tid/16, bc = blockIdx.x*64+4*(tid%16);
        copy_four(sa+4*tid,a,ar,ac,n);
        copy_four(sb+4*tid,b,br,bc,n);
    } else {
        #pragma unroll
        for (int u=0; u<4; ++u) {
            int row = y + 16*u, col = x + 16*u;
            copy_one(sa + row*16+x, a, blockIdx.y*64+row, p+x, n);
            copy_one(sb + y*64+col, b, p+y, blockIdx.x*64+col, n);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// 两版共用计算路径，只有双缓冲在计算前提交下一块。
template<int stages>
__device__ __forceinline__ void multiply(const float *a, const float *b, float *c, int n) {
    __shared__ __align__(16) float sa[stages][1024], sb[stages][1024];
    int x = threadIdx.x, y = threadIdx.y;
    float acc[4][4] = {};
    if (stages == 2) enqueue(sa[0],sb[0],a,b,0,n);
    for (int p=0; p<n; p+=16) {
        int s = (p/16)%stages;
        if (stages == 1) enqueue(sa[s],sb[s],a,b,p,n);
        // 每个线程等待自己的拷贝结束，再让整个线程块读取。
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (stages == 2 && p+16<n)
            enqueue(sa[1-s],sb[1-s],a,b,p+16,n);
        for (int k=0; k<16; ++k) {
            float left[4], right[4];
            #pragma unroll
            for (int u=0; u<4; ++u) {
                left[u] = sa[s][(y+16*u)*16+k];
                right[u] = sb[s][k*64+x+16*u];
            }
            #pragma unroll
            for (int u=0; u<4; ++u)
                #pragma unroll
                for (int v=0; v<4; ++v)
                    acc[u][v] += left[u]*right[v];
        }
        // 防止下一次写入覆盖其他线程仍在读取的分块。
        __syncthreads();
    }
    #pragma unroll
    for (int u=0; u<4; ++u)
        #pragma unroll
        for (int v=0; v<4; ++v) {
            int i = blockIdx.y*64+y+16*u, j = blockIdx.x*64+x+16*v;
            if (i<n && j<n) c[i*n+j] = acc[u][v];
        }
}

extern "C" __global__ void matmul_v6(const float *a,const float *b,float *c,int n) {
    multiply<1>(a,b,c,n);
}
extern "C" __global__ void matmul_v7(const float *a,const float *b,float *c,int n) {
    multiply<2>(a,b,c,n);
}
