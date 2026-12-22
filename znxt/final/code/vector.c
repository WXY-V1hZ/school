#include "common.h"
#include <immintrin.h>

#ifdef USE_FMA
#define NAME avx2_fma
#define UPDATE(a,b,c) _mm256_fmadd_pd(a,b,c)
#else
#define NAME avx2
#define UPDATE(a,b,c) _mm256_add_pd(_mm256_mul_pd(a,b),c)
#endif

// 保持实验三的分块、打包和累加顺序，每个向量对应连续四列。
void NAME(const float *a, const float *b, float *c, int n) {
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
                        // 尾块的缺失行指向零行，避免在每次乘加时判断边界。
                        static const float zero[BS] = {0};
                        const float *rows[4];
                        for (int r=0; r<4; ++r)
                            rows[r] = i+r<m ? a+(ii+i+r)*n+kk : zero;
                        __m256d acc[4];
                        for (int r=0; r<4; ++r)
                            acc[r] = _mm256_loadu_pd(&tile[i+r][j]);
                        for (int k=0; k<depth; ++k) {
                            __m256d right = _mm256_cvtps_pd(_mm_loadu_ps(panel[k]));
                            for (int r=0; r<4; ++r) {
                                double x = rows[r][k];
                                acc[r] = UPDATE(_mm256_set1_pd(x),right,acc[r]);
                            }
                        }
                        for (int r=0; r<4; ++r)
                            _mm256_storeu_pd(&tile[i+r][j],acc[r]);
                    }
                }
            }
            for (int i=0; i<m; ++i)
                for (int j=0; j<w; ++j)
                    c[(ii+i)*n+jj+j] = (float)tile[i][j];
        }
    }
}
