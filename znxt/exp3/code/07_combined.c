#include "common.h"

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
