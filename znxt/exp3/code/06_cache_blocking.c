#include "common.h"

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
