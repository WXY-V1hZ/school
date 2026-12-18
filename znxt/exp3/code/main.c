#define _POSIX_C_SOURCE 200809L
#include "common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>

static const struct {
    const char *name;
    Kernel *run;
} methods[] = {
    {"Baseline", baseline}, {"Unroll 1x4", unroll}, {"Register 1x4", reg1},
    {"Register 4x4", reg4}, {"IKJ", ikj}, {"Blocking", blocking}, {"Combined", combined}
};

static int number(const char *s, int limit) {
    char *end;
    long x = strtol(s, &end, 10);
    return *end || x < 1 || x > limit ? 0 : (int)x;
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(1);
    }
    return t.tv_sec + t.tv_nsec * 1e-9;
}

enum { COUNT = sizeof methods / sizeof methods[0] };

// 独立进程每秒刷新一次，计算进程不轮询、不在计时区间打印。
static pid_t monitor(int step, int reps, double begin, double remaining) {
    if (!isatty(STDERR_FILENO)) return -1;
    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid < 0) perror("progress");
    if (pid != 0) return pid;

    double start = now();
    while (getppid() == parent) {
        double t = now();
        int used = (int)(t - begin);
        int left = (int)(remaining - (t - start) + 0.5);
        char eta[32] = "首轮估算中";
        if (step >= COUNT) {
            if (left > 0)
                snprintf(eta, sizeof eta, "约 %02d:%02d:%02d", left/3600, left/60%60, left%60);
            else
                strcpy(eta, "即将更新");
        }
        fprintf(stderr, "\r\033[K[%d/%d] %s 第%d/%d轮 | 已用 %02d:%02d:%02d | 剩余 %s",
                step+1, COUNT*reps, methods[step%COUNT].name, step/COUNT+1, reps,
                used/3600, used/60%60, used%60, eta);
        sleep(1);
    }
    _exit(0);
}

static void stop_monitor(pid_t pid) {
    if (pid <= 0) return;
    kill(pid, SIGTERM);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
    fputs("\r\033[K", stderr);
}

static void platform(void) {
    FILE *cpu = fopen("/proc/cpuinfo", "r");
    char line[512];
    if (cpu) {
        while (fgets(line, sizeof line, cpu))
            if (!strncmp(line, "model name", 10)) {
                fputs(line, stdout);
                break;
            }
        fclose(cpu);
    }
    printf("Threads available: %ld | RAM: %.1f GiB | Compiler: %s\n",
           sysconf(_SC_NPROCESSORS_ONLN),
           (double)sysconf(_SC_PHYS_PAGES)*sysconf(_SC_PAGESIZE)/1073741824, __VERSION__);
    printf("L1d/L2/L3 (KiB): %ld / %ld / %ld\n", sysconf(_SC_LEVEL1_DCACHE_SIZE)/1024,
           sysconf(_SC_LEVEL2_CACHE_SIZE)/1024, sysconf(_SC_LEVEL3_CACHE_SIZE)/1024);
}

int main(int argc, char **argv) {
    int n = argc > 1 ? number(argv[1], 4096) : 4096;
    int reps = argc > 2 ? number(argv[2], 100) : 3;
    if (!n || !reps || argc > 3) {
        fprintf(stderr, "Usage: %s [N=1..4096] [runs=1..100]\n", argv[0]);
        return 2;
    }
    if (mkdir("output", 0755) && errno != EEXIST) {
        perror("output");
        return 1;
    }
    size_t bytes = n*n*sizeof(float);
    float *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes), *ref = malloc(bytes);
    if (!a || !b || !c || !ref) {
        perror("malloc");
        return 1;
    }
    srand(42);
    for (int i = 0; i < n*n; ++i) a[i] = rand()%100;
    for (int i = 0; i < n*n; ++i) b[i] = rand()%100;

    setvbuf(stdout, NULL, _IOLBF, 0);
    platform();
    printf("N=%d | runs=%d | block=%d | seed=42 | single thread\n", n, reps, BS);
    // 验证数据单独保存，避免覆盖正式实验。
    const char *path = n == 4096 && reps >= 3 ? "output/results.csv" : "output/check.csv";
    FILE *out = fopen("output/pending.csv", "w");
    if (!out) {
        perror("output/pending.csv");
        return 1;
    }
    double times[COUNT][100], sums[COUNT] = {0};
    double begin = now();
    // 每轮跑完七种算法，避免用最慢的基础版本估算全部任务。
    for (int r = 0; r < reps; ++r) {
        for (int h = 0; h < COUNT; ++h) {
            double remaining = 0;
            if (r) {
                for (int j = 0; j < COUNT; ++j) {
                    int done = r + (j < h);
                    remaining += sums[j] / done * (reps - done);
                }
            }
            pid_t pid = monitor(r*COUNT+h, reps, begin, remaining);
            // 提前触碰输出内存，计时范围只包含矩阵乘法。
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
        }
        printf("Round %d/%d complete (%.1f s elapsed)\n", r+1, reps, now()-begin);
    }

    fprintf(out, "algorithm,n,runs");
    printf("%-15s", "Algorithm");
    for (int r = 1; r <= reps; ++r) {
        fprintf(out, ",run_%d_s", r);
        printf(" %9s%d", "Run ", r);
    }
    fprintf(out, ",mean_s,speedup,gflops\n");
    puts("    Mean(s)    Speedup    GFLOPS   Check");
    double base = 0;
    for (int h = 0; h < COUNT; ++h) {
        printf("%-15s", methods[h].name);
        fprintf(out, "%s,%d,%d", methods[h].name, n, reps);
        for (int r = 0; r < reps; ++r) {
            double elapsed = times[h][r];
            printf(" %10.6f", elapsed);
            fprintf(out, ",%.12g", elapsed);
        }
        double mean = sums[h]/reps;
        if (!h) base = mean;
        double speedup = base/mean, rate = 2.0*n*n*n/mean/1e9;
        printf(" %10.6f %9.2fx %9.3f   %s\n", mean, speedup, rate, h ? "PASS" : "REF");
        fprintf(out, ",%.12g,%.12g,%.12g\n", mean, speedup, rate);
        if (fflush(out) || ferror(out)) {
            perror("CSV");
            return 1;
        }
    }
    if (fclose(out) || rename("output/pending.csv", path)) {
        perror("CSV");
        return 1;
    }
    puts(path);
    free(a);
    free(b);
    free(c);
    free(ref);
    return 0;
}
