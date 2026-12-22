#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static float *a,*b,*c,*ref;
#ifdef USE_GPU
#include "gpu.h"
#else
#include "common.h"
#define DEVICE "cpu"
static const char *labels[]={"combined","scalar","avx2","avx2_fma"};
static Kernel *kernels[]={combined,scalar,avx2,avx2_fma};
enum { COUNT=4, REPEAT=1 };
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000.0+t.tv_nsec/1e6;
}
static double run(int h,int n,int reps) {
    memset(c,0xff,sizeof(float)*n*n);
    double start=now();
    for (int i=0;i<reps;++i) kernels[h](a,b,c,n);
    return (now()-start)/reps;
}
#endif

// 小规模全量独立点积，大规模抽查首尾和分散位置，其余与原版逐元素比较。
static void check(int h,int n) {
    int total=n*n;
    if (!h) {
        memcpy(ref,c,sizeof(float)*total);
        int samples=n<=257 ? total : 256;
        for (int s=0;s<samples;++s) {
            int pos=(int)((long long)s*(total-1)/(samples>1?samples-1:1));
#ifdef USE_GPU
            float sum=0;
#else
            double sum=0;
#endif
            for (int k=0;k<n;++k)
                sum+=a[(pos/n)*n+k]*b[k*n+pos%n];
            ref[pos]=(float)sum;
        }
    }
    for (int p=0;p<total;++p)
        if (c[p]!=ref[p]) {
            fprintf(stderr,"%s N=%d [%d,%d] got %g expected %g\n",
                    labels[h],n,p/n,p%n,c[p],ref[p]);
            exit(1);
        }
}

static void experiment(int n,int timed) {
    size_t bytes=sizeof(float)*n*n;
    a=malloc(bytes); b=malloc(bytes); c=malloc(bytes); ref=malloc(bytes);
    if (!a || !b || !c || !ref) { perror("malloc"); exit(1); }
    srand(42);
    // 边界测试使用可精确表示的有符号小数，性能测试沿用原实验输入。
    for (int i=0;i<n*n;++i) a[i]=timed ? rand()%100 : (rand()%33-16)/8.f;
    for (int i=0;i<n*n;++i) b[i]=timed ? rand()%100 : (rand()%33-16)/8.f;
#ifdef USE_GPU
    prepare(bytes);
#endif
    for (int h=0;h<COUNT;++h) {
        run(h,n,1);
        check(h,n);
    }
    printf(DEVICE " N=%d all variants PASS\n",n);
    if (timed) {
        double ms[COUNT][3],base=0;
        for (int r=0;r<3;++r)
            for (int i=0;i<COUNT;++i) {
                int h=(i+r)%COUNT;
                ms[h][r]=run(h,n,REPEAT);
                if (memcmp(c,ref,bytes)) { fprintf(stderr,"%s mismatch\n",labels[h]); exit(1); }
            }
        char path[80];
        snprintf(path,sizeof path,"output/" DEVICE "_%d.csv",n);
        FILE *f=fopen(path,"w");
        if (!f) { perror(path); exit(1); }
        fprintf(f,"algorithm,n,repeats,ms1,ms2,ms3,mean_ms,speedup,gflops\n");
        for (int h=0;h<COUNT;++h) {
            double *t=ms[h],mean=(t[0]+t[1]+t[2])/3;
            if (!h) base=mean;
            double rate=2.0*n*n*n/(mean*1e6);
            printf("%-15s %.4f ms %.3fx %.2f GFLOPS\n",labels[h],mean,base/mean,rate);
            fprintf(f,"%s,%d,%d,%.8f,%.8f,%.8f,%.8f,%.6f,%.6f\n",
                    labels[h],n,REPEAT,t[0],t[1],t[2],mean,base/mean,rate);
        }
        if (fclose(f)) { perror(path); exit(1); }
    }
#ifdef USE_GPU
    release();
#endif
    free(a); free(b); free(c); free(ref);
}

int main(int argc,char **argv) {
    setbuf(stdout,NULL);
#ifdef USE_GPU
    init();
#endif
    int sizes[]={1,3,4,12,15,16,17,20,31,32,33,63,64,65,68,127,128,129,257};
    for (size_t i=0;i<sizeof sizes/sizeof *sizes;++i) experiment(sizes[i],0);
    for (int i=1;i<argc;++i) {
        char *end;
        long n=strtol(argv[i],&end,10);
        if (*end || n<1 || n>16384) return 2;
        experiment((int)n,1);
    }
#ifdef USE_GPU
    finish();
#endif
    return 0;
}
