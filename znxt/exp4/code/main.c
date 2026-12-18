#include <cuda.h>
#include <nvrtc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { N=4096, ROUNDS=3, REPEAT=10, COUNT=5 };
static float a[N*N], b[N*N], c[N*N], ref[N*N];

#define GPU(call) do { CUresult err = (call); if (err != CUDA_SUCCESS) { \
    const char *msg = "unknown"; cuGetErrorString(err, &msg); \
    fprintf(stderr, "%s: %s\n", #call, msg); exit(1); } } while (0)
#define RTC(call) do { nvrtcResult err = (call); if (err != NVRTC_SUCCESS) { \
    fprintf(stderr, "%s: %s\n", #call, nvrtcGetErrorString(err)); exit(1); } } while (0)

// 从实验目录读取核函数，编译为当前设备的机器码。
static CUmodule compile(int major, int minor) {
    char src[65536] = "#define BLOCK_SIZE 16\n#define TM 4\n#define TN 4\n";
    for (int h=1; h<=COUNT; ++h) {
        char path[64];
        snprintf(path, sizeof path, "code/matmul_v%d.cu", h);
        FILE *f = fopen(path, "r");
        if (!f) { perror(path); exit(1); }
        size_t offset = strlen(src);
        size_t len = fread(src+offset, 1, sizeof src-offset-1, f);
        if (!feof(f) || ferror(f)) { fprintf(stderr,"Read failed: %s\n",path); exit(1); }
        src[offset+len] = 0;
        fclose(f);
    }
    char arch[64];
    snprintf(arch,sizeof arch,"--gpu-architecture=sm_%d%d",major,minor);
    const char *opts[] = {arch};
    nvrtcProgram prog;
    RTC(nvrtcCreateProgram(&prog,src,"kernels.cu",0,NULL,NULL));
    nvrtcResult status = nvrtcCompileProgram(prog,1,opts);
    if (status != NVRTC_SUCCESS) {
        size_t n;
        RTC(nvrtcGetProgramLogSize(prog,&n));
        char *log = malloc(n);
        RTC(nvrtcGetProgramLog(prog,log));
        fprintf(stderr,"%s\n",log);
        exit(1);
    }
    size_t size;
    RTC(nvrtcGetCUBINSize(prog,&size));
    char *data = malloc(size);
    RTC(nvrtcGetCUBIN(prog,data));
    CUmodule mod;
    GPU(cuModuleLoadData(&mod,data));
    free(data);
    RTC(nvrtcDestroyProgram(&prog));
    return mod;
}

static void launch(CUfunction fn,int h,void **args) {
    int gx = h>=3 ? N/64 : N/16;
    int gy = h==4 ? N/64 : N/16;
    GPU(cuLaunchKernel(fn,gx,gy,1,16,16,1,0,0,args,NULL));
}

int main(int argc,char **argv) {
    int probe = argc==2 && !strcmp(argv[1],"--probe");
    if (argc!=1 && !probe) return 2;
    CUdevice dev;
    CUcontext ctx;
    GPU(cuInit(0));
    GPU(cuDeviceGet(&dev,0));
    GPU(cuDevicePrimaryCtxRetain(&ctx,dev));
    GPU(cuCtxSetCurrent(ctx));
    int major,minor,sm,vm,vn;
    char name[256],line[256];
    size_t mem;
    GPU(cuDeviceGetName(name,sizeof name,dev));
    GPU(cuDeviceTotalMem(&mem,dev));
    GPU(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev));
    GPU(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev));
    GPU(cuDeviceGetAttribute(&sm,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,dev));
    RTC(nvrtcVersion(&vm,&vn));
    FILE *cpu = fopen("/proc/cpuinfo","r");
    if (cpu) {
        while (fgets(line,sizeof line,cpu))
            if (!strncmp(line,"model name",10)) { fputs(line,stdout); break; }
        fclose(cpu);
    }
    printf("RAM %.1f GiB | GCC %s | NVRTC %d.%d\n",
           (double)sysconf(_SC_PHYS_PAGES)*sysconf(_SC_PAGESIZE)/1073741824,__VERSION__,vm,vn);
    printf("%s | %zu MiB | %d SM | CC %d.%d\n",name,mem>>20,sm,major,minor);
    CUmodule mod = compile(major,minor);
    CUfunction fn[COUNT];
    for (int h=0; h<COUNT; ++h) {
        snprintf(line,sizeof line,"matmul_v%d",h+1);
        GPU(cuModuleGetFunction(&fn[h],mod,line));
    }
    srand(42);
    for (int i=0;i<N*N;++i) a[i]=rand()%100;
    for (int i=0;i<N*N;++i) b[i]=rand()%100;
    CUdeviceptr da,db,dc;
    GPU(cuMemAlloc(&da,sizeof a));
    GPU(cuMemAlloc(&db,sizeof b));
    GPU(cuMemAlloc(&dc,sizeof c));
    GPU(cuMemcpyHtoD(da,a,sizeof a));
    GPU(cuMemcpyHtoD(db,b,sizeof b));
    int n=N;
    void *args[]={&da,&db,&dc,&n};
    CUevent start,end;
    GPU(cuEventCreate(&start,0));
    GPU(cuEventCreate(&end,0));
    const char *labels[]={"Baseline","Coalesced","Shared","Register 1x4","Register 4x4"};
    // 各版本预热一次，先用独立的 CPU 点积抽查基准结果。
    for (int h=0; h<COUNT; ++h) {
        launch(fn[h],h,args);
        GPU(cuCtxSynchronize());
        if (!h) {
            GPU(cuMemcpyDtoH(ref,dc,sizeof ref));
            for (int s=0;s<64;++s) {
                int i=s*65,j=N-1-i;
                float sum=0;
                for (int k=0;k<N;++k) sum+=a[i*N+k]*b[k*N+j];
                if (sum!=ref[i*N+j]) { fprintf(stderr,"CPU mismatch\n"); return 1; }
            }
        }
    }
    double times[COUNT][ROUNDS]={0};
    printf("N=%d | FP32 | seed=42 | block=16x16 | CPU samples: 64 PASS\n",N);
    for (int r=0;r<(probe?1:ROUNDS);++r) {
        for (int h=0;h<COUNT;++h) {
            int count=probe?1:REPEAT;
            GPU(cuMemsetD8(dc,0xff,sizeof c));
            GPU(cuEventRecord(start,0));
            for (int t=0;t<count;++t) launch(fn[h],h,args);
            GPU(cuEventRecord(end,0));
            GPU(cuEventSynchronize(end));
            float ms;
            GPU(cuEventElapsedTime(&ms,start,end));
            times[h][r]=ms/count;
            GPU(cuMemcpyDtoH(c,dc,sizeof c));
            if (memcmp(c,ref,sizeof c)) { fprintf(stderr,"%s mismatch\n",labels[h]); return 1; }
            if (probe) printf("%s %.3f ms PASS\n",labels[h],ms);
        }
    }
    if (!probe) {
        FILE *f=fopen("output/results.csv","w");
        if (!f) { perror("results.csv"); return 1; }
        fprintf(f,"algorithm,n,runs,run_1_ms,run_2_ms,run_3_ms,mean_ms,speedup,gflops\n");
        puts("CUDA events | 3 rounds x 10 launches | time per kernel (ms)");
        puts("Algorithm        Run 1     Run 2     Run 3      Mean   Speedup    GFLOPS   Check");
        double base=0;
        for (int h=0;h<COUNT;++h) {
            double sum=0;
            printf("%-13s",labels[h]);
            fprintf(f,"%s,%d,%d",labels[h],N,ROUNDS);
            for (int r=0;r<ROUNDS;++r) {
                sum+=times[h][r];
                printf("%9.3f ",times[h][r]);
                fprintf(f,",%.9f",times[h][r]);
            }
            double mean=sum/ROUNDS;
            if (!h) base=mean;
            double speedup=base/mean, rate=2.0*N*N*N/(mean*1e6);
            printf("%8.3f %8.2fx %9.2f   PASS\n",mean,speedup,rate);
            fprintf(f,",%.9f,%.9f,%.9f\n",mean,speedup,rate);
        }
        if (fclose(f)) return 1;
    }
    GPU(cuEventDestroy(start));
    GPU(cuEventDestroy(end));
    GPU(cuMemFree(da));
    GPU(cuMemFree(db));
    GPU(cuMemFree(dc));
    GPU(cuModuleUnload(mod));
    GPU(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
