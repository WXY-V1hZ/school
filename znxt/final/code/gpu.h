#include <cuda.h>
#include <nvrtc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GPU(call) do { CUresult err = (call); if (err != CUDA_SUCCESS) { \
    const char *msg = "unknown"; cuGetErrorString(err, &msg); \
    fprintf(stderr, "%s: %s\n", #call, msg); exit(1); } } while (0)
#define RTC(call) do { nvrtcResult err = (call); if (err != NVRTC_SUCCESS) { \
    fprintf(stderr, "%s: %s\n", #call, nvrtcGetErrorString(err)); exit(1); } } while (0)

// 从实验目录读取核函数，编译为当前设备的机器码。
static CUmodule compile(int major, int minor) {
    char src[65536] = "#define BLOCK_SIZE 16\n#define TM 4\n#define TN 4\n";
    for (int h=1; h<=2; ++h) {
        char path[64];
        snprintf(path, sizeof path, "%s", h==1 ? "code/matmul_v5.cu" : "code/async.cu");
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

#define DEVICE "gpu"
static const char *labels[] = {"v5","async_single","async_double"};
enum { COUNT=3, REPEAT=10 };
static CUdevice dev;
static CUmodule mod;
static CUfunction fn[COUNT];
static CUevent start,end;
static CUdeviceptr da,db,dc;

static void init(void) {
    CUcontext ctx;
    GPU(cuInit(0));
    GPU(cuDeviceGet(&dev,0));
    GPU(cuDevicePrimaryCtxRetain(&ctx,dev));
    GPU(cuCtxSetCurrent(ctx));
    int major,minor;
    char name[256];
    GPU(cuDeviceGetName(name,sizeof name,dev));
    GPU(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev));
    GPU(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev));
    printf("%s sm_%d%d\n",name,major,minor);
    if (major<8) { fprintf(stderr,"Requires sm_80+\n"); exit(1); }
    mod=compile(major,minor);
    for (int h=0; h<COUNT; ++h) {
        snprintf(name,sizeof name,"matmul_v%d",h+5);
        GPU(cuModuleGetFunction(&fn[h],mod,name));
        int regs,shared;
        GPU(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,fn[h]));
        GPU(cuFuncGetAttribute(&shared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,fn[h]));
        printf("%s regs=%d shared=%d B\n",labels[h],regs,shared);
    }
    GPU(cuEventCreate(&start,0));
    GPU(cuEventCreate(&end,0));
}

static void prepare(size_t bytes) {
    GPU(cuMemAlloc(&da,bytes));
    GPU(cuMemAlloc(&db,bytes));
    GPU(cuMemAlloc(&dc,bytes));
    GPU(cuMemcpyHtoD(da,a,bytes));
    GPU(cuMemcpyHtoD(db,b,bytes));
}

static double run(int h,int n,int reps) {
    int grid=(n+63)/64;
    size_t bytes=sizeof(float)*n*n;
    void *args[]={&da,&db,&dc,&n};
    GPU(cuMemsetD8(dc,0xff,bytes));
    GPU(cuEventRecord(start,0));
    for (int t=0;t<reps;++t)
        GPU(cuLaunchKernel(fn[h],grid,grid,1,16,16,1,0,0,args,NULL));
    GPU(cuEventRecord(end,0));
    GPU(cuEventSynchronize(end));
    float ms;
    GPU(cuEventElapsedTime(&ms,start,end));
    GPU(cuMemcpyDtoH(c,dc,bytes));
    return ms/reps;
}

static void release(void) {
    GPU(cuMemFree(da));
    GPU(cuMemFree(db));
    GPU(cuMemFree(dc));
}
static void finish(void) {
    GPU(cuEventDestroy(start));
    GPU(cuEventDestroy(end));
    GPU(cuModuleUnload(mod));
    GPU(cuDevicePrimaryCtxRelease(dev));
}
