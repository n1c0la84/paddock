/* Microbenchmark: can the Intel iGPU (Arc, Meteor Lake) compute Nano's CPU experts?
 * It reads 4-bit weight rows (768 values, 384 bytes) of experts the size of Nano's (2,703,360 bytes) straight from a
 * host buffer allocated by this process (VirtualAlloc + CL_MEM_USE_HOST_PTR: zero copy on a UMA iGPU), and times:
 *   - an empty kernel: the launch + wait round trip;
 *   - a "token" as Nano would run it: 28 layers x K experts, one launch and one wait per layer;
 *   - the same 28*K experts in one launch: the bandwidth ceiling.
 * Build: cl /O2 igpu_bench.c /I"%CUDA_PATH%\include" "%CUDA_PATH%\lib\x64\OpenCL.lib"
 * Run:   igpu_bench [K=8] [GB=4]                                                             */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXP 2703360
#define ROWB 384
#define ROWS (EXP / ROWB)
#define CK(x) do { cl_int e_ = (x); if (e_) { printf("%s: %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)

static const char *SRC =
"__kernel void gemv4(__global const uchar *w, __global const int *ids, __constant char *x, __global float *y, int rows) {\n"
"  const int sg = get_sub_group_local_id(), ns = get_sub_group_size();\n"
"  const int row = get_global_id(1), e = get_global_id(2);\n"
"  if (row >= rows) return;\n"
"  __global const uint *p = (__global const uint *)(w + (size_t)ids[e] * " "2703360" " + (size_t)row * 384);\n"
"  int acc = 0;\n"
"  for (int i = sg; i < 96; i += ns) {\n"           /* 96 uints = 384 bytes = 768 nibbles */
"    uint v = p[i];\n"
"    char4 lo = as_char4(v & 0x0f0f0f0fu), hi = as_char4((v >> 4) & 0x0f0f0f0fu);\n"
"    char4 xa = vload4(0, x + 8 * i), xb = vload4(0, x + 8 * i + 4);\n"
"    acc += lo.x * xa.x + lo.y * xa.y + lo.z * xa.z + lo.w * xa.w + hi.x * xb.x + hi.y * xb.y + hi.z * xb.z + hi.w * xb.w;\n"
"  }\n"
"  acc = sub_group_reduce_add(acc);\n"
"  if (sg == 0) y[(size_t)e * rows + row] = (float)acc;\n"
"}\n"
"__kernel void empty(__global float *y) { if (get_global_id(0) == 0) y[0] += 1.0f; }\n";

static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }

int main(int argc, char **argv) {
    const int K = argc > 1 ? atoi(argv[1]) : 8;
    const size_t GBs = argc > 2 ? (size_t)atoi(argv[2]) : 4;
    const int NEXP = (int)(GBs * (1ull << 30) / EXP);
    cl_platform_id plats[8]; cl_uint np; CK(clGetPlatformIDs(8, plats, &np));
    cl_device_id dev = 0; char name[256];
    for (cl_uint i = 0; i < np && !dev; i++) {
        clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof name, name, NULL);
        if (strstr(name, "Intel")) clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    }
    if (!dev) { printf("no Intel GPU platform\n"); return 1; }
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
    cl_uint cu; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);
    cl_bool uma; clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof uma, &uma, NULL);
    cl_ulong maxa; clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof maxa, &maxa, NULL);
    printf("%s, %u EU, host unified memory %d, max alloc %.1f GB; %d experts in %zu GB, K=%d per layer\n", name, cu, uma, maxa / 1073741824.0, NEXP, GBs, K);
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err); CK(err);
    cl_program pg = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err); CK(err);
    if (clBuildProgram(pg, 1, &dev, "-cl-std=CL3.0 -cl-intel-greater-than-4GB-buffer-required", NULL, NULL)) {
        char log[8192]; clGetProgramBuildInfo(pg, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); printf("%s\n", log); return 1;
    }
    cl_kernel kg = clCreateKernel(pg, "gemv4", &err); CK(err);
    cl_kernel ke = clCreateKernel(pg, "empty", &err); CK(err);

    const size_t bytes = (size_t)NEXP * EXP;
    uint8_t *host = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!host) { printf("VirtualAlloc %zu failed\n", bytes); return 1; }
    for (size_t i = 0; i < bytes; i += 8) *(uint64_t *)(host + i) = i * 0x9E3779B97F4A7C15ull;
    double t0 = now();
    cl_mem bw = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR | (1 << 23) /* CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL */, bytes, host, &err); CK(err);
    printf("host buffer wrapped in %.1f ms\n", (now() - t0) * 1e3);
    int *ids = malloc(sizeof(int) * 28 * K);
    cl_mem bids = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, sizeof(int) * 28 * K, NULL, &err); CK(err);
    char xv[768]; for (int i = 0; i < 768; i++) xv[i] = (char)(i * 7 % 255 - 127);
    cl_mem bx = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 768, xv, &err); CK(err);
    cl_mem by = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof(float) * (size_t)ROWS * 28 * K, NULL, &err); CK(err);
    int rows = ROWS;
    CK(clSetKernelArg(kg, 0, sizeof bw, &bw)); CK(clSetKernelArg(kg, 2, sizeof bx, &bx));
    CK(clSetKernelArg(kg, 3, sizeof by, &by)); CK(clSetKernelArg(kg, 4, sizeof rows, &rows));
    CK(clSetKernelArg(ke, 0, sizeof by, &by));

    /* 1. empty kernel round trip */
    size_t g1 = 64, l1 = 64;
    for (int i = 0; i < 50; i++) { CK(clEnqueueNDRangeKernel(q, ke, 1, NULL, &g1, &l1, 0, NULL, NULL)); CK(clFinish(q)); }
    t0 = now();
    for (int i = 0; i < 1000; i++) { CK(clEnqueueNDRangeKernel(q, ke, 1, NULL, &g1, &l1, 0, NULL, NULL)); CK(clFinish(q)); }
    printf("empty kernel launch + finish: %.1f us\n", (now() - t0) * 1e3);

    const size_t lsz[3] = {16, 8, 1};
    double best_tok = 1e9, best_one = 1e9;
    for (int it = 0; it < 30; it++) {
        for (int i = 0; i < 28 * K; i++) ids[i] = (int)(((unsigned)rand() * 32768u + rand()) % NEXP);
        CK(clEnqueueWriteBuffer(q, bids, CL_TRUE, 0, sizeof(int) * 28 * K, ids, 0, NULL, NULL));
        /* 2. 28 launches of K experts, a wait after each (the layer's output is needed before the next) */
        t0 = now();
        for (int L = 0; L < 28; L++) {
            cl_buffer_region rg = {sizeof(int) * L * K, sizeof(int) * K};
            cl_mem sub = clCreateSubBuffer(bids, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rg, &err); CK(err);
            CK(clSetKernelArg(kg, 1, sizeof sub, &sub));
            size_t gs[3] = {16, (size_t)((rows + 7) / 8 * 8), (size_t)K};
            CK(clEnqueueNDRangeKernel(q, kg, 3, NULL, gs, lsz, 0, NULL, NULL));
            CK(clFinish(q));
            clReleaseMemObject(sub);
        }
        double tt = now() - t0; if (tt < best_tok) best_tok = tt;
        for (int i = 0; i < 28 * K; i++) ids[i] = (int)(((unsigned)rand() * 32768u + rand()) % NEXP);
        CK(clEnqueueWriteBuffer(q, bids, CL_TRUE, 0, sizeof(int) * 28 * K, ids, 0, NULL, NULL));
        /* 3. all 28*K experts in one launch */
        CK(clSetKernelArg(kg, 1, sizeof bids, &bids));
        size_t gs[3] = {16, (size_t)((rows + 7) / 8 * 8), (size_t)(28 * K)};
        t0 = now();
        CK(clEnqueueNDRangeKernel(q, kg, 3, NULL, gs, lsz, 0, NULL, NULL));
        CK(clFinish(q));
        tt = now() - t0; if (tt < best_one) best_one = tt;
    }
    const double gb = 28.0 * K * EXP / 1e9;
    printf("token, 28 launches of %d experts: %.2f ms (%.1f GB/s)\n", K, best_tok * 1e3, gb / best_tok);
    printf("one launch of %d experts:        %.2f ms (%.1f GB/s)\n", 28 * K, best_one * 1e3, gb / best_one);
    return 0;
}
