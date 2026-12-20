/* Nano's routed experts on the integrated GPU (Intel Arc, Meteor Lake), from the same RAM cache the CPU uses.
 *
 * The cache slots of nano_io.c are one VirtualAlloc block, wrapped once as an OpenCL buffer with CL_MEM_USE_HOST_PTR:
 * on this UMA iGPU that is zero copy, and CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL lets it be larger than 4 GB. An expert
 * is then just a byte offset in that buffer. Per batch of experts, two kernels:
 *   k_w1: h[e][r] = relu(c tanh((w1 x)[r] / c))^2, w1 in MXFP4 (E2M1 nibbles, one E8M0 scale per 32), a sub-group of
 *         16 lanes per row;
 *   k_w2: out[r] = sum_e wt[e] (w2 h[e])[r], w2 in q2k (84 bytes per 256: bf16 d, bf16 dmin, 16 scale|min bytes,
 *         64 bytes of 2-bit values), one lane per 256-block, a sub-group per row.
 * The activation stays in float (the CPU quantizes it to int8), so the results differ from the CPU's by that rounding.
 * A layer can have two batches in flight (the experts in RAM, then those that came from the disk); nano_igpu_finish
 * waits for both and adds them up. Measured on the 185H: an empty launch + wait is ~7 us, the expert weights are read
 * at ~60 GB/s, against ~30-40 for the CPU's three cores.
 */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#define MAXB 16
#define CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL (1u << 23)

static const char *SRC =
"__constant float LUT[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};\n"
"typedef struct { ulong off[16]; float wt[16]; } args_t;\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void k_w1(__global const uchar *w, __global const args_t *a, __global const float *x, __global float *h,\n"
"                   float c, uint w1s) {\n"
"  const int lane = get_sub_group_local_id(), r = get_global_id(1), e = get_global_id(2);\n"
"  __global const uchar *base = w + a->off[e];\n"
"  __global const uint *q = (__global const uint *)(base + (size_t)r * 384);\n"
"  __global const uchar *sc = base + w1s + (size_t)r * 24;\n"
"  float acc = 0.f;\n"
"  for (int m = 0; m < 6; m++) {\n"
"    const int i = lane + 16 * m;\n"                   /* uint i = elements 8i..8i+7, block i / 4 */
"    const uint v = q[i];\n"
"    const float s = as_float((uint)sc[i >> 2] << 23);\n"
"    const float4 x0 = vload4(0, x + 8 * i), x1 = vload4(0, x + 8 * i + 4);\n"
"    float t = LUT[v & 15] * x0.x + LUT[(v >> 4) & 15] * x0.y + LUT[(v >> 8) & 15] * x0.z + LUT[(v >> 12) & 15] * x0.w\n"
"            + LUT[(v >> 16) & 15] * x1.x + LUT[(v >> 20) & 15] * x1.y + LUT[(v >> 24) & 15] * x1.z + LUT[v >> 28] * x1.w;\n"
"    acc += s * t;\n"
"  }\n"
"  acc = sub_group_reduce_add(acc);\n"
"  if (lane == 0) {\n"
"    const float t = c * tanh(acc / c), v = fmax(t, 0.f);\n"
"    h[(size_t)e * 4096 + r] = v * v;\n"
"  }\n"
"}\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void k_w2(__global const uchar *w, __global const args_t *a, __global const float *h, __global float *out,\n"
"                   int n, uint w2q) {\n"
"  const int b = get_sub_group_local_id(), r = get_global_id(1);\n"
"  float acc = 0.f;\n"
"  for (int e = 0; e < n; e++) {\n"
"    __global const uchar *blk = w + a->off[e] + w2q + (size_t)r * 1344 + b * 84;\n"
"    const ushort d16 = blk[0] | (blk[1] << 8), m16 = blk[2] | (blk[3] << 8);\n"
"    const float d = as_float((uint)d16 << 16), dmin = as_float((uint)m16 << 16);\n"
"    __global const float *hv = h + (size_t)e * 4096 + 256 * b;\n"
"    __global const uint *qq = (__global const uint *)(blk + 20);\n"
"    float y = 0.f;\n"
"    for (int g = 0; g < 16; g++) {\n"                 /* sub-block g: elements 16g..16g+15 */
"      const uchar sm = blk[4 + g];\n"
"      const int k = g >> 2, hh = (g >> 1) & 1, j0 = (g & 1) * 16;\n"
"      float sq = 0.f, sh = 0.f;\n"
"      for (int u = 0; u < 4; u++) {\n"
"        const uint v = qq[(32 * hh + j0) / 4 + u] >> (2 * k);\n"
"        const float4 hx = vload4(0, hv + 16 * g + 4 * u);\n"
"        sq += (float)(v & 3) * hx.x + (float)((v >> 8) & 3) * hx.y + (float)((v >> 16) & 3) * hx.z + (float)((v >> 24) & 3) * hx.w;\n"
"        sh += hx.x + hx.y + hx.z + hx.w;\n"
"      }\n"
"      y += d * (float)(sm & 15) * sq - dmin * (float)(sm >> 4) * sh;\n"
"    }\n"
"    acc += a->wt[e] * y;\n"
"  }\n"
"  acc = sub_group_reduce_add(acc);\n"
"  if (b == 0) out[r] = acc;\n"
"}\n";

typedef struct { uint64_t off[16]; float wt[16]; } args_t;

static cl_context ctx;
static cl_command_queue q;
static cl_kernel k1[2], k2[2];
static cl_mem bw, bargs[2], bx, bh[2], bout[2];
static const uint8_t *g_base;
static unsigned g_w1s, g_w2q;
static int g_ready, g_pend[2];
static args_t g_args[2];
static float g_lat[768];
static int g_prof; static cl_event g_ev[2][2]; static double g_t1, g_t2; static long g_nk, g_ne;

#define CKR(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "nano_igpu: %s = %d\n", #x, e_); return -1; } } while (0)

/* base/bytes: the cache block; w1s, w2q: offsets of w1's scales and of w2 in an expert. 0 = ready. */
EXPORT int nano_igpu_init(const void *base, size_t bytes, unsigned w1s, unsigned w2q) {
    cl_platform_id plats[8]; cl_uint np = 0; cl_device_id dev = 0; char name[256];
    CKR(clGetPlatformIDs(8, plats, &np));
    for (cl_uint i = 0; i < np && !dev; i++) {
        clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof name, name, NULL);
        if (strstr(name, "Intel")) clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    }
    if (!dev) { fprintf(stderr, "nano_igpu: no Intel GPU\n"); return -1; }
    cl_int err;
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CKR(err);
    g_prof = getenv("NANO_IGPU_PROF") != NULL;
    const cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    q = clCreateCommandQueueWithProperties(ctx, dev, g_prof ? qp : NULL, &err); CKR(err);
    cl_program pg = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err); CKR(err);
    if (clBuildProgram(pg, 1, &dev, "-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required", NULL, NULL)) {
        static char log[16384]; clGetProgramBuildInfo(pg, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "nano_igpu build:\n%s\n", log); return -1;
    }
    bw = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR | CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL, bytes, (void *)base, &err); CKR(err);
    bx = clCreateBuffer(ctx, CL_MEM_READ_ONLY, sizeof g_lat, NULL, &err); CKR(err);
    for (int k = 0; k < 2; k++) {
        bargs[k] = clCreateBuffer(ctx, CL_MEM_READ_ONLY, sizeof(args_t), NULL, &err); CKR(err);
        bh[k] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(float) * MAXB * 4096, NULL, &err); CKR(err);
        bout[k] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(float) * 768, NULL, &err); CKR(err);
        k1[k] = clCreateKernel(pg, "k_w1", &err); CKR(err);
        k2[k] = clCreateKernel(pg, "k_w2", &err); CKR(err);
        CKR(clSetKernelArg(k1[k], 0, sizeof bw, &bw)); CKR(clSetKernelArg(k1[k], 1, sizeof bargs[k], &bargs[k]));
        CKR(clSetKernelArg(k1[k], 2, sizeof bx, &bx)); CKR(clSetKernelArg(k1[k], 3, sizeof bh[k], &bh[k]));
        CKR(clSetKernelArg(k1[k], 5, sizeof w1s, &w1s));
        CKR(clSetKernelArg(k2[k], 0, sizeof bw, &bw)); CKR(clSetKernelArg(k2[k], 1, sizeof bargs[k], &bargs[k]));
        CKR(clSetKernelArg(k2[k], 2, sizeof bh[k], &bh[k])); CKR(clSetKernelArg(k2[k], 3, sizeof bout[k], &bout[k]));
        CKR(clSetKernelArg(k2[k], 5, sizeof w2q, &w2q));
    }
    g_base = base; g_w1s = w1s; g_w2q = w2q; g_ready = 1;
    return 0;
}

EXPORT int nano_igpu_ready(void) { return g_ready; }

/* Queues batch k (0 or 1) of n experts (pointers to their bytes in the cache block, routing weights). The first
 * batch of a layer also sends the activation lat[768]. Returns at once. */
EXPORT int nano_igpu_submit(int k, int n, const uint8_t *const *ptr, const float *wt, const float *lat, float clamp) {
    if (n <= 0) return 0;
    if (n > MAXB) return -1;
    args_t *a = &g_args[k];
    for (int i = 0; i < n; i++) { a->off[i] = (uint64_t)(ptr[i] - g_base); a->wt[i] = wt[i]; }
    if (lat) { memcpy(g_lat, lat, sizeof g_lat); CKR(clEnqueueWriteBuffer(q, bx, CL_FALSE, 0, sizeof g_lat, g_lat, 0, NULL, NULL)); }
    CKR(clEnqueueWriteBuffer(q, bargs[k], CL_FALSE, 0, sizeof(args_t), a, 0, NULL, NULL));
    CKR(clSetKernelArg(k1[k], 4, sizeof clamp, &clamp));
    CKR(clSetKernelArg(k2[k], 4, sizeof n, &n));
    const size_t g1[3] = {16, 4096, (size_t)n}, l1[3] = {16, 4, 1};
    const size_t g2[2] = {16, 768}, l2[2] = {16, 4};
    CKR(clEnqueueNDRangeKernel(q, k1[k], 3, NULL, g1, l1, 0, NULL, g_prof ? &g_ev[k][0] : NULL));
    CKR(clEnqueueNDRangeKernel(q, k2[k], 2, NULL, g2, l2, 0, NULL, g_prof ? &g_ev[k][1] : NULL));
    g_ne += n;
    CKR(clFlush(q));
    g_pend[k] = 1;
    return 0;
}

/* Waits for the queued batches and writes their sum to out[768] (zeros if none). */
EXPORT int nano_igpu_finish(float *out) {
    static float o2[768];
    int have = 0;
    for (int k = 0; k < 2; k++) {
        if (!g_pend[k]) continue;
        CKR(clEnqueueReadBuffer(q, bout[k], CL_TRUE, 0, sizeof o2, have ? o2 : out, 0, NULL, NULL));
        if (have) for (int c = 0; c < 768; c++) out[c] += o2[c];
        have = 1; g_pend[k] = 0;
        if (g_prof) {
            cl_ulong a, b;
            for (int t = 0; t < 2; t++) {
                clGetEventProfilingInfo(g_ev[k][t], CL_PROFILING_COMMAND_START, sizeof a, &a, NULL);
                clGetEventProfilingInfo(g_ev[k][t], CL_PROFILING_COMMAND_END, sizeof b, &b, NULL);
                *(t ? &g_t2 : &g_t1) += (b - a) * 1e-6; clReleaseEvent(g_ev[k][t]);
            }
            if (++g_nk % 2000 == 0)
                fprintf(stderr, "igpu: %ld batches, %.1f experts each: w1 %.3f ms, w2 %.3f ms per batch\n", g_nk, (double)g_ne / g_nk, g_t1 / g_nk, g_t2 / g_nk);
        }
    }
    if (!have) memset(out, 0, 768 * sizeof(float));
    return 0;
}
