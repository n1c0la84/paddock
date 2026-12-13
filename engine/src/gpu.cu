// Qwen4-35B-A3B trunk on the GPU (sm_89). Kernels follow src/ref.c step by step; weights
// stay in their GGUF formats (F32, F16, BF16, Q8_0, Q5_K, Q6_K) and are dequantized on the fly.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>
#include <atomic>
#include <thread>

extern "C" {
#include "gpu.h"
#include "quant.h"
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "q4e cuda: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

enum { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q5_K = 13, T_Q6_K = 14, T_BF16 = 30 };

struct dmat { const uint8_t *d; uint32_t type, ncols, nrows, rb; };

/* ------------------------------------------------------------------ dequant 8 values */

__device__ __forceinline__ float h2f(const uint8_t *p) { return __half2float(*(const __half *)p); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t *q, int &d, int &m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int T> __device__ __forceinline__ void deq8(const uint8_t *row, uint32_t e, float *v);

template <> __device__ __forceinline__ void deq8<T_F32>(const uint8_t *row, uint32_t e, float *v) {
    const float4 a = *(const float4 *)(row + 4 * e), b = *(const float4 *)(row + 4 * e + 16);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
template <> __device__ __forceinline__ void deq8<T_F16>(const uint8_t *row, uint32_t e, float *v) {
    const uint4 u = *(const uint4 *)(row + 2 * e);
    const __half2 *h = (const __half2 *)&u;
    for (int i = 0; i < 4; i++) { float2 f = __half22float2(h[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
}
template <> __device__ __forceinline__ void deq8<T_BF16>(const uint8_t *row, uint32_t e, float *v) {
    const uint4 u = *(const uint4 *)(row + 2 * e);
    const uint32_t w[4] = { u.x, u.y, u.z, u.w };
    for (int i = 0; i < 4; i++) { v[2 * i] = __uint_as_float(w[i] << 16); v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u); }
}
template <> __device__ __forceinline__ void deq8<T_Q8_0>(const uint8_t *row, uint32_t e, float *v) {
    const uint8_t *b = row + (e >> 5) * 34;
    const float d = h2f(b);
    const uint16_t *q = (const uint16_t *)(b + 2 + (e & 31));
    for (int i = 0; i < 4; i++) {
        const uint16_t w = q[i];
        v[2 * i] = d * (float)(int8_t)(w & 0xFF);
        v[2 * i + 1] = d * (float)(int8_t)(w >> 8);
    }
}
template <> __device__ __forceinline__ void deq8<T_Q5_K>(const uint8_t *row, uint32_t e, float *v) {
    const uint8_t *b = row + (e >> 8) * 176;
    const uint32_t i = e & 255, j = i >> 6, l0 = i & 63, hi = l0 >= 32, ll = l0 & 31, sub = 2 * j + hi;
    int sc, mn;
    scale_min_k4((int)sub, b + 4, sc, mn);
    const float d1 = h2f(b) * sc, m1 = h2f(b + 2) * mn;
    const uint2 qv = *(const uint2 *)(b + 48 + 32 * j + ll);
    const uint2 hv = *(const uint2 *)(b + 16 + ll);
    const uint8_t *q = (const uint8_t *)&qv, *h = (const uint8_t *)&hv;
    for (int t = 0; t < 8; t++) {
        const int nib = hi ? (q[t] >> 4) : (q[t] & 0xF);
        const int hb = (h[t] >> sub) & 1;
        v[t] = d1 * (float)(nib | (hb << 4)) - m1;
    }
}
template <> __device__ __forceinline__ void deq8<T_Q6_K>(const uint8_t *row, uint32_t e, float *v) {
    const uint8_t *b = row + (e >> 8) * 210;
    const uint32_t i = e & 255, n = i >> 7, r = i & 127, qq = r >> 5, l0 = r & 31, is = l0 >> 4;
    const float d = h2f(b + 208) * (float)((const int8_t *)(b + 192))[8 * n + is + 2 * qq];
    const uint16_t *ql = (const uint16_t *)(b + 64 * n + l0 + (qq & 1) * 32);
    const uint16_t *qh = (const uint16_t *)(b + 128 + 32 * n + l0);
    const int sl = (qq >> 1) * 4, sh = 2 * qq;
    for (int t = 0; t < 4; t++) {
        const uint16_t a = ql[t], c = qh[t];
        v[2 * t] = d * (float)((int)(((a & 0xFF) >> sl) & 0xF | ((((c & 0xFF) >> sh) & 3) << 4)) - 32);
        v[2 * t + 1] = d * (float)((int)(((a >> 8) >> sl) & 0xF | ((((c >> 8) >> sh) & 3) << 4)) - 32);
    }
}

/* ------------------------------------------------------------------ matvec */

__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* y[r] = W.row(r0 + r) . x for r < n. A block of 8 warps covers 8/WPR rows; the WPR warps of
 * a row take interleaved 256-column slices and are summed through shared memory. */
template <int T, int WPR> __global__ void __launch_bounds__(256) k_mv(dmat W, const float *__restrict__ x, float *__restrict__ y, uint32_t r0, uint32_t n) {
    __shared__ float part[8];
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (8 / WPR) + w / WPR, slice = w % WPR;
    float acc = 0.0f;
    if (r < n) {
        const uint8_t *row = W.d + (uint64_t)(r0 + r) * W.rb;
#pragma unroll 4
        for (uint32_t base = slice * 256; base < W.ncols; base += 256 * WPR) {
            const uint32_t e = base + lane * 8;
            float v[8];
            deq8<T>(row, e, v);
            const float4 a = *(const float4 *)(x + e), b = *(const float4 *)(x + e + 4);
            acc += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
        }
    }
    acc = warp_sum(acc);
    if (WPR == 1) { if (lane == 0 && r < n) y[r] = acc; return; }
    if (lane == 0) part[w] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && r < n) {
        float t = 0.0f;
        for (int k = 0; k < WPR; k++) t += part[w + k];
        y[r] = t;
    }
}

template <int T> static void mv_t(cudaStream_t s, const dmat &W, const float *x, float *y, uint32_t r0, uint32_t n) {
    /* enough warps to fill 24 SMs: split wide rows when there are few of them */
    uint32_t wpr = 1;
    while (wpr < 8 && (uint64_t)n * wpr < 4096 && W.ncols / 256 >= 2 * wpr) wpr *= 2;
    const dim3 blk(256);
    switch (wpr) {
    case 1: k_mv<T, 1><<<(n + 7) / 8, blk, 0, s>>>(W, x, y, r0, n); break;
    case 2: k_mv<T, 2><<<(n + 3) / 4, blk, 0, s>>>(W, x, y, r0, n); break;
    case 4: k_mv<T, 4><<<(n + 1) / 2, blk, 0, s>>>(W, x, y, r0, n); break;
    default: k_mv<T, 8><<<n, blk, 0, s>>>(W, x, y, r0, n); break;
    }
}


/* Integer matvec for the k-quants (the float path is instruction bound): each block first
 * quantizes x to int8 per 32 values in shared memory, then every lane decodes 8 weights to
 * bytes and uses dp4a. A lane's 8 values always lie in one 32-value block of x. */
#define MVQ_MAXC 8192
template <int T> __device__ __forceinline__ float dotq8(const uint8_t *row, uint32_t e, int x0, int x1, float xd);
template <> __device__ __forceinline__ float dotq8<T_Q5_K>(const uint8_t *row, uint32_t e, int x0, int x1, float xd) {
    const uint8_t *b = row + (e >> 8) * 176;
    const uint32_t i = e & 255, j = i >> 6, l0 = i & 63, hi = l0 >= 32, ll = l0 & 31, sub = 2 * j + hi;
    int sc, mn;
    scale_min_k4((int)sub, b + 4, sc, mn);
    const uint2 qv = *(const uint2 *)(b + 48 + 32 * j + ll);
    const uint2 hv = *(const uint2 *)(b + 16 + ll);
    const uint32_t sh = hi ? 4 : 0;
    const int v0 = (int)(((qv.x >> sh) & 0x0F0F0F0Fu) | (((hv.x >> sub) & 0x01010101u) << 4));
    const int v1 = (int)(((qv.y >> sh) & 0x0F0F0F0Fu) | (((hv.y >> sub) & 0x01010101u) << 4));
    const int dot = __dp4a(v1, x1, __dp4a(v0, x0, 0));
    const int sx = __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
    const float2 dm = __half22float2(*(const __half2 *)b);
    return xd * (dm.x * (float)sc * (float)dot - dm.y * (float)mn * (float)sx);
}
template <> __device__ __forceinline__ float dotq8<T_Q6_K>(const uint8_t *row, uint32_t e, int x0, int x1, float xd) {
    const uint8_t *b = row + (e >> 8) * 210;
    const uint32_t i = e & 255, n = i >> 7, r = i & 127, qq = r >> 5, l0 = r & 31, is = l0 >> 4;
    const float d = h2f(b + 208) * (float)((const int8_t *)(b + 192))[8 * n + is + 2 * qq];
    /* Q6_K blocks are 210 bytes: only 2-byte alignment is guaranteed */
    const uint16_t *lp = (const uint16_t *)(b + 64 * n + l0 + (qq & 1) * 32), *hp = (const uint16_t *)(b + 128 + 32 * n + l0);
    const uint2 lv = make_uint2(lp[0] | ((uint32_t)lp[1] << 16), lp[2] | ((uint32_t)lp[3] << 16));
    const uint2 hv = make_uint2(hp[0] | ((uint32_t)hp[1] << 16), hp[2] | ((uint32_t)hp[3] << 16));
    const uint32_t sl = (qq >> 1) * 4, shh = 2 * qq;
    const int v0 = (int)__vsub4(((lv.x >> sl) & 0x0F0F0F0Fu) | (((hv.x >> shh) & 0x03030303u) << 4), 0x20202020u);
    const int v1 = (int)__vsub4(((lv.y >> sl) & 0x0F0F0F0Fu) | (((hv.y >> shh) & 0x03030303u) << 4), 0x20202020u);
    return xd * d * (float)__dp4a(v1, x1, __dp4a(v0, x0, 0));
}

template <int T, int WPR> __global__ void __launch_bounds__(256) k_mvq(dmat W, const float *__restrict__ x, float *__restrict__ y, uint32_t r0, uint32_t n) {
    __shared__ int2 xq[MVQ_MAXC / 8];
    __shared__ float xd[MVQ_MAXC / 32];
    __shared__ float part[8];
    const uint32_t tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (uint32_t e = tid * 8; e < W.ncols; e += 2048) {
        const float4 a = *(const float4 *)(x + e), c = *(const float4 *)(x + e + 4);
        float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(c.z), fabsf(c.w))));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const float d = m / 127.0f, id = m > 0.0f ? 127.0f / m : 0.0f;
        const int q0 = __float2int_rn(a.x * id), q1 = __float2int_rn(a.y * id), q2 = __float2int_rn(a.z * id), q3 = __float2int_rn(a.w * id);
        const int q4 = __float2int_rn(c.x * id), q5 = __float2int_rn(c.y * id), q6 = __float2int_rn(c.z * id), q7 = __float2int_rn(c.w * id);
        xq[e >> 3] = make_int2((int)((q0 & 255) | ((q1 & 255) << 8) | ((q2 & 255) << 16) | ((uint32_t)(q3 & 255) << 24)),
                               (int)((q4 & 255) | ((q5 & 255) << 8) | ((q6 & 255) << 16) | ((uint32_t)(q7 & 255) << 24)));
        if ((tid & 3) == 0) xd[e >> 5] = d;
    }
    __syncthreads();
    const uint32_t r = blockIdx.x * (8 / WPR) + w / WPR, slice = w % WPR;
    float acc = 0.0f;
    if (r < n) {
        const uint8_t *row = W.d + (uint64_t)(r0 + r) * W.rb;
#pragma unroll 4
        for (uint32_t base = slice * 256; base < W.ncols; base += 256 * WPR) {
            const uint32_t e = base + lane * 8;
            const int2 q = xq[e >> 3];
            acc += dotq8<T>(row, e, q.x, q.y, xd[e >> 5]);
        }
    }
    acc = warp_sum(acc);
    if (WPR == 1) { if (lane == 0 && r < n) y[r] = acc; return; }
    if (lane == 0) part[w] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && r < n) {
        float t = 0.0f;
        for (int k = 0; k < WPR; k++) t += part[w + k];
        y[r] = t;
    }
}

template <int T> static void mvq_t(cudaStream_t s, const dmat &W, const float *x, float *y, uint32_t r0, uint32_t n) {
    uint32_t wpr = 1;
    while (wpr < 8 && (uint64_t)n * wpr < 4096 && W.ncols / 256 >= 2 * wpr) wpr *= 2;
    const dim3 blk(256);
    switch (wpr) {
    case 1: k_mvq<T, 1><<<(n + 7) / 8, blk, 0, s>>>(W, x, y, r0, n); break;
    case 2: k_mvq<T, 2><<<(n + 3) / 4, blk, 0, s>>>(W, x, y, r0, n); break;
    case 4: k_mvq<T, 4><<<(n + 1) / 2, blk, 0, s>>>(W, x, y, r0, n); break;
    default: k_mvq<T, 8><<<n, blk, 0, s>>>(W, x, y, r0, n); break;
    }
}

/* ------------------------------------------------------------------ VRAM expert cache */
/* Cached routed experts are computed here while the CPU computes the others.
 * gate/up: IQ4_XS or Q4_K, down: Q4_K (unsloth's IQ4_XS files) or IQ4_XS (bartowski's). */
enum { T_Q4_K = 12, T_IQ4_XS = 23 };

/* 8 IQ4_NL table values for the 8 nibbles of q4: .x low nibbles, .y high nibbles */
__device__ __forceinline__ int2 iq4_lookup(uint32_t q4) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t0, t1, q4 >> sh), hi = __byte_perm(t2, t3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

/* Quantizes n values of x (or silu(x) * u when u != NULL) into int8 groups of 32 in shared memory. */
__device__ __forceinline__ void quant_x_smem(const float *__restrict__ x, const float *__restrict__ u, uint32_t n, int *xq, float *xd) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid * 8; e < n; e += blockDim.x * 8) {
        float v[8];
        const float4 a = *(const float4 *)(x + e), c = *(const float4 *)(x + e + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
        if (u) {
            const float4 p = *(const float4 *)(u + e), q = *(const float4 *)(u + e + 4);
            const float uu[8] = { p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w };
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = v[k] / (1.0f + __expf(-v[k])) * uu[k];
        }
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) m = fmaxf(m, fabsf(v[k]));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const float id = m > 0.0f ? 127.0f / m : 0.0f;
        int q[8];
#pragma unroll
        for (int k = 0; k < 8; k++) q[k] = __float2int_rn(v[k] * id) & 255;
        xq[e >> 2] = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
        xq[(e >> 2) + 1] = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
        if ((tid & 3) == 0) xd[e >> 5] = m / 127.0f;
    }
}

/* gate (z = 0) or up (z = 1) rows of the cached expert k: grid (F / 8, K, 2), x has 2048 (E) values. */
__global__ void __launch_bounds__(256) k_exp_gu(const uint8_t *gbase, const uint8_t *ubase, uint64_t slot_bytes, uint32_t rb,
                                                const int32_t *gslot, const float *__restrict__ x, uint32_t E, uint32_t F, float *gout, float *uout) {
    __shared__ int xq[4096 / 4];
    __shared__ float xd[4096 / 32];
    const uint32_t k = blockIdx.y;
    const int32_t slot = gslot[k];
    if (slot < 0) return;
    quant_x_smem(x, NULL, E, xq, xd);
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    const uint8_t *row = (blockIdx.z ? ubase : gbase) + (uint64_t)slot * slot_bytes + (uint64_t)r * rb;
    const uint32_t ib = lane >> 2, t = lane & 3;
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t base = 0; base < E; base += 256) {
        const uint8_t *b = row + (base >> 8) * 136;
        const float d = h2f(b);
        const uint16_t sh = *(const uint16_t *)(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const int2 v = iq4_lookup(*(const uint32_t *)(b + 8 + 16 * ib + 4 * t));
        const uint32_t e0 = base + 32 * ib + 4 * t;
        const int dot = __dp4a(v.x, xq[e0 >> 2], __dp4a(v.y, xq[(e0 + 16) >> 2], 0));
        acc += d * (float)(ls - 32) * xd[(base + 32 * ib) >> 5] * (float)dot;
    }
    acc = warp_sum(acc);
    if (lane == 0) (blockIdx.z ? uout : gout)[k * F + r] = acc;
}

/* Q4_K dot of one 256-aligned row with xq/xd (n values), one warp; lane covers 8 consecutive values per super-block. */
__device__ __forceinline__ float q4k_row_dot(const uint8_t *row, const int *xq, const float *xd, uint32_t n, uint32_t lane) {
    const uint32_t i = lane * 8, j = i >> 6, hi = (i & 63) >= 32, ll = i & 31, sub = 2 * j + hi;
    float acc = 0.0f;
    for (uint32_t base = 0; base < n; base += 256) {
        const uint8_t *b = row + (base >> 8) * 144;
        int sc, mn;
        scale_min_k4((int)sub, b + 4, sc, mn);
        const uint2 qv = *(const uint2 *)(b + 16 + 32 * j + ll);
        const uint32_t s4 = hi ? 4 : 0;
        const int v0 = (int)((qv.x >> s4) & 0x0F0F0F0Fu), v1 = (int)((qv.y >> s4) & 0x0F0F0F0Fu);
        const uint32_t e = base + i;
        const int x0 = xq[e >> 2], x1 = xq[(e >> 2) + 1];
        const int dot = __dp4a(v1, x1, __dp4a(v0, x0, 0));
        const int sx = __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
        const float2 dm = __half22float2(*(const __half2 *)b);
        acc += xd[e >> 5] * (dm.x * (float)sc * (float)dot - dm.y * (float)mn * (float)sx);
    }
    return warp_sum(acc);
}

/* IQ4_XS dot of one 256-aligned row with xq/xd (n values), one warp: lane covers 4 low and 4 high nibbles of a 32-block. */
__device__ __forceinline__ float iq4xs_row_dot(const uint8_t *row, const int *xq, const float *xd, uint32_t n, uint32_t lane) {
    const uint32_t ib = lane >> 2, t = lane & 3;
    float acc = 0.0f;
    for (uint32_t base = 0; base < n; base += 256) {
        const uint8_t *b = row + (base >> 8) * 136;
        const float d = h2f(b);
        const uint16_t sh = *(const uint16_t *)(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const int2 v = iq4_lookup(*(const uint32_t *)(b + 8 + 16 * ib + 4 * t));
        const uint32_t e0 = base + 32 * ib + 4 * t;
        const int dot = __dp4a(v.x, xq[e0 >> 2], __dp4a(v.y, xq[(e0 + 16) >> 2], 0));
        acc += d * (float)(ls - 32) * xd[(base + 32 * ib) >> 5] * (float)dot;
    }
    return warp_sum(acc);
}

/* As k_exp_gu, for gate/up in Q4_K (antirez's Q4_K-Routed files). */
__global__ void __launch_bounds__(256) k_exp_gu_q4k(const uint8_t *gbase, const uint8_t *ubase, uint64_t slot_bytes, uint32_t rb,
                                                    const int32_t *gslot, const float *__restrict__ x, uint32_t E, uint32_t F, float *gout, float *uout) {
    __shared__ int xq[4096 / 4];
    __shared__ float xd[4096 / 32];
    const uint32_t k = blockIdx.y;
    const int32_t slot = gslot[k];
    if (slot < 0) return;
    quant_x_smem(x, NULL, E, xq, xd);
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    const uint8_t *row = (blockIdx.z ? ubase : gbase) + (uint64_t)slot * slot_bytes + (uint64_t)r * rb;
    const float acc = q4k_row_dot(row, xq, xd, E, lane);
    if (lane == 0) (blockIdx.z ? uout : gout)[k * F + r] = acc;
}

/* down rows of the cached expert k from h = silu(g) * u: grid (E / 8, K), y[k][r] = w[k] * (W_down h)[r]. */
__global__ void __launch_bounds__(256) k_exp_down(const uint8_t *dbase, uint64_t slot_bytes, uint32_t rb, const int32_t *gslot,
                                                  const float *gin, const float *uin, const float *wts, uint32_t E, uint32_t F, float *y, int dn_iq4) {
    __shared__ int xq[2048 / 4];
    __shared__ float xd[2048 / 32];
    const uint32_t k = blockIdx.y;
    const int32_t slot = gslot[k];
    if (slot < 0) return;
    quant_x_smem(gin + k * F, uin + k * F, F, xq, xd);
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    const uint8_t *row = dbase + (uint64_t)slot * slot_bytes + (uint64_t)r * rb;
    const float acc = dn_iq4 ? iq4xs_row_dot(row, xq, xd, F, lane) : q4k_row_dot(row, xq, xd, F, lane);
    if (lane == 0) y[k * E + r] = wts[k] * acc;
}

static int g_mv_float = -1;   /* Q4E_MV_FLOAT=1: exact float path for the k-quants (validation) */

/* Dequantize one row into out (n = ncols). */
template <int T> __global__ void k_row(dmat W, const int32_t *rowp, float *out) {
    const uint32_t e = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (e >= W.ncols) return;
    float v[8];
    deq8<T>(W.d + (uint64_t)(*rowp) * W.rb, e, v);
    for (int t = 0; t < 8; t++) out[e + t] = v[t];
}

static bool use_mvq(const dmat &W) {
    if (g_mv_float < 0) g_mv_float = getenv("Q4E_MV_FLOAT") && atoi(getenv("Q4E_MV_FLOAT"));
    return !g_mv_float && W.ncols <= MVQ_MAXC;
}
static void mv(cudaStream_t s, const dmat &W, const float *x, float *y, uint32_t r0 = 0, uint32_t n = 0) {
    if (!n) n = W.nrows - r0;
    switch (W.type) {
    case T_F32: mv_t<T_F32>(s, W, x, y, r0, n); break;
    case T_F16: mv_t<T_F16>(s, W, x, y, r0, n); break;
    case T_BF16: mv_t<T_BF16>(s, W, x, y, r0, n); break;
    case T_Q8_0: mv_t<T_Q8_0>(s, W, x, y, r0, n); break;
    case T_Q5_K: if (use_mvq(W)) mvq_t<T_Q5_K>(s, W, x, y, r0, n); else mv_t<T_Q5_K>(s, W, x, y, r0, n); break;
    case T_Q6_K: if (use_mvq(W)) mvq_t<T_Q6_K>(s, W, x, y, r0, n); else mv_t<T_Q6_K>(s, W, x, y, r0, n); break;
    default: fprintf(stderr, "q4e cuda: no matvec for type %u\n", W.type); exit(1);
    }
}


/* ------------------------------------------------------------------ batched matvec (NB vectors) */
/* y[b][r] = W.row(r0 + r) . x[b] for b < NB: the weights are read once for all vectors. */
struct bptr { const float *x[8]; float *y[8]; };
template <int T, int WPR, int NB> __global__ void __launch_bounds__(256) k_mvB(dmat W, bptr P, uint32_t r0, uint32_t n) {
    __shared__ float part[NB][8];
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (8 / WPR) + w / WPR, slice = w % WPR;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    if (r < n) {
        const uint8_t *row = W.d + (uint64_t)(r0 + r) * W.rb;
        for (uint32_t base = slice * 256; base < W.ncols; base += 256 * WPR) {
            const uint32_t e = base + lane * 8;
            float v[8];
            deq8<T>(row, e, v);
#pragma unroll
            for (int b = 0; b < NB; b++) {
                const float4 a = *(const float4 *)(P.x[b] + e), c = *(const float4 *)(P.x[b] + e + 4);
                acc[b] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = warp_sum(acc[b]);
    if (WPR == 1) {
        if (lane == 0 && r < n)
#pragma unroll
            for (int b = 0; b < NB; b++) P.y[b][r] = acc[b];
        return;
    }
    if (lane == 0)
#pragma unroll
        for (int b = 0; b < NB; b++) part[b][w] = acc[b];
    __syncthreads();
    if (slice == 0 && lane == 0 && r < n)
        for (int b = 0; b < NB; b++) {
            float t = 0.0f;
            for (int k = 0; k < WPR; k++) t += part[b][w + k];
            P.y[b][r] = t;
        }
}

/* k-quant weights of one lane decoded once: result = xd * (a * dot(v, xq) - m * sum(xq)) */
struct kq8 { int v0, v1; float a, m; };
template <int T> __device__ __forceinline__ kq8 deckq(const uint8_t *row, uint32_t e) { kq8 k = {}; return k; }  /* unused: only K-quants take the int8 path */
template <> __device__ __forceinline__ kq8 deckq<T_Q5_K>(const uint8_t *row, uint32_t e) {
    const uint8_t *b = row + (e >> 8) * 176;
    const uint32_t i = e & 255, j = i >> 6, l0 = i & 63, hi = l0 >= 32, ll = l0 & 31, sub = 2 * j + hi;
    int sc, mn;
    scale_min_k4((int)sub, b + 4, sc, mn);
    const uint2 qv = *(const uint2 *)(b + 48 + 32 * j + ll);
    const uint2 hv = *(const uint2 *)(b + 16 + ll);
    const uint32_t sh = hi ? 4 : 0;
    const float2 dm = __half22float2(*(const __half2 *)b);
    kq8 k;
    k.v0 = (int)(((qv.x >> sh) & 0x0F0F0F0Fu) | (((hv.x >> sub) & 0x01010101u) << 4));
    k.v1 = (int)(((qv.y >> sh) & 0x0F0F0F0Fu) | (((hv.y >> sub) & 0x01010101u) << 4));
    k.a = dm.x * (float)sc; k.m = dm.y * (float)mn;
    return k;
}
template <> __device__ __forceinline__ kq8 deckq<T_Q6_K>(const uint8_t *row, uint32_t e) {
    const uint8_t *b = row + (e >> 8) * 210;
    const uint32_t i = e & 255, n = i >> 7, r = i & 127, qq = r >> 5, l0 = r & 31, is = l0 >> 4;
    const uint16_t *lp = (const uint16_t *)(b + 64 * n + l0 + (qq & 1) * 32), *hp = (const uint16_t *)(b + 128 + 32 * n + l0);
    const uint32_t lx = lp[0] | ((uint32_t)lp[1] << 16), ly = lp[2] | ((uint32_t)lp[3] << 16);
    const uint32_t hx = hp[0] | ((uint32_t)hp[1] << 16), hy = hp[2] | ((uint32_t)hp[3] << 16);
    const uint32_t sl = (qq >> 1) * 4, shh = 2 * qq;
    kq8 k;
    k.v0 = (int)__vsub4(((lx >> sl) & 0x0F0F0F0Fu) | (((hx >> shh) & 0x03030303u) << 4), 0x20202020u);
    k.v1 = (int)__vsub4(((ly >> sl) & 0x0F0F0F0Fu) | (((hy >> shh) & 0x03030303u) << 4), 0x20202020u);
    k.a = h2f(b + 208) * (float)((const int8_t *)(b + 192))[8 * n + is + 2 * qq];
    k.m = 0.0f;
    return k;
}

#define MVQB_SMEM 16384   /* NB * ncols bytes of int8 x */
template <int T, int WPR, int NB> __global__ void __launch_bounds__(256) k_mvqB(dmat W, bptr P, uint32_t r0, uint32_t n) {
    __shared__ int xq[MVQB_SMEM / 4];
    __shared__ float xd[MVQB_SMEM / 32];
    __shared__ float part[NB][8];
    const uint32_t C = W.ncols;
    for (uint32_t b = 0; b < NB; b++) quant_x_smem(P.x[b], NULL, C, xq + b * (C / 4), xd + b * (C / 32));
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t r = blockIdx.x * (8 / WPR) + w / WPR, slice = w % WPR;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0.0f;
    if (r < n) {
        const uint8_t *row = W.d + (uint64_t)(r0 + r) * W.rb;
        for (uint32_t base = slice * 256; base < C; base += 256 * WPR) {
            const uint32_t e = base + lane * 8;
            const kq8 k = deckq<T>(row, e);
#pragma unroll
            for (int b = 0; b < NB; b++) {
                const int x0 = xq[b * (C / 4) + (e >> 2)], x1 = xq[b * (C / 4) + (e >> 2) + 1];
                const int dot = __dp4a(k.v1, x1, __dp4a(k.v0, x0, 0));
                const int sx = T == T_Q6_K ? 0 : __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
                if (T == T_Q6_K) acc[b] += xd[b * (C / 32) + (e >> 5)] * k.a * (float)dot;   /* same rounding as dotq8 */
                else acc[b] += xd[b * (C / 32) + (e >> 5)] * (k.a * (float)dot - k.m * (float)sx);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = warp_sum(acc[b]);
    if (WPR == 1) {
        if (lane == 0 && r < n)
#pragma unroll
            for (int b = 0; b < NB; b++) P.y[b][r] = acc[b];
        return;
    }
    if (lane == 0)
#pragma unroll
        for (int b = 0; b < NB; b++) part[b][w] = acc[b];
    __syncthreads();
    if (slice == 0 && lane == 0 && r < n)
        for (int b = 0; b < NB; b++) {
            float t = 0.0f;
            for (int k = 0; k < WPR; k++) t += part[b][w + k];
            P.y[b][r] = t;
        }
}

template <int T, int NB> static void mvB_t(cudaStream_t s, const dmat &W, const bptr &P, uint32_t n, bool q) {
    uint32_t wpr = 1;
    while (wpr < 8 && (uint64_t)n * wpr < 4096 && W.ncols / 256 >= 2 * wpr) wpr *= 2;
#define MVB_L(WP, GRID) do { if (q) k_mvqB<T, WP, NB><<<GRID, 256, 0, s>>>(W, P, 0, n); \
                             else k_mvB<T, WP, NB><<<GRID, 256, 0, s>>>(W, P, 0, n); } while (0)
    switch (wpr) {
    case 1: MVB_L(1, (n + 7) / 8); break;
    case 2: MVB_L(2, (n + 3) / 4); break;
    case 4: MVB_L(4, (n + 1) / 2); break;
    default: MVB_L(8, n); break;
    }
#undef MVB_L
}

/* nb matvecs sharing W (nb <= 8): y[b] = W x[b]. */
static void mv_b(cudaStream_t s, const dmat &W, const float *const *x, float *const *y, uint32_t nb) {
    const uint32_t n = W.nrows;
    if (nb == 1) { mv(s, W, x[0], y[0]); return; }
    static int loop = -1;
    if (loop < 0) loop = getenv("Q4E_MVB_LOOP") && *getenv("Q4E_MVB_LOOP") == '1';
    if (loop) { for (uint32_t b = 0; b < nb; b++) mv(s, W, x[b], y[b]); return; }
    const bool kq = (W.type == T_Q5_K || W.type == T_Q6_K);
    const bool fits = kq ? (use_mvq(W) && W.ncols * 8 <= MVQB_SMEM) : true;
    if (nb > 8 || (nb != 2 && nb != 8 && !(nb == 3 || nb == 4)) || !fits) { for (uint32_t b = 0; b < nb; b++) mv(s, W, x[b], y[b]); return; }
    /* 3 rows run as 4: the extra one repeats row 0 (same input, same result written twice) */
    bptr P;
    for (uint32_t b = 0; b < 8; b++) { P.x[b] = x[b < nb ? b : 0]; P.y[b] = y[b < nb ? b : 0]; }
#define MVB_T(TT, Q) do { if (nb == 2) mvB_t<TT, 2>(s, W, P, n, Q); else if (nb <= 4) mvB_t<TT, 4>(s, W, P, n, Q); \
                             else mvB_t<TT, 8>(s, W, P, n, Q); } while (0)
    switch (W.type) {
    case T_F32: MVB_T(T_F32, false); break;
    case T_F16: MVB_T(T_F16, false); break;
    case T_BF16: MVB_T(T_BF16, false); break;
    case T_Q8_0: MVB_T(T_Q8_0, false); break;
    case T_Q5_K: MVB_T(T_Q5_K, true); break;
    case T_Q6_K: MVB_T(T_Q6_K, true); break;
    default: for (uint32_t b = 0; b < nb; b++) mv(s, W, x[b], y[b]); break;
    }
#undef MVB_T
}

/* ------------------------------------------------------------------ small kernels */

struct dtok { int32_t token, pos, seq, pad; };

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

template <int NT> __device__ __forceinline__ float block_sum(float v, float *sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = (threadIdx.x < NT / 32) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}
template <int NT> __device__ __forceinline__ float block_max(float v, float *sh) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = (threadIdx.x < NT / 32) ? sh[threadIdx.x] : -INFINITY;
    if (w == 0) v = warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}

/* Start of token: copy host inputs, take the sampled token if asked, bump the sequence. */
__global__ void k_begin(const q4e_tok_in *in, const int32_t *sampled, dtok *t) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        t->token = in->use_sampled ? *sampled : in->token;
        t->pos = in->pos;
        t->seq = t->seq + 1;
    }
}

/* Waits for the host to post the n-gram embedding of this token, then copies it. */
__global__ void k_wait_ple(const q4e_tok_in *in, const dtok *t, float *ple_emb, uint32_t E, int32_t *err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        ok = 1;
        while (((volatile q4e_tok_in *)in)->ple_seq != t->seq)
            if (clock64() - t0 > 6000000000LL) { ok = 0; *err = 2; break; }
        __threadfence_system();
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) ple_emb[i] = ok ? ((volatile q4e_tok_in *)in)->ple_emb[i] : 0.0f;
}

/* R[s] = embedding row for every stream. */
template <int T> __global__ void k_embed(dmat W, const dtok *t, float *R, uint32_t E, uint32_t hc) {
    const uint32_t e = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (e >= E) return;
    float v[8];
    deq8<T>(W.d + (uint64_t)t->token * W.rb, e, v);
    for (uint32_t s = 0; s < hc; s++)
        for (int k = 0; k < 8; k++) R[s * E + e + k] = v[k];
}

/* out = rms(x) * g per group of n (blockIdx = group), g may be NULL. */
__global__ void k_grms(const float *x, const float *g, float *out, uint32_t n, float eps) {
    __shared__ float sh[32];
    const float *xg = x + (uint64_t)blockIdx.x * n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        out[(uint64_t)blockIdx.x * n + i] = xg[i] * sc * (g ? g[(uint64_t)blockIdx.x * n + i] : 1.0f);
}

__global__ void k_silu_scale(float *x, uint32_t n, float scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu(x[i] * scale);
}

/* mixed[d] = mean_s sigmoid(gate[s,d]) * xn[s,d]; inj[s] = 2 sigmoid(lo[rank+s]/hc). */
__global__ void k_hc_mixed(const float *gate, const float *xn, const float *lo, float *mixed, float *inj, uint32_t E, uint32_t hc, uint32_t rank) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < E) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; s++) acc += sigm(gate[s * E + d]) * xn[s * E + d];
        mixed[d] = acc / hc;
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < hc) inj[threadIdx.x] = 2.0f * sigm(lo[rank + threadIdx.x] / hc);
}

__global__ void k_hc_combine(float *R, const float *out, const float *inj, uint32_t E, uint32_t hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E * hc) R[i] += inj[i / E] * out[i % E];
}

/* ---- Gated DeltaNet ---- */

/* Causal conv (kernel K=4) over [hist(3) | x] with silu; shifts the history. */
__global__ void k_lin_conv(const float *qkv, float *hist, const float *cw, float *out, uint32_t C, uint32_t K) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float acc = cw[ch * K + K - 1] * qkv[ch];
    for (uint32_t k = 0; k + 1 < K; k++) acc += cw[ch * K + k] * hist[k * C + ch];
    out[ch] = silu(acc);
    for (uint32_t k = 0; k + 2 < K; k++) hist[k * C + ch] = hist[(k + 1) * C + ch];
    hist[(K - 2) * C + ch] = qkv[ch];
}

/* l2-normalize q and k heads (blocks 0..Hk-1 = q, Hk..2Hk-1 = k); q also scaled by 1/sqrt(D). */
__global__ void k_lin_qknorm(float *qk, uint32_t D, uint32_t Hk) {
    __shared__ float sh[32];
    float *v = qk + (uint64_t)blockIdx.x * D;
    const float x = threadIdx.x < D ? v[threadIdx.x] : 0.0f;
    const float ss = block_sum<128>(x * x, sh);
    float sc = rsqrtf(ss + 1e-6f);
    if (blockIdx.x < Hk) sc *= rsqrtf((float)D);
    if (threadIdx.x < D) v[threadIdx.x] = x * sc;
}

/* One block per value head j, one thread per dv; the state column S[:, dv] lives in registers. */
template <int D> __global__ void __launch_bounds__(D) k_delta(float *state, const float *q, const float *k, const float *v,
                                                          const float *beta_alpha, const float *A, const float *dt,
                                                          const float *z, const float *nw, float *o, uint32_t Hk, uint32_t Hv, float eps) {
    __shared__ float qs[D], ks[D], sh[32];
    const uint32_t j = blockIdx.x, dv = threadIdx.x, kh = j % Hk;
    qs[dv] = q[kh * D + dv];
    ks[dv] = k[kh * D + dv];
    const float g = expf(A[j] * softplus(beta_alpha[Hv + j] + dt[j]));
    const float beta = sigm(beta_alpha[j]);
    float *S = state + (uint64_t)j * D * D;
    float s[D];
    __syncthreads();
    float kv = 0.0f;
#pragma unroll
    for (int dk = 0; dk < D; dk++) { s[dk] = S[dk * D + dv] * g; kv += s[dk] * ks[dk]; }
    const float delta = (v[j * D + dv] - kv) * beta;
    float acc = 0.0f;
#pragma unroll
    for (int dk = 0; dk < D; dk++) { s[dk] += ks[dk] * delta; acc += s[dk] * qs[dk]; S[dk * D + dv] = s[dk]; }
    const float ss = block_sum<D>(acc * acc, sh);
    const float sc = rsqrtf(ss / D + eps);
    o[j * D + dv] = acc * sc * nw[dv] * sigm(z[j * D + dv]);
}

/* ---- QSA attention ---- */

__device__ __forceinline__ void rope_pair(float *x, uint32_t half, const float *freq, int pos) {
    /* threads 0..half-1 rotate pairs (i, i+half); caller syncs */
    const uint32_t i = threadIdx.x;
    if (i < half) {
        double sn, cs;
        sincos((double)pos * (double)freq[i], &sn, &cs);
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * (float)cs - x1 * (float)sn;
        x[i + half] = x0 * (float)sn + x1 * (float)cs;
    }
}

/* Blocks 0..H-1: q heads (rms, rope) and gates; blocks H..H+Hkv-1: k heads into the cache, v copy. */
__global__ void k_attn_prep(const float *qg, const float *kraw, const float *vraw, const float *qn, const float *kn,
                            const float *freq, const dtok *t, float *q, float *gate, __half *kc, __half *vc,
                            uint32_t H, uint32_t Hkv, uint32_t D, uint32_t half, float eps) {
    __shared__ float buf[512], sh[32];
    const uint32_t b = blockIdx.x, i = threadIdx.x;
    const int pos = t->pos;
    const float *src = b < H ? qg + (uint64_t)b * 2 * D : kraw + (uint64_t)(b - H) * D;
    const float x = src[i];
    const float ss = block_sum<256>(x * x, sh);
    buf[i] = x * rsqrtf(ss / D + eps) * (b < H ? qn[i] : kn[i]);
    __syncthreads();
    rope_pair(buf, half, freq, pos);
    __syncthreads();
    if (b < H) {
        q[b * D + i] = buf[i];
        gate[b * D + i] = qg[(uint64_t)b * 2 * D + D + i];
    } else {
        const uint32_t h = b - H;
        kc[((uint64_t)pos * Hkv + h) * D + i] = __float2half(buf[i]);
        vc[((uint64_t)pos * Hkv + h) * D + i] = __float2half(vraw[h * D + i]);
    }
}

/* Indexer: blocks 0..Hi-1 normalize and rope the query heads; block Hi stores the raw key and,
 * when a block of `ratio` tokens completes, its pooled, normalized, roped key. */
__global__ void k_idx_prep(float *qi, const float *kraw, const float *qn, const float *kn, const float *freq,
                           const dtok *t, float *ik, float *bk, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t half, float eps) {
    __shared__ float buf[256], sh[32];
    const uint32_t b = blockIdx.x, i = threadIdx.x;
    const int pos = t->pos;
    if (b < Hi) {
        const float x = qi[b * Di + i];
        const float ss = block_sum<128>(x * x, sh);
        buf[i] = x * rsqrtf(ss / Di + eps) * qn[i];
        __syncthreads();
        rope_pair(buf, half, freq, pos);
        __syncthreads();
        qi[b * Di + i] = buf[i];
        return;
    }
    ik[(uint64_t)(pos % ratio) * Di + i] = kraw[i];
    if ((uint32_t)(pos + 1) % ratio) return;
    const uint32_t blk = (uint32_t)pos / ratio;
    float acc = 0.0f;
    for (uint32_t r = 0; r < ratio; r++) acc += r + 1 == ratio ? kraw[i] : ik[(uint64_t)r * Di + i];
    acc /= ratio;
    const float ss = block_sum<128>(acc * acc, sh);
    buf[i] = acc * rsqrtf(ss / Di + eps) * kn[i];
    __syncthreads();
    rope_pair(buf, half, freq, (int)(blk * ratio));
    __syncthreads();
    bk[(uint64_t)blk * Di + i] = buf[i];
}

/* score[b] = sum_h relu(q_h . key_b); one warp per block. Only when n_blocks > k_blocks. */
__global__ void k_idx_score(const float *qi, const float *bk, const dtok *t, float *score, uint32_t Hi, uint32_t ratio, uint32_t k_blocks) {
    const uint32_t nb = (uint32_t)(t->pos + 1) / ratio;
    if (nb <= k_blocks) return;
    const uint32_t w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= nb) return;
    const float4 kv = *(const float4 *)(bk + (uint64_t)w * 128 + lane * 4);
    float sum = 0.0f;
    for (uint32_t h = 0; h < Hi; h++) {
        const float4 qv = *(const float4 *)(qi + h * 128 + lane * 4);
        const float d = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
        if (d > 0.0f) sum += d;
    }
    if (lane == 0) score[w] = sum;
}

__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Selected token list: everything when n_blocks <= k_blocks, else the top k_blocks blocks by
 * (score desc, index asc) in index order, then the incomplete tail. One block of 1024 threads. */
__global__ void __launch_bounds__(1024) k_select(const float *score, const dtok *t, int32_t *sel, int32_t *n_sel, uint32_t ratio, uint32_t k_blocks) {
    __shared__ uint32_t cnt_sh[32];
    __shared__ uint32_t scan[1024];
    const uint32_t n_vis = (uint32_t)t->pos + 1, nb = n_vis / ratio, tid = threadIdx.x;
    if (nb <= k_blocks) {
        for (uint32_t i = tid; i < n_vis; i += 1024) sel[i] = (int32_t)i;
        if (tid == 0) *n_sel = (int32_t)n_vis;
        return;
    }
    /* radix select of the k-th largest key */
    uint32_t prefix = 0, want = k_blocks;
    for (int bit = 31; bit >= 0; bit--) {
        const uint32_t mask_hi = bit == 31 ? 0u : (0xFFFFFFFFu << (bit + 1));
        uint32_t c = 0;
        for (uint32_t b = tid; b < nb; b += 1024) {
            const uint32_t k = fkey(score[b]);
            if ((k & mask_hi) == prefix && (k >> bit) & 1u) c++;
        }
        c = (uint32_t)block_sum<1024>((float)c, (float *)cnt_sh);
        if (c >= want) prefix |= 1u << bit;
        else want -= c;
    }
    const uint32_t thr = prefix;          /* key of the k-th largest */
    const uint32_t need_eq = want;        /* how many equal to thr to take, lowest index first */
    /* contiguous chunk per thread, so order is kept */
    const uint32_t per = (nb + 1023) / 1024, b0 = tid * per, b1 = min(nb, b0 + per);
    uint32_t eq = 0;
    for (uint32_t b = b0; b < b1; b++) eq += fkey(score[b]) == thr;
    scan[tid] = eq;
    __syncthreads();
    for (uint32_t o = 1; o < 1024; o <<= 1) { const uint32_t v = tid >= o ? scan[tid - o] : 0; __syncthreads(); scan[tid] += v; __syncthreads(); }
    const uint32_t eq_prefix = scan[tid] - eq;   /* equal keys in earlier chunks */
    __syncthreads();
    uint32_t take = 0, eqb = eq_prefix;
    for (uint32_t b = b0; b < b1; b++) {
        const uint32_t k = fkey(score[b]);
        take += k > thr || (k == thr && eqb++ < need_eq);
    }
    scan[tid] = take;
    __syncthreads();
    for (uint32_t o = 1; o < 1024; o <<= 1) { const uint32_t v = tid >= o ? scan[tid - o] : 0; __syncthreads(); scan[tid] += v; __syncthreads(); }
    uint32_t out = (scan[tid] - take) * ratio;
    eqb = eq_prefix;
    for (uint32_t b = b0; b < b1; b++) {
        const uint32_t k = fkey(score[b]);
        if (k > thr || (k == thr && eqb++ < need_eq))
            for (uint32_t r = 0; r < ratio; r++) sel[out++] = (int32_t)(b * ratio + r);
    }
    if (tid == 1023) {
        uint32_t o = scan[1023] * ratio;
        for (uint32_t tk = nb * ratio; tk < n_vis; tk++) sel[o++] = (int32_t)tk;
        *n_sel = (int32_t)o;
    }
}

#define ATT_MAX 2304
#define ATT_SPLIT 4               /* blocks per head (gridDim.y), each on its share of the selected tokens */
#define ATT_HMAX 64
__device__ float g_attn_part[ATT_HMAX * ATT_SPLIT * 258];
__device__ unsigned g_attn_cnt[ATT_HMAX];
/* Block (h, c): 256 threads = D, the c-th share of head h's selected tokens: scores one warp per token, then the
 * weighted sum of V with each warp on its own tokens (16-byte loads of 8 dimensions per lane). The share's
 * max, sum and unnormalized output go to g_attn_part; the last block of the head to finish merges them
 * (flash-decoding). */
__global__ void __launch_bounds__(256) k_attn(const float *q, const float *gate, const __half *kc, const __half *vc,
                                              const int32_t *sel, const int32_t *n_sel_p, float *o, uint32_t H, uint32_t Hkv, uint32_t D) {
    __shared__ float p[ATT_MAX / ATT_SPLIT + 32], sh[32], qsh[256], red[8][256];
    __shared__ bool last;
    const uint32_t h = blockIdx.x, kvh = h / (H / Hkv), tid = threadIdx.x, lane = tid & 31, w = tid >> 5, S = gridDim.y;
    const int n_sel = *n_sel_p, len = (n_sel + (int)S - 1) / (int)S, b0 = (int)blockIdx.y * len;
    const int n = max(0, min(len, n_sel - b0));
    const float scale = rsqrtf((float)D);
    qsh[tid] = q[h * D + tid];
    __syncthreads();
    for (int i = w; i < n; i += 8) {
        const uint4 raw = *(const uint4 *)(kc + ((uint64_t)sel[b0 + i] * Hkv + kvh) * D + lane * 8);
        const __half2 *kt = (const __half2 *)&raw;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) { const float2 f = __half22float2(kt[k]); acc += qsh[lane * 8 + 2 * k] * f.x + qsh[lane * 8 + 2 * k + 1] * f.y; }
        acc = warp_sum(acc);
        if (lane == 0) p[i] = acc * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = tid; i < n; i += 256) mx = fmaxf(mx, p[i]);
    mx = block_max<256>(mx, sh);
    float sum = 0.0f;
    for (int i = tid; i < n; i += 256) { const float e = expf(p[i] - mx); p[i] = e; sum += e; }
    sum = block_sum<256>(sum, sh);
    float a8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int i = w; i < n; i += 8) {
        const float pi = p[i];
        const uint4 raw = *(const uint4 *)(vc + ((uint64_t)sel[b0 + i] * Hkv + kvh) * D + lane * 8);
        const __half2 *vt = (const __half2 *)&raw;
#pragma unroll
        for (int k = 0; k < 4; k++) { const float2 f = __half22float2(vt[k]); a8[2 * k] += pi * f.x; a8[2 * k + 1] += pi * f.y; }
    }
#pragma unroll
    for (int k = 0; k < 8; k++) red[w][lane * 8 + k] = a8[k];
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) acc += red[k][tid];
    if (S == 1) { o[h * D + tid] = sum > 0.0f ? acc / sum * sigm(gate[h * D + tid]) : 0.0f; return; }
    float *part = g_attn_part + ((size_t)h * S + blockIdx.y) * 258;
    part[tid] = acc;
    if (tid == 0) { part[256] = mx; part[257] = sum; }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&g_attn_cnt[h], 1u) == S - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float *ph = g_attn_part + (size_t)h * S * 258;
    float M = -INFINITY;
    for (uint32_t c = 0; c < S; c++) M = fmaxf(M, ((volatile const float *)ph)[c * 258 + 256]);
    float tot = 0.0f, out = 0.0f;
    for (uint32_t c = 0; c < S; c++) {
        const volatile float *pc = ph + c * 258;
        const float sc = pc[257];
        if (sc <= 0.0f) continue;
        const float f = expf(pc[256] - M);
        tot += sc * f;
        out += pc[tid] * f;
    }
    o[h * D + tid] = tot > 0.0f ? out / tot * sigm(gate[h * D + tid]) : 0.0f;
    if (tid == 0) g_attn_cnt[h] = 0;
}

/* ---- MoE (router + shared expert) ---- */

/* softmax over NE logits, top-K by (prob desc, index asc), weights renormalized. One warp. */
/* lut (NULL: no cache): expert -> VRAM slot or -1 for this layer. Cached experts reach the CPU as -(id + 1). */
__global__ void k_route(const float *logits, uint32_t NE, uint32_t K, int32_t *ids, float *w, q4e_xchg *xc, const dtok *t,
                        const int32_t *lut, int32_t *gslot) {
    __shared__ float pr[512];
    __shared__ int32_t sel[16];
    const uint32_t lane = threadIdx.x;
    float mx = -INFINITY;
    for (uint32_t e = lane; e < NE; e += 32) mx = fmaxf(mx, logits[e]);
    mx = warp_max(mx);
    float s = 0.0f;
    for (uint32_t e = lane; e < NE; e += 32) { pr[e] = expf(logits[e] - mx); s += pr[e]; }
    s = warp_sum(s);
    __syncwarp();
    float wsum = 0.0f;
    for (uint32_t i = 0; i < K; i++) {
        float best = -1.0f; int32_t bi = 0x7fffffff;
        for (uint32_t e = lane; e < NE; e += 32) {
            const float v = pr[e];
            if (v > best || (v == best && (int32_t)e < bi)) { best = v; bi = (int32_t)e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (lane == 0) { sel[i] = bi; pr[bi] = -2.0f; }
        wsum += best / s;
        __syncwarp();
    }
    if (lane < K) {
        /* recompute exact probabilities of the chosen experts */
        const float pi = expf(logits[sel[lane]] - mx) / s;
        const int32_t slot = lut ? lut[sel[lane]] : -1;
        ids[lane] = sel[lane];
        w[lane] = pi / wsum;
        if (gslot) gslot[lane] = slot;
        if (xc) { xc->ids[lane] = slot >= 0 ? -(sel[lane] + 1) : sel[lane]; xc->w[lane] = pi / wsum; }
    }
}

__global__ void k_silu_mul(const float *g, const float *u, float *h, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}

/* blk = routed + sigmoid(sg) * ys */
__global__ void k_moe_finish(const float *routed, const float *ys, const float *sg, float *blk, uint32_t E) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E) blk[i] = routed[i] + sigm(*sg) * ys[i];
}

/* Graph mode: publish x (and ids/w written by k_route) for the CPU. */
__global__ void k_publish(const float *x, q4e_xchg *xc, const dtok *t, uint32_t E) {
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) xc->x[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence_system(); xc->req_seq = t->seq; }
}

/* Graph mode: spin until the CPU has answered, then routed = y (CPU experts) + the cached experts' outputs. */
__global__ void k_wait(q4e_xchg *xc, const dtok *t, float *routed, uint32_t E, int32_t *err, const int32_t *gslot, const float *yexp, uint32_t K) {
    __shared__ int ok;
    __shared__ int any[16];
    if (threadIdx.x == 0) {
        const int32_t want = t->seq;
        const long long t0 = clock64();
        ok = 1;
        while (xc->done_seq != want) {
            if (clock64() - t0 > 6000000000LL) { ok = 0; *err = 1; break; }   /* ~3 s at 2 GHz */
        }
        __threadfence_system();
    }
    if (threadIdx.x < K) any[threadIdx.x] = gslot ? gslot[threadIdx.x] >= 0 : 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x * 4; i < E; i += blockDim.x * 4) {
        float4 v = ok ? __ldcv((const float4 *)(xc->y + i)) : make_float4(0.f, 0.f, 0.f, 0.f);
        for (uint32_t k = 0; k < K; k++)
            if (any[k]) { const float4 a = *(const float4 *)(yexp + k * E + i); v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w; }
        *(float4 *)(routed + i) = v;
    }
}

/* ---- PLE ---- */

__global__ void k_ple_gate(const float *keyn, const float *query, const float *value, float *gated, uint32_t E) {
    __shared__ float sh[32];
    const uint32_t s = blockIdx.x;
    float d = 0.0f;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) d += keyn[s * E + i] * query[s * E + i];
    d = block_sum<256>(d, sh);
    float g = d / sqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    g = sigm(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) gated[s * E + i] = g * value[i];
}

/* R += gated + silu(conv over the dilated history); hist holds (K-1)*ng rows, oldest first. */
__global__ void k_ple_conv(float *R, const float *gated, const float *normed, float *hist, const float *cw, uint32_t C, uint32_t K, uint32_t ng) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const uint32_t rows = (K - 1) * ng;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t back = (K - 1 - k) * ng;
        acc += cw[ch * K + k] * (back == 0 ? normed[ch] : hist[(uint64_t)(rows - back) * C + ch]);
    }
    R[ch] += gated[ch] + silu(acc);
    for (uint32_t r = 0; r + 1 < rows; r++) hist[(uint64_t)r * C + ch] = hist[(uint64_t)(r + 1) * C + ch];
    hist[(uint64_t)(rows - 1) * C + ch] = normed[ch];
}

/* ---- output head and sampling ---- */

/* Sampling over V logits in one block of 1024 threads: greedy when temperature <= 0, else
 * top-k (k <= 256) / top-p with temperature. Writes the token to dev and host. */
__global__ void __launch_bounds__(1024) k_sample(float *logits, uint32_t V, const q4e_tok_in *in, const dtok *t,
                                                 int32_t *sampled, q4e_tok_out *out, uint8_t *seen) {
    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    __shared__ float cand_v[512];
    __shared__ int32_t cand_i[512];
    __shared__ uint32_t ncand;
    const uint32_t tid = threadIdx.x;
    /* presence penalty (as in the OpenAI API and vLLM): a flat cut of the logits of the tokens already present */
    const float pres = in->presence;
    if (pres != 0.0f) {
        for (uint32_t i = tid; i < V; i += 1024) if (seen[i]) logits[i] -= pres;
        __syncthreads();
    }
    /* argmax (lowest index on ties) */
    float bv = -INFINITY; int32_t bi = 0x7fffffff;
    for (uint32_t i = tid; i < V; i += 1024) { const float v = logits[i]; if (v > bv) { bv = v; bi = (int32_t)i; } }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (uint32_t o = 512; o > 0; o >>= 1) {
        if (tid < o) {
            const float ov = sv[tid + o]; const int32_t oi = si[tid + o];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    const float vmax = sv[0];
    int32_t tok = si[0];
    float prob = 1.0f;
    const float temp = in->temperature;
    if (temp > 0.0f) {
        uint32_t K = in->top_k == 0 || in->top_k > 256 ? 256 : in->top_k;
        /* radix select of the K-th largest logit */
        uint32_t prefix = 0, want = K;
        for (int bit = 31; bit >= 0; bit--) {
            const uint32_t mask_hi = bit == 31 ? 0u : (0xFFFFFFFFu << (bit + 1));
            uint32_t c = 0;
            for (uint32_t i = tid; i < V; i += 1024) { const uint32_t k = fkey(logits[i]); if ((k & mask_hi) == prefix && (k >> bit) & 1u) c++; }
            __syncthreads();
            si[tid] = (int32_t)c;
            __syncthreads();
            for (uint32_t o = 512; o > 0; o >>= 1) { if (tid < o) si[tid] += si[tid + o]; __syncthreads(); }
            c = (uint32_t)si[0];
            __syncthreads();
            if (c >= want) prefix |= 1u << bit; else want -= c;
        }
        if (tid == 0) ncand = 0;
        __syncthreads();
        for (uint32_t i = tid; i < V; i += 1024) {
            if (fkey(logits[i]) >= prefix) {
                const uint32_t slot = atomicAdd(&ncand, 1u);
                if (slot < 512) { cand_v[slot] = logits[i]; cand_i[slot] = (int32_t)i; }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t n = ncand < 512 ? ncand : 512;
            /* insertion sort, descending (n <= 512, single thread: fine at ~256) */
            for (uint32_t a = 1; a < n; a++) {
                const float v = cand_v[a]; const int32_t ix = cand_i[a]; int32_t b = (int32_t)a - 1;
                while (b >= 0 && (cand_v[b] < v || (cand_v[b] == v && cand_i[b] > ix))) { cand_v[b + 1] = cand_v[b]; cand_i[b + 1] = cand_i[b]; b--; }
                cand_v[b + 1] = v; cand_i[b + 1] = ix;
            }
            if (n > K) n = K;
            double sum = 0.0;
            for (uint32_t a = 0; a < n; a++) { cand_v[a] = expf((cand_v[a] - vmax) / temp); sum += cand_v[a]; }
            const float top_p = in->top_p > 0.0f && in->top_p < 1.0f ? in->top_p : 1.0f;
            double cum = 0.0; uint32_t m = n;
            for (uint32_t a = 0; a < n; a++) { cum += cand_v[a] / sum; if (cum >= top_p) { m = a + 1; break; } }
            double s2 = 0.0;
            for (uint32_t a = 0; a < m; a++) s2 += cand_v[a];
            /* hash of seed and position -> uniform in [0,1) */
            uint64_t z = ((uint64_t)in->seed << 32) ^ (uint64_t)(uint32_t)t->pos ^ 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
            const double u = (double)(z >> 11) * (1.0 / 9007199254740992.0) * s2;
            double c = 0.0; uint32_t pick = m - 1;
            for (uint32_t a = 0; a < m; a++) { c += cand_v[a]; if (u < c) { pick = a; break; } }
            tok = cand_i[pick];
            prob = (float)(cand_v[pick] / s2);
            si[0] = tok; sv[0] = prob;
        }
        __syncthreads();
        tok = si[0]; prob = sv[0];
    }
    if (tid == 0) {
        *sampled = tok;
        seen[tok] = 1;
        if (out) { out->token = tok; out->prob = prob; __threadfence_system(); out->seq = t->seq; }
    }
}


/* ---- batched prompt processing ---- */
struct btok { dtok *t[Q4E_BATCH]; };
struct bpub { const float *x[Q4E_HALF]; const int32_t *ids[Q4E_HALF]; const float *w[Q4E_HALF]; const int32_t *slot[Q4E_HALF]; };
struct bwait { float *routed[Q4E_HALF]; const int32_t *slot[Q4E_HALF]; const float *yexp[Q4E_HALF]; };

/* The batch sequence number is counted on the device (host-mapped reads can be stale). */
__global__ void k_beginB(const q4e_batch_in *in, btok T, int32_t *seqd) {
    const uint32_t b = threadIdx.x;
    if (b == 0) *seqd = *seqd + 1;
    if (b < Q4E_BATCH) { T.t[b]->token = in->tokens[b]; T.t[b]->pos = in->pos0 + (int32_t)b; }  /* seq stays: the token path counts it on the device */
}
__global__ void k_copyf(const float *src, float *dst, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
__global__ void k_publishB(bpub P, q4e_xchgB *xc, uint32_t E, uint32_t K) {
    const uint32_t b = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) xc->x[b][i] = P.x[b][i];
    if (threadIdx.x < K) {
        const int32_t id = P.ids[b][threadIdx.x];
        xc->ids[b][threadIdx.x] = P.slot[b] && P.slot[b][threadIdx.x] >= 0 ? -(id + 1) : id;
        xc->w[b][threadIdx.x] = P.w[b][threadIdx.x];
    }
    __threadfence_system();
}
__global__ void k_reqB(q4e_xchgB *xc, const int32_t *seqd) { __threadfence_system(); xc->req_seq = *seqd; }
__global__ void k_waitB(q4e_xchgB *xc, const int32_t *seqd, bwait W, uint32_t E, uint32_t K, int32_t *err) {
    __shared__ int ok;
    __shared__ int any[16];
    const uint32_t b = blockIdx.x;
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        ok = 1;
        const int32_t want = *seqd;
        while (xc->done_seq != want)
            if (clock64() - t0 > 6000000000LL) { ok = 0; *err = 3; break; }
        __threadfence_system();
    }
    if (threadIdx.x < K) any[threadIdx.x] = W.slot[b] ? W.slot[b][threadIdx.x] >= 0 : 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x * 4; i < E; i += blockDim.x * 4) {
        float4 v = ok ? __ldcv((const float4 *)(xc->y[b] + i)) : make_float4(0.f, 0.f, 0.f, 0.f);
        for (uint32_t k = 0; k < K; k++)
            if (any[k]) { const float4 a = *(const float4 *)(W.yexp[b] + k * E + i); v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w; }
        *(float4 *)(W.routed[b] + i) = v;
    }
}
__global__ void k_doneB(q4e_batch_in *in, const int32_t *seqd) { __threadfence_system(); in->done_seq = *seqd; }


/* ---- MTP ---- */
__global__ void k_beginM(const q4e_mtp_in *in, btok T, uint32_t nb, int32_t cap, int32_t *seqd) {
    const uint32_t b = threadIdx.x;
    if (b == 0) *seqd = *seqd + 1;
    if (b < nb) {
        const int32_t pos = in->idx0 + (int32_t)b;
        T.t[b]->token = in->tokens[b];
        T.t[b]->pos = pos >= 0 ? pos : cap - 1;   /* no entry before position 0: a slot that is rewritten before it is read */
    }
}
__global__ void k_argmax_out(const float *logits, uint32_t n, q4e_mtp_out *out) {
    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    const uint32_t tid = threadIdx.x;
    float bv = -INFINITY; int32_t bi = 0x7fffffff;
    for (uint32_t i = tid; i < n; i += 1024) { const float v = logits[i]; if (v > bv) { bv = v; bi = (int32_t)i; } }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (uint32_t o = 512; o > 0; o >>= 1) {
        if (tid < o) { const float ov = sv[tid + o]; const int32_t oi = si[tid + o]; if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; } }
        __syncthreads();
    }
    if (tid == 0) out->draft = si[0];
}
__global__ void k_doneM(q4e_mtp_out *out, const int32_t *seqd) { __threadfence_system(); out->seq = *seqd; }

/* ------------------------------------------------------------------ host side */

struct dlayer {
    float *hc_attn_norm, *hc_ffn_norm; dmat hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;  /* down: rank + hc rows */
    dmat lin_qkvz, lin_ba, lin_out; float *lin_conv, *lin_dt, *lin_a, *lin_norm;
    dmat attn_q, attn_k, attn_v, attn_out, idx_q, idx_k; float *attn_qn, *attn_kn, *idx_qn, *idx_kn;
    dmat ple_key, ple_value; float *ple_nk, *ple_nq, *ple_nc, *ple_conv;
    dmat router, sh_gate, sh_up, sh_down, sh_inp;
    float *lin_state, *lin_hist;      /* linear layers */
    __half *kc, *vc;                  /* attention layers: K and V in fp16 */
    float *ik, *bk;                   /* ik: ring of the last idx_ratio raw indexer keys */
    dmat eh_proj, head_down, head_up; float *enorm, *hnorm, *head_norm;   /* MTP layer */
    float *snap_state, *snap_hist;    /* linear layers: state after the first verify token */
};

struct q4e_gpu {
    const q4e_model *m;
    q4e_config c;
    uint32_t cap;
    cudaStream_t st;
    dlayer L[Q4E_MAX_LAYERS];
    dmat tok_embd, output, out_hc_down, out_hc_up; float *out_hc_norm;
    float *freq;
    uint64_t vram;
    /* activations */
    float *R, *xn, *lo, *gate, *mixed, *blk, *inj_a, *inj_f, *ple_emb;
    float *qkvz, *ba, *conv, *o, *qg, *kraw, *vraw, *q, *agate, *qi, *ikraw, *score;
    int32_t *sel, *n_sel;
    float *rl, *sh_g, *sh_u, *sh_h, *sh_y, *sh_s, *routed, *logits;
    int32_t *ids, *sampled, *err;
    uint8_t *seen;               /* n_vocab flags: tokens present, for the presence penalty */
    float *wts;
    float *ple_key, *ple_keyn, *ple_query, *ple_value, *ple_gated, *ple_normed, *ple_hist;
    dtok *tok;
    /* host-mapped */
    q4e_xchg *xh, *xd;
    q4e_tok_in *inh, *ind;
    q4e_tok_out *outh, *outd;
    cudaGraphExec_t graph, graph_nohead;   /* full token / prompt token (no output head) */
    int graph_ready;
    /* VRAM expert cache */
    uint8_t *xg, *xu, *xdn;      /* slot-major gate, up, down rows */
    uint64_t xs_gu, xs_dn;       /* bytes of one slot in xg/xu and in xdn */
    uint32_t rb_gu, rb_dn, nslots;
    int gu_q4k;                  /* cached gate/up rows are Q4_K instead of IQ4_XS */
    int dn_iq4;                  /* cached down rows are IQ4_XS instead of Q4_K (bartowski-style files, overlays from them) */
    int32_t *elut;               /* [n_trunk][n_expert] -> slot or -1 */
    int32_t *gslot;              /* per routed expert of the current layer */
    float *eg, *eu, *yexp;       /* K x F, K x F, K x E */
    /* batched prompt processing */
    q4e_gpu *vb[Q4E_BATCH];      /* per-token views: own activations, shared weights and states */
    q4e_xchgB *xbh, *xbd;
    q4e_batch_in *bih, *bid;
    cudaGraphExec_t graph_b;
    int batch_ready;
    std::thread *bthr;           /* launches the batch graph: the launch blocks until the GPU drains, and the GPU waits for the host */
    int32_t bseq, *bseqd;
    /* MTP */
    int mtp;                      /* nextn layer uploaded */
    int mtp_ready;
    q4e_gpu *vm[Q4E_BATCH];       /* MTP views */
    float *cat;                   /* per MTP view: 4 x [enorm(e) | hnorm(h)_s] */
    float *rsaved;                /* trunk output of the last prompt position (MTP input) */
    float *mlogits, *snap_ple;
    uint32_t draft_rows;
    q4e_mtp_in *mih, *mid;        /* host staging, device copy */
    q4e_mtp_out *mouth, *moutd;
    q4e_tok_out *vouth, *voutd;
    int32_t mseq, *mseqd;
    cudaGraphExec_t graph_m[Q4E_MTP_KINDS], graph_v;
    int32_t hseq;          /* host copy of the token sequence number */
    struct bbstate *bb;    /* big batches (gpu_bb.cuh), allocated on first use */
    struct spstate *sp;    /* streamed prefill (gpu_sp.cuh), allocated on first use */
    int32_t *hlut;         /* host copy of elut */
    struct kvreg *kv[Q4E_MAX_LAYERS * 2];   /* KV caches in reserved address space, mapped as the positions grow */
    int nkv;
    size_t kv_pp, kv_gran;  /* bytes per position of one cache; mapping granularity */
    uint32_t kv_npos;       /* positions mapped in every cache */
    /* parallel sequences (q4e_gpu_par_*): slots 1..npar, each decoded by a view with its own states */
    uint32_t npar;
    struct pslot *ps[Q4E_PAR_MAX + 1];    /* host bookkeeping (free) */
    q4e_gpu *vp[Q4E_PAR_MAX];
    cudaGraphExec_t graph_p[1 << Q4E_PAR_MAX];   /* by the mask of the slots decoded */
    q4e_par_done *pdh, *pdd;
    uint8_t *swapbuf;
};

static void *dalloc(q4e_gpu *g, size_t n) {
    void *p;
    CK(cudaMalloc(&p, n ? n : 1));
    CK(cudaMemset(p, 0, n ? n : 1));
    g->vram += n;
    return p;
}

/* KV caches take VRAM only for the positions in use: the whole context is reserved as address space (so the
 * pointers in the CUDA graphs never change) and physical memory is mapped in granularity-sized chunks as the
 * position grows (q4e_gpu_kv_ensure), and given back when a conversation is reset or a shorter state is loaded.
 * Q4E_KV_FULL=1: the old fixed allocation. */
struct kvreg { CUdeviceptr base; size_t res, mapped; int nh; CUmemGenericAllocationHandle h[4096]; };
static CUmemAllocationProp kv_prop() {
    CUmemAllocationProp pr; memset(&pr, 0, sizeof pr);
    int dev = 0; CK(cudaGetDevice(&dev));
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED; pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE; pr.location.id = dev;
    return pr;
}
#define CKD(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { fprintf(stderr, "q4e cuda driver: %s = %d (%s:%d)\n", #x, (int)r_, __FILE__, __LINE__); exit(1); } } while (0)
static void *kv_reserve_in(q4e_gpu *g, kvreg **list, int *nlist, size_t bytes, size_t per_pos);
static void *kv_reserve(q4e_gpu *g, size_t bytes, size_t per_pos) { return kv_reserve_in(g, g->kv, &g->nkv, bytes, per_pos); }
static void *kv_reserve_in(q4e_gpu *g, kvreg **list, int *nlist, size_t bytes, size_t per_pos) {
    static int full = -1;
    if (full < 0) { const char *v = getenv("Q4E_KV_FULL"); full = v && *v == '1'; }
    if (full || *nlist >= Q4E_MAX_LAYERS * 2) return dalloc(g, bytes);
    const CUmemAllocationProp pr = kv_prop();
    if (!g->kv_gran) CKD(cuMemGetAllocationGranularity(&g->kv_gran, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    kvreg *r = (kvreg *)calloc(1, sizeof(kvreg));
    r->res = (bytes + g->kv_gran - 1) / g->kv_gran * g->kv_gran;
    if (r->res / g->kv_gran > 4096) { free(r); return dalloc(g, bytes); }
    CKD(cuMemAddressReserve(&r->base, r->res, 0, 0, 0));
    g->kv_pp = per_pos;
    list[(*nlist)++] = r;
    return (void *)r->base;
}
static void kv_ensure_in(q4e_gpu *g, kvreg **list, int nlist, uint32_t *kv_npos, uint32_t npos);
extern "C" void q4e_gpu_kv_ensure(q4e_gpu *g, uint32_t npos) { kv_ensure_in(g, g->kv, g->nkv, &g->kv_npos, npos); }
static void kv_ensure_in(q4e_gpu *g, kvreg **list, int nlist, uint32_t *kv_npos, uint32_t npos) {
    if (npos > g->cap) npos = g->cap;
    if (!nlist || npos <= *kv_npos) return;
    const CUmemAllocationProp pr = kv_prop();
    CUmemAccessDesc ad; memset(&ad, 0, sizeof ad);
    ad.location = pr.location; ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const size_t want = (size_t)npos * g->kv_pp;
    for (int i = 0; i < nlist; i++) {
        kvreg *r = list[i];
        while (r->mapped < want && r->mapped < r->res) {
            CUmemGenericAllocationHandle h;
            CKD(cuMemCreate(&h, g->kv_gran, &pr, 0));
            CKD(cuMemMap(r->base + r->mapped, g->kv_gran, 0, h, 0));
            CKD(cuMemSetAccess(r->base + r->mapped, g->kv_gran, &ad, 1));
            r->h[r->nh++] = h;
            r->mapped += g->kv_gran;
            g->vram += g->kv_gran;
        }
    }
    *kv_npos = npos;
}
/* Gives back the chunks past npos positions (the GPU must be idle). */
static void kv_trim_in(q4e_gpu *g, kvreg **list, int nlist, uint32_t *kv_npos, uint32_t npos);
static void kv_trim(q4e_gpu *g, uint32_t npos) { kv_trim_in(g, g->kv, g->nkv, &g->kv_npos, npos); }
static void kv_trim_in(q4e_gpu *g, kvreg **list, int nlist, uint32_t *kv_npos, uint32_t npos) {
    if (!nlist) return;
    const size_t keep = (size_t)npos * g->kv_pp;
    CK(cudaDeviceSynchronize());
    uint32_t mapped = g->cap;
    for (int i = 0; i < nlist; i++) {
        kvreg *r = list[i];
        while (r->nh && r->mapped - g->kv_gran >= keep && r->mapped > keep) {
            r->mapped -= g->kv_gran;
            CKD(cuMemUnmap(r->base + r->mapped, g->kv_gran));
            CKD(cuMemRelease(r->h[--r->nh]));
            g->vram -= g->kv_gran;
        }
        const uint32_t p = (uint32_t)(r->mapped / g->kv_pp);
        if (p < mapped) mapped = p;
    }
    *kv_npos = mapped;
}

static uint32_t gtype(uint32_t t) {
    switch (t) {
    case GG_F32: return T_F32; case GG_F16: return T_F16; case GG_BF16: return T_BF16;
    case GG_Q8_0: return T_Q8_0; case GG_Q5_K: return T_Q5_K; case GG_Q6_K: return T_Q6_K;
    default: fprintf(stderr, "q4e cuda: unsupported weight type %u\n", t); exit(1);
    }
}

/* Uploads `nrows` rows starting at w (any number of following split parts included). */
static dmat up_mat(q4e_gpu *g, const q4e_mat *w, uint64_t nrows) {
    if (w->ncols % 256) { fprintf(stderr, "q4e cuda: ncols %llu not a multiple of 256\n", (unsigned long long)w->ncols); exit(1); }
    dmat d;
    d.type = gtype(w->type);
    d.ncols = (uint32_t)w->ncols;
    d.nrows = (uint32_t)nrows;
    d.rb = (uint32_t)w->row_bytes;
    static int keep = -1;
    if (keep < 0) { const char *v = getenv("Q4E_F32_KEEP"); keep = v && *v == '1'; }
    if (d.type == T_F32 && !keep) {
        /* float32 matrices (the routers: 82 MB read at every token) go to VRAM as float16: half the bytes */
        const uint64_t n = nrows * w->ncols;
        __half *h = (__half *)malloc(n * sizeof(__half));
        const float *src = (const float *)w->data;
        for (uint64_t i = 0; i < n; i++) h[i] = __float2half(src[i]);
        d.type = T_F16; d.rb = (uint32_t)(w->ncols * sizeof(__half));
        void *p = dalloc(g, n * sizeof(__half));
        CK(cudaMemcpy(p, h, n * sizeof(__half), cudaMemcpyHostToDevice));
        free(h);
        d.d = (const uint8_t *)p;
        return d;
    }
    void *p = dalloc(g, nrows * w->row_bytes);
    CK(cudaMemcpy(p, w->data, nrows * w->row_bytes, cudaMemcpyHostToDevice));
    d.d = (const uint8_t *)p;
    return d;
}
static dmat up(q4e_gpu *g, const q4e_mat *w) { return up_mat(g, w, w->nrows); }
/* Two split parts that are adjacent in the file, uploaded as one matrix. */
static dmat up2(q4e_gpu *g, const q4e_mat *a, const q4e_mat *b) {
    if (a->data + a->nrows * a->row_bytes != b->data || a->type != b->type) { fprintf(stderr, "q4e cuda: split parts not adjacent\n"); exit(1); }
    return up_mat(g, a, a->nrows + b->nrows);
}
/* Small tensors of any type as float. */
static float *up_f32(q4e_gpu *g, const q4e_mat *w) {
    const uint64_t n = w->ncols * w->nrows;
    float *h = (float *)malloc(n * sizeof(float));
    for (uint64_t r = 0; r < w->nrows; r++) q4e_dequant_row(w->type, w->data + r * w->row_bytes, h + r * w->ncols, w->ncols);
    float *p = (float *)dalloc(g, n * sizeof(float));
    CK(cudaMemcpy(p, h, n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);
    return p;
}

/* Per-token activation buffers (a batch view gets its own set; layer states stay shared). */
static void alloc_acts(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, HD = E * hc, cap = g->cap;
    const uint32_t k_dim = c->lin_k_heads * c->lin_head_dim, conv_dim = 2 * k_dim + c->lin_v_heads * c->lin_head_dim;
    const uint32_t Fs = c->n_ff_shexp;
#define A(n) (float *)dalloc(g, (size_t)(n) * sizeof(float))
    g->R = A(HD); g->xn = A(HD); g->lo = A(c->hc_rank + hc); g->gate = A(HD); g->mixed = A(E); g->blk = A(E);
    g->inj_a = A(16); g->inj_f = A(16); g->ple_emb = A(E);
    g->qkvz = A(conv_dim + c->lin_v_heads * c->lin_head_dim); g->ba = A(2 * c->lin_v_heads); g->conv = A(conv_dim);
    g->o = A(c->n_head * c->head_dim + c->lin_v_heads * c->lin_head_dim);
    g->qg = A(2 * c->n_head * c->head_dim); g->kraw = A(c->n_head_kv * c->head_dim); g->vraw = A(c->n_head_kv * c->head_dim);
    g->q = A(c->n_head * c->head_dim); g->agate = A(c->n_head * c->head_dim);
    g->qi = A(c->idx_heads * c->idx_head_dim); g->ikraw = A(c->idx_head_dim); g->score = A(cap / c->idx_ratio + 1);
    g->sel = (int32_t *)dalloc(g, (size_t)ATT_MAX * 4 + (size_t)cap * 4); g->n_sel = (int32_t *)dalloc(g, 16);
    g->rl = A(c->n_expert); g->sh_g = A(Fs); g->sh_u = A(Fs); g->sh_h = A(Fs); g->sh_y = A(E); g->sh_s = A(16);
    g->routed = A(E);
    g->gslot = (int32_t *)dalloc(g, 64);
    CK(cudaMemset(g->gslot, 0xFF, 64));
    g->eg = A((size_t)c->n_expert_used * c->n_ff_exp); g->eu = A((size_t)c->n_expert_used * c->n_ff_exp);
    g->yexp = A((size_t)c->n_expert_used * E);
    g->ids = (int32_t *)dalloc(g, 64); g->wts = A(16);
    g->ple_key = A(HD); g->ple_keyn = A(HD); g->ple_query = A(HD); g->ple_value = A(E); g->ple_gated = A(HD); g->ple_normed = A(HD);
#undef A
    g->tok = (dtok *)dalloc(g, sizeof(dtok));
}

extern "C" q4e_gpu *q4e_gpu_new(const q4e_model *m, uint32_t cap) {
    q4e_gpu *g = (q4e_gpu *)calloc(1, sizeof(q4e_gpu));
    g->m = m; g->c = m->c; g->cap = cap;
    const q4e_config *c = &g->c;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CK(cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking));
    const uint32_t E = c->n_embd, hc = c->n_hc, HD = E * hc;
    if (E > 4096 || c->head_dim != 256 || c->lin_head_dim != 128 || c->idx_head_dim != 128) { fprintf(stderr, "q4e cuda: unexpected dims\n"); exit(1); }
    if (c->idx_top_k + 4 * c->idx_ratio > ATT_MAX) { fprintf(stderr, "q4e cuda: ATT_MAX too small\n"); exit(1); }
    if (c->n_head > ATT_HMAX || c->head_dim != 256) { fprintf(stderr, "q4e cuda: k_attn needs <= %d heads of 256\n", ATT_HMAX); exit(1); }
    {   /* the token embeddings stay in host memory (pinned, mapped): one row is read per token */
        const q4e_mat *w = &m->token_embd;
        const size_t nb = (size_t)w->nrows * w->row_bytes;
        void *h = NULL, *dp = NULL;
        if (!(getenv("Q4E_EMBD_GPU") && *getenv("Q4E_EMBD_GPU") == '1') && cudaHostAlloc(&h, nb, cudaHostAllocMapped) == cudaSuccess && cudaHostGetDevicePointer(&dp, h, 0) == cudaSuccess) {
            memcpy(h, w->data, nb);
            g->tok_embd.type = gtype(w->type); g->tok_embd.ncols = (uint32_t)w->ncols; g->tok_embd.nrows = (uint32_t)w->nrows;
            g->tok_embd.rb = (uint32_t)w->row_bytes; g->tok_embd.d = (const uint8_t *)dp;
        } else {
            cudaGetLastError();
            g->tok_embd = up(g, w);
        }
    }
    g->output = up(g, &m->output);
    g->out_hc_down = up(g, &m->output_hc_down);
    g->out_hc_up = up(g, &m->output_hc_up);
    g->out_hc_norm = up_f32(g, &m->output_hc_norm);
    g->freq = (float *)dalloc(g, 64 * sizeof(float));
    CK(cudaMemcpy(g->freq, c->rope_freq, (c->n_rot / 2) * sizeof(float), cudaMemcpyHostToDevice));
    const uint32_t conv_dim = (2 * c->lin_k_heads + c->lin_v_heads) * c->lin_head_dim;
    g->mtp = c->n_nextn && getenv("Q4E_MTP") && atoi(getenv("Q4E_MTP"));
    const uint32_t n_up = g->mtp ? c->n_trunk + 1 : c->n_trunk;
    for (uint32_t il = 0; il < n_up; il++) {
        const q4e_layer *l = &m->layer[il];
        dlayer *d = &g->L[il];
        d->hc_attn_norm = up_f32(g, &l->hc_attn_norm);
        d->hc_attn_down = up2(g, &l->hc_attn_down, &l->hc_attn_inject);
        d->hc_attn_up = up(g, &l->hc_attn_up);
        d->hc_ffn_norm = up_f32(g, &l->hc_ffn_norm);
        d->hc_ffn_down = up2(g, &l->hc_ffn_down, &l->hc_ffn_inject);
        d->hc_ffn_up = up(g, &l->hc_ffn_up);
        if (q4e_layer_is_linear(c, il)) {
            d->lin_qkvz = up2(g, &l->lin_qkv, &l->lin_gate);
            d->lin_ba = up2(g, &l->lin_beta, &l->lin_alpha);
            d->lin_out = up(g, &l->lin_out);
            d->lin_conv = up_f32(g, &l->lin_conv);
            d->lin_dt = up_f32(g, &l->lin_dt_bias);
            d->lin_a = up_f32(g, &l->lin_a);
            d->lin_norm = up_f32(g, &l->lin_norm);
            d->lin_state = (float *)dalloc(g, (size_t)c->lin_v_heads * c->lin_head_dim * c->lin_head_dim * sizeof(float));
            d->lin_hist = (float *)dalloc(g, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float));
        } else {
            d->attn_q = up(g, &l->attn_q);
            d->attn_k = up(g, &l->attn_k);
            d->attn_v = up(g, &l->attn_v);
            d->attn_out = up(g, &l->attn_out);
            d->idx_q = up(g, &l->idx_q);
            d->idx_k = up(g, &l->idx_k);
            d->attn_qn = up_f32(g, &l->attn_q_norm);
            d->attn_kn = up_f32(g, &l->attn_k_norm);
            d->idx_qn = up_f32(g, &l->idx_q_norm);
            d->idx_kn = up_f32(g, &l->idx_k_norm);
            const size_t kv = (size_t)cap * c->n_head_kv * c->head_dim * sizeof(__half);
            const size_t pp = (size_t)c->n_head_kv * c->head_dim * sizeof(__half);
            d->kc = (__half *)(il < c->n_trunk ? kv_reserve(g, kv, pp) : dalloc(g, kv));   /* the MTP layer writes slot cap - 1 */
            d->vc = (__half *)(il < c->n_trunk ? kv_reserve(g, kv, pp) : dalloc(g, kv));
            d->ik = (float *)dalloc(g, (size_t)c->idx_ratio * c->idx_head_dim * sizeof(float));
            d->bk = (float *)dalloc(g, (size_t)(cap / c->idx_ratio + 1) * c->idx_head_dim * sizeof(float));
        }
        if (il == c->ple_layer) {
            d->ple_key = up(g, &l->ple_key);
            d->ple_value = up(g, &l->ple_value);
            d->ple_nk = up_f32(g, &l->ple_norm_key);
            d->ple_nq = up_f32(g, &l->ple_norm_query);
            d->ple_nc = up_f32(g, &l->ple_norm_conv);
            d->ple_conv = up_f32(g, &l->ple_conv);
        }
        d->router = up(g, &l->router);
        d->sh_gate = up(g, &l->shexp_gate);
        d->sh_up = up(g, &l->shexp_up);
        d->sh_down = up(g, &l->shexp_down);
        d->sh_inp = up(g, &l->shexp_gate_inp);
        if (il >= c->n_trunk) {
            d->eh_proj = up(g, &l->nextn_eh_proj);
            d->enorm = up_f32(g, &l->nextn_enorm);
            d->hnorm = up_f32(g, &l->nextn_hnorm);
            d->head_norm = up_f32(g, &l->nextn_head_norm);
            d->head_down = up(g, &l->nextn_head_down);
            d->head_up = up(g, &l->nextn_head_up);
        }
    }
    alloc_acts(g);
#define A(n) (float *)dalloc(g, (size_t)(n) * sizeof(float))
    g->logits = A(c->n_vocab);
    g->seen = (uint8_t *)dalloc(g, c->n_vocab);
    CK(cudaMemset(g->seen, 0, c->n_vocab));
    g->elut = (int32_t *)dalloc(g, (size_t)c->n_trunk * c->n_expert * sizeof(int32_t));
    CK(cudaMemset(g->elut, 0xFF, (size_t)c->n_trunk * c->n_expert * sizeof(int32_t)));
    g->sampled = (int32_t *)dalloc(g, 16); g->err = (int32_t *)dalloc(g, 16);
    g->ple_hist = A((size_t)(c->ple_conv - 1) * c->ple_ngram * HD);
#undef A
    CK(cudaHostAlloc((void **)&g->xh, sizeof(q4e_xchg) * Q4E_MAX_LAYERS, cudaHostAllocMapped));
    memset(g->xh, 0, sizeof(q4e_xchg) * Q4E_MAX_LAYERS);
    CK(cudaHostGetDevicePointer((void **)&g->xd, g->xh, 0));
    CK(cudaHostAlloc((void **)&g->inh, sizeof(q4e_tok_in), cudaHostAllocMapped));
    memset(g->inh, 0, sizeof(q4e_tok_in));
    CK(cudaHostGetDevicePointer((void **)&g->ind, g->inh, 0));
    CK(cudaHostAlloc((void **)&g->outh, sizeof(q4e_tok_out), cudaHostAllocMapped));
    memset(g->outh, 0, sizeof(q4e_tok_out));
    CK(cudaHostGetDevicePointer((void **)&g->outd, g->outh, 0));
    CK(cudaHostAlloc((void **)&g->xbh, sizeof(q4e_xchgB) * 2 * Q4E_MAX_LAYERS, cudaHostAllocMapped));
    memset(g->xbh, 0, sizeof(q4e_xchgB) * 2 * Q4E_MAX_LAYERS);
    CK(cudaHostGetDevicePointer((void **)&g->xbd, g->xbh, 0));
    CK(cudaHostAlloc((void **)&g->bih, sizeof(q4e_batch_in), cudaHostAllocMapped));
    memset(g->bih, 0, sizeof(q4e_batch_in));
    CK(cudaHostGetDevicePointer((void **)&g->bid, g->bih, 0));
    CK(cudaDeviceSynchronize());
    return g;
}

extern "C" void q4e_gpu_reset(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t conv_dim = (2 * c->lin_k_heads + c->lin_v_heads) * c->lin_head_dim;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        dlayer *d = &g->L[il];
        if (d->lin_state) {
            CK(cudaMemsetAsync(d->lin_state, 0, (size_t)c->lin_v_heads * c->lin_head_dim * c->lin_head_dim * sizeof(float), g->st));
            CK(cudaMemsetAsync(d->lin_hist, 0, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float), g->st));
        }
    }
    CK(cudaMemsetAsync(g->ple_hist, 0, (size_t)(c->ple_conv - 1) * c->ple_ngram * c->n_embd * c->n_hc * sizeof(float), g->st));
    CK(cudaStreamSynchronize(g->st));
    kv_trim(g, 0);
}

/* ---- sequence state: save / restore ----
 * Everything that depends on the tokens fed so far: the recurrent state and convolution history of the linear
 * layers, the first `pos` rows of the attention and indexer caches (position-major; the indexer's block keys
 * one row per idx_ratio positions) and the PLE convolution history. Written and read in this fixed order. */
static int state_spans(q4e_gpu *g, uint32_t pos, void **ptr, size_t *len, int max) {
    const q4e_config *c = &g->c;
    const uint32_t conv_dim = (2 * c->lin_k_heads + c->lin_v_heads) * c->lin_head_dim;
    int n = 0;
#define SPAN(p_, n_) do { if (n >= max) return -1; ptr[n] = (void *)(p_); len[n] = (size_t)(n_); n++; } while (0)
    const uint32_t n_up = g->mtp ? c->n_trunk + 1 : c->n_trunk;
    for (uint32_t il = 0; il < n_up; il++) {
        dlayer *d = &g->L[il];
        if (d->lin_state) {
            SPAN(d->lin_state, (size_t)c->lin_v_heads * c->lin_head_dim * c->lin_head_dim * sizeof(float));
            SPAN(d->lin_hist, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float));
        }
        if (d->kc) {
            SPAN(d->kc, (size_t)pos * c->n_head_kv * c->head_dim * sizeof(__half));
            SPAN(d->vc, (size_t)pos * c->n_head_kv * c->head_dim * sizeof(__half));
            SPAN(d->ik, (size_t)c->idx_ratio * c->idx_head_dim * sizeof(float));
            SPAN(d->bk, (size_t)(pos / c->idx_ratio + 1) * c->idx_head_dim * sizeof(float));
        }
    }
    SPAN(g->ple_hist, (size_t)(c->ple_conv - 1) * c->ple_ngram * c->n_embd * c->n_hc * sizeof(float));
#undef SPAN
    return n;
}

extern "C" uint64_t q4e_gpu_state_bytes(q4e_gpu *g, uint32_t pos) {
    void *p[4 * Q4E_MAX_LAYERS + 8]; size_t l[4 * Q4E_MAX_LAYERS + 8];
    const int n = state_spans(g, pos, p, l, 4 * Q4E_MAX_LAYERS + 8);
    uint64_t t = 0;
    for (int i = 0; i < n; i++) t += l[i];
    return t;
}

/* save != 0: device -> file; otherwise file -> device. Returns 0, or -1 on an I/O error. */
extern "C" int q4e_gpu_state_io(q4e_gpu *g, uint32_t pos, FILE *f, int save) {
    if (pos > g->cap) return -1;
    void *p[4 * Q4E_MAX_LAYERS + 8]; size_t l[4 * Q4E_MAX_LAYERS + 8];
    if (!save) { kv_trim(g, pos); q4e_gpu_kv_ensure(g, pos); }
    const int n = state_spans(g, pos, p, l, 4 * Q4E_MAX_LAYERS + 8);
    if (n < 0) return -1;
    const size_t CH = (size_t)32 << 20;
    uint8_t *buf = NULL;
    if (cudaHostAlloc((void **)&buf, CH, cudaHostAllocDefault) != cudaSuccess) return -1;
    int rc = 0;
    CK(cudaStreamSynchronize(g->st));
    for (int i = 0; i < n && !rc; i++) {
        for (size_t o = 0; o < l[i] && !rc; o += CH) {
            const size_t k = l[i] - o < CH ? l[i] - o : CH;
            uint8_t *dev = (uint8_t *)p[i] + o;
            if (save) {
                CK(cudaMemcpyAsync(buf, dev, k, cudaMemcpyDeviceToHost, g->st));
                CK(cudaStreamSynchronize(g->st));
                if (fwrite(buf, 1, k, f) != k) rc = -1;
            } else {
                if (fread(buf, 1, k, f) != k) { rc = -1; break; }
                CK(cudaMemcpyAsync(dev, buf, k, cudaMemcpyHostToDevice, g->st));
                CK(cudaStreamSynchronize(g->st));
            }
        }
    }
    cudaFreeHost(buf);
    return rc;
}

extern "C" void q4e_gpu_free(q4e_gpu *g) {
    if (!g) return;
    /* The weights, caches and scratch buffers are many separate device allocations: there is one engine per
     * process, so a device reset releases all of them (and the pinned host areas) at once. Needed when a
     * server reloads the engine, for example to switch overlay; at process exit it changes nothing. */
    cudaDeviceSynchronize();
    if (g->graph_ready) { cudaGraphExecDestroy(g->graph); cudaGraphExecDestroy(g->graph_nohead); }
    cudaStreamDestroy(g->st);
    cudaDeviceReset();
    for (uint32_t k = 1; k <= g->npar; k++) { free(g->ps[k]); free(g->vp[k - 1]); }
    free(g->sp);
    free(g->hlut);
    free(g);
}

extern "C" int32_t q4e_gpu_next_seq(const q4e_gpu *g) { return g->hseq + 1; }
extern "C" uint64_t q4e_gpu_vram_bytes(const q4e_gpu *g) { return g->vram; }
extern "C" q4e_xchg *q4e_gpu_xchg(q4e_gpu *g) { return g->xh; }
extern "C" q4e_tok_in *q4e_gpu_tok_in(q4e_gpu *g) { return g->inh; }
extern "C" q4e_tok_out *q4e_gpu_tok_out(q4e_gpu *g) { return g->outh; }

/* ---- enqueue helpers (shared by step and graph modes) ---- */

static void enq_embed(q4e_gpu *g);
static void enq_begin(q4e_gpu *g) {
    k_begin<<<1, 32, 0, g->st>>>(g->ind, g->sampled, g->tok);
    enq_embed(g);
}
static void enq_embed(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd;
    const dim3 grid((E / 8 + 255) / 256);
    switch (g->tok_embd.type) {
    case T_Q5_K: k_embed<T_Q5_K><<<grid, 256, 0, g->st>>>(g->tok_embd, g->tok, g->R, E, c->n_hc); break;
    case T_Q6_K: k_embed<T_Q6_K><<<grid, 256, 0, g->st>>>(g->tok_embd, g->tok, g->R, E, c->n_hc); break;
    case T_Q8_0: k_embed<T_Q8_0><<<grid, 256, 0, g->st>>>(g->tok_embd, g->tok, g->R, E, c->n_hc); break;
    case T_BF16: k_embed<T_BF16><<<grid, 256, 0, g->st>>>(g->tok_embd, g->tok, g->R, E, c->n_hc); break;
    case T_F16: k_embed<T_F16><<<grid, 256, 0, g->st>>>(g->tok_embd, g->tok, g->R, E, c->n_hc); break;
    default: k_embed<T_F32><<<grid, 256, 0, g->st>>>(g->tok_embd, g->tok, g->R, E, c->n_hc); break;
    }
}

static void enq_hc_mix(q4e_gpu *g, const float *norm, const dmat &down, const dmat &upm, float *inj) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc;
    k_grms<<<hc, 256, 0, g->st>>>(g->R, norm, g->xn, E, c->rms_eps);
    mv(g->st, down, g->xn, g->lo);
    k_silu_scale<<<(c->hc_rank + 255) / 256, 256, 0, g->st>>>(g->lo, c->hc_rank, 1.0f / hc);
    mv(g->st, upm, g->lo, g->gate);
    k_hc_mixed<<<(E + 255) / 256, 256, 0, g->st>>>(g->gate, g->xn, g->lo, g->mixed, inj, E, hc, c->hc_rank);
}

static void enq_ple(q4e_gpu *g, const dlayer *d, const float *src = NULL) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, HD = E * hc;
    if (src) k_copyf<<<8, 256, 0, g->st>>>(src, g->ple_emb, E);
    else k_wait_ple<<<1, 256, 0, g->st>>>(g->ind, g->tok, g->ple_emb, E, g->err);
    mv(g->st, d->ple_key, g->ple_emb, g->ple_key);
    k_grms<<<hc, 256, 0, g->st>>>(g->ple_key, d->ple_nk, g->ple_keyn, E, c->rms_eps);
    k_grms<<<hc, 256, 0, g->st>>>(g->R, d->ple_nq, g->ple_query, E, c->rms_eps);
    mv(g->st, d->ple_value, g->ple_emb, g->ple_value);
    k_ple_gate<<<hc, 256, 0, g->st>>>(g->ple_keyn, g->ple_query, g->ple_value, g->ple_gated, E);
    k_grms<<<hc, 256, 0, g->st>>>(g->ple_gated, d->ple_nc, g->ple_normed, E, c->rms_eps);
    k_ple_conv<<<(HD + 255) / 256, 256, 0, g->st>>>(g->R, g->ple_gated, g->ple_normed, g->ple_hist, d->ple_conv, HD, c->ple_conv, c->ple_ngram);
}

static void enq_linear(q4e_gpu *g, const dlayer *d) {
    const q4e_config *c = &g->c;
    const uint32_t Hk = c->lin_k_heads, Hv = c->lin_v_heads, D = c->lin_head_dim;
    const uint32_t k_dim = Hk * D, conv_dim = 2 * k_dim + Hv * D;
    mv(g->st, d->lin_qkvz, g->mixed, g->qkvz);
    mv(g->st, d->lin_ba, g->mixed, g->ba);
    k_lin_conv<<<(conv_dim + 255) / 256, 256, 0, g->st>>>(g->qkvz, d->lin_hist, d->lin_conv, g->conv, conv_dim, c->lin_conv);
    k_lin_qknorm<<<2 * Hk, 128, 0, g->st>>>(g->conv, D, Hk);
    k_delta<128><<<Hv, 128, 0, g->st>>>(d->lin_state, g->conv, g->conv + k_dim, g->conv + 2 * k_dim, g->ba, d->lin_a, d->lin_dt,
                                         g->qkvz + conv_dim, d->lin_norm, g->o, Hk, Hv, c->rms_eps);
    mv(g->st, d->lin_out, g->o, g->blk);
}

static void enq_attention(q4e_gpu *g, const dlayer *d) {
    const q4e_config *c = &g->c;
    const uint32_t H = c->n_head, Hkv = c->n_head_kv, D = c->head_dim;
    mv(g->st, d->attn_q, g->mixed, g->qg);
    mv(g->st, d->attn_k, g->mixed, g->kraw);
    mv(g->st, d->attn_v, g->mixed, g->vraw);
    k_attn_prep<<<H + Hkv, 256, 0, g->st>>>(g->qg, g->kraw, g->vraw, d->attn_qn, d->attn_kn, g->freq, g->tok, g->q, g->agate,
                                             d->kc, d->vc, H, Hkv, D, c->n_rot / 2, c->rms_eps);
    mv(g->st, d->idx_q, g->mixed, g->qi);
    mv(g->st, d->idx_k, g->mixed, g->ikraw);
    k_idx_prep<<<c->idx_heads + 1, 128, 0, g->st>>>(g->qi, g->ikraw, d->idx_qn, d->idx_kn, g->freq, g->tok, d->ik, d->bk,
                                                    c->idx_heads, c->idx_head_dim, c->idx_ratio, c->n_rot / 2, c->rms_eps);
    const uint32_t kb = c->idx_top_k / c->idx_ratio, maxb = g->cap / c->idx_ratio + 1;
    k_idx_score<<<(maxb * 32 + 255) / 256, 256, 0, g->st>>>(g->qi, d->bk, g->tok, g->score, c->idx_heads, c->idx_ratio, kb);
    k_select<<<1, 1024, 0, g->st>>>(g->score, g->tok, g->sel, g->n_sel, c->idx_ratio, kb);
    k_attn<<<dim3(H, ATT_SPLIT), 256, 0, g->st>>>(g->q, g->agate, d->kc, d->vc, g->sel, g->n_sel, g->o, H, Hkv, D);
    mv(g->st, d->attn_out, g->o, g->blk);
}

/* First half of a layer through the router. xc: exchange slot to fill (graph mode) or NULL. */
static void enq_pre(q4e_gpu *g, uint32_t il, q4e_xchg *xc) {
    const q4e_config *c = &g->c;
    const dlayer *d = &g->L[il];
    const uint32_t E = c->n_embd, hc = c->n_hc;
    if (il == c->ple_layer) enq_ple(g, d);
    enq_hc_mix(g, d->hc_attn_norm, d->hc_attn_down, d->hc_attn_up, g->inj_a);
    if (q4e_layer_is_linear(c, il)) enq_linear(g, d);
    else enq_attention(g, d);
    k_hc_combine<<<(E * hc + 255) / 256, 256, 0, g->st>>>(g->R, g->blk, g->inj_a, E, hc);
    enq_hc_mix(g, d->hc_ffn_norm, d->hc_ffn_down, d->hc_ffn_up, g->inj_f);
    mv(g->st, d->router, g->mixed, g->rl);
    k_route<<<1, 32, 0, g->st>>>(g->rl, c->n_expert, c->n_expert_used, g->ids, g->wts, xc, g->tok,
                                 xc && g->nslots ? g->elut + il * c->n_expert : NULL, g->gslot);
    if (xc) k_publish<<<1, 256, 0, g->st>>>(g->mixed, xc, g->tok, E);
}

/* Shared expert: may run while the CPU computes the routed experts. */
static void enq_shared(q4e_gpu *g, uint32_t il) {
    const q4e_config *c = &g->c;
    const dlayer *d = &g->L[il];
    const uint32_t Fs = c->n_ff_shexp;
    mv(g->st, d->sh_gate, g->mixed, g->sh_g);
    mv(g->st, d->sh_up, g->mixed, g->sh_u);
    k_silu_mul<<<(Fs + 255) / 256, 256, 0, g->st>>>(g->sh_g, g->sh_u, g->sh_h, Fs);
    mv(g->st, d->sh_down, g->sh_h, g->sh_y);
    mv(g->st, d->sh_inp, g->mixed, g->sh_s);
}

/* Cached routed experts of layer il (slots from k_route). */
static void enq_experts(q4e_gpu *g, uint32_t il) {
    (void)il;
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, F = c->n_ff_exp, K = c->n_expert_used;
    if (g->gu_q4k)
        k_exp_gu_q4k<<<dim3(F / 8, K, 2), 256, 0, g->st>>>(g->xg, g->xu, g->xs_gu, g->rb_gu, g->gslot, g->mixed, E, F, g->eg, g->eu);
    else
        k_exp_gu<<<dim3(F / 8, K, 2), 256, 0, g->st>>>(g->xg, g->xu, g->xs_gu, g->rb_gu, g->gslot, g->mixed, E, F, g->eg, g->eu);
    k_exp_down<<<dim3(E / 8, K), 256, 0, g->st>>>(g->xdn, g->xs_dn, g->rb_dn, g->gslot, g->eg, g->eu, g->wts, E, F, g->yexp, g->dn_iq4);
}

static void enq_post(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc;
    k_moe_finish<<<(E + 255) / 256, 256, 0, g->st>>>(g->routed, g->sh_y, g->sh_s, g->blk, E);
    k_hc_combine<<<(E * hc + 255) / 256, 256, 0, g->st>>>(g->R, g->blk, g->inj_f, E, hc);
}

static void enq_head(q4e_gpu *g, q4e_tok_out *out) {
    const q4e_config *c = &g->c;
    enq_hc_mix(g, g->out_hc_norm, g->out_hc_down, g->out_hc_up, NULL);
    mv(g->st, g->output, g->mixed, g->logits);
    k_sample<<<1, 1024, 0, g->st>>>(g->logits, c->n_vocab, g->ind, g->tok, g->sampled, out, g->seen);
}

/* ---- step mode ---- */

extern "C" void q4e_gpu_token_begin(q4e_gpu *g, int32_t token, uint32_t pos, const float *ple_emb) {
    if (pos >= g->cap) { fprintf(stderr, "q4e cuda: context capacity exceeded\n"); exit(1); }
    g->inh->token = token;
    g->inh->pos = (int32_t)pos;
    g->inh->use_sampled = 0;
    g->hseq++;
    if (ple_emb) memcpy(g->inh->ple_emb, ple_emb, g->c.n_embd * sizeof(float));
    g->inh->ple_seq = g->hseq;
    enq_begin(g);
}

extern "C" void q4e_gpu_layer_pre(q4e_gpu *g, uint32_t il, float *x, int32_t *ids, float *w) {
    enq_pre(g, il, NULL);
    enq_shared(g, il);
    CK(cudaMemcpyAsync(x, g->mixed, g->c.n_embd * sizeof(float), cudaMemcpyDeviceToHost, g->st));
    CK(cudaMemcpyAsync(ids, g->ids, g->c.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToHost, g->st));
    CK(cudaMemcpyAsync(w, g->wts, g->c.n_expert_used * sizeof(float), cudaMemcpyDeviceToHost, g->st));
    CK(cudaStreamSynchronize(g->st));
}

extern "C" void q4e_gpu_layer_post(q4e_gpu *g, uint32_t il, const float *routed) {
    (void)il;
    CK(cudaMemcpyAsync(g->routed, routed, g->c.n_embd * sizeof(float), cudaMemcpyHostToDevice, g->st));
    enq_post(g);
}

extern "C" int32_t q4e_gpu_token_end(q4e_gpu *g, float *logits) {
    g->inh->temperature = 0.0f;
    enq_head(g, NULL);
    int32_t tok;
    if (logits) CK(cudaMemcpyAsync(logits, g->logits, g->c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, g->st));
    CK(cudaMemcpyAsync(&tok, g->sampled, sizeof(int32_t), cudaMemcpyDeviceToHost, g->st));
    CK(cudaStreamSynchronize(g->st));
    CK(cudaGetLastError());
    return tok;
}

extern "C" void q4e_gpu_get_residual(q4e_gpu *g, float *R) {
    CK(cudaMemcpyAsync(R, g->R, (size_t)g->c.n_embd * g->c.n_hc * sizeof(float), cudaMemcpyDeviceToHost, g->st));
    CK(cudaStreamSynchronize(g->st));
}

/* ---- graph mode ---- */

/* Prompt tokens: only signal completion (no logits, no sampling). */
__global__ void k_done(const dtok *t, q4e_tok_out *out) {
    out->token = -1; out->prob = 0.0f;
    __threadfence_system();
    out->seq = t->seq;
}

static cudaGraphExec_t capture_token(q4e_gpu *g, int head) {
    const q4e_config *c = &g->c;
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
    enq_begin(g);
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        enq_pre(g, il, g->xd + il);
        enq_shared(g, il);
        if (g->nslots) enq_experts(g, il);
        k_wait<<<1, 512, 0, g->st>>>(g->xd + il, g->tok, g->routed, c->n_embd, g->err, g->nslots ? g->gslot : NULL, g->yexp, c->n_expert_used);
        enq_post(g);
    }
    if (head) enq_head(g, g->outd);
    else k_done<<<1, 1, 0, g->st>>>(g->tok, g->outd);
    CK(cudaStreamEndCapture(g->st, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    CK(cudaGraphDestroy(gr));
    return ge;
}

extern "C" void q4e_gpu_graph_launch(q4e_gpu *g, int head) {
    if (!g->graph_ready) {
        g->graph = capture_token(g, 1);
        g->graph_nohead = capture_token(g, 0);
        g->graph_ready = 1;
    }
    g->hseq++;
    CK(cudaGraphLaunch(head ? g->graph : g->graph_nohead, g->st));
}

extern "C" void q4e_gpu_graph_sync(q4e_gpu *g) {
    if (g->bthr) { g->bthr->join(); delete g->bthr; g->bthr = NULL; }
    CK(cudaStreamSynchronize(g->st));
    int32_t err = 0;
    CK(cudaMemcpy(&err, g->err, 4, cudaMemcpyDeviceToHost));
    if (err) { fprintf(stderr, "q4e cuda: timeout waiting for the CPU experts\n"); exit(1); }
}

extern "C" void q4e_gpu_set_presence(q4e_gpu *g, float presence, const int32_t *ids, int n) {
    const uint32_t V = g->c.n_vocab;
    uint8_t *h = (uint8_t *)calloc(V, 1);
    if (!h) { fprintf(stderr, "q4e cuda: out of memory\n"); exit(1); }
    for (int i = 0; i < n; i++) if (ids[i] >= 0 && (uint32_t)ids[i] < V) h[ids[i]] = 1;
    CK(cudaStreamSynchronize(g->st));
    CK(cudaMemcpy(g->seen, h, V, cudaMemcpyHostToDevice));
    free(h);
    g->inh->presence = presence;
}

extern "C" void q4e_gpu_get_logits(q4e_gpu *g, float *logits) {
    CK(cudaMemcpyAsync(logits, g->logits, g->c.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, g->st));
    CK(cudaStreamSynchronize(g->st));
}

/* ---- profiling: one token in step mode with zero routed experts, timed per kernel group ---- */
extern "C" void q4e_gpu_profile_token(q4e_gpu *g, int32_t token, uint32_t pos) {
    const q4e_config *c = &g->c;
    enum { P_PLE, P_HC, P_LIN, P_ATT, P_RT, P_SH, P_POST, P_HEAD, NP };
    static const char *nm[NP] = { "ple", "hc_mix x2", "deltanet", "qsa attention", "router", "shared expert", "combine", "head" };
    double acc[NP] = { 0 };
    cudaEvent_t ev[2];
    cudaEventCreate(&ev[0]); cudaEventCreate(&ev[1]);
    float ms;
#define T(k, body) do { cudaEventRecord(ev[0], g->st); body; cudaEventRecord(ev[1], g->st); cudaEventSynchronize(ev[1]); cudaEventElapsedTime(&ms, ev[0], ev[1]); acc[k] += ms; } while (0)
    g->hseq++;
    g->inh->token = token; g->inh->pos = (int32_t)pos; g->inh->use_sampled = 0; g->inh->ple_seq = g->hseq; g->inh->temperature = 0;
    enq_begin(g);
    CK(cudaMemsetAsync(g->routed, 0, c->n_embd * 4, g->st));
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        const dlayer *d = &g->L[il];
        const uint32_t E = c->n_embd, hc = c->n_hc;
        if (il == c->ple_layer) T(P_PLE, enq_ple(g, d));
        T(P_HC, enq_hc_mix(g, d->hc_attn_norm, d->hc_attn_down, d->hc_attn_up, g->inj_a));
        if (q4e_layer_is_linear(c, il)) T(P_LIN, enq_linear(g, d)); else T(P_ATT, enq_attention(g, d));
        T(P_POST, (k_hc_combine<<<(E * hc + 255) / 256, 256, 0, g->st>>>(g->R, g->blk, g->inj_a, E, hc)));
        T(P_HC, enq_hc_mix(g, d->hc_ffn_norm, d->hc_ffn_down, d->hc_ffn_up, g->inj_f));
        T(P_RT, (mv(g->st, d->router, g->mixed, g->rl), k_route<<<1, 32, 0, g->st>>>(g->rl, c->n_expert, c->n_expert_used, g->ids, g->wts, NULL, g->tok, NULL, g->gslot)));
        T(P_SH, enq_shared(g, il));
        T(P_POST, enq_post(g));
    }
    T(P_HEAD, enq_head(g, NULL));
#undef T
    double tot = 0;
    for (int k = 0; k < NP; k++) tot += acc[k];
    fprintf(stderr, "gpu profile (pos %u): total %.2f ms\n", pos, tot);
    for (int k = 0; k < NP; k++) fprintf(stderr, "  %-14s %7.3f ms\n", nm[k], acc[k]);
    cudaEventDestroy(ev[0]); cudaEventDestroy(ev[1]);
}

/* ---- matvec bandwidth bench: every trunk matrix kind across all layers (no L2 reuse) ---- */

/* mv_b against nb separate mv calls, per matrix kind of the first layer that has it; plus timing. */
extern "C" void q4e_gpu_test_mvb(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t NB = 8, XN = 16384, YN = 16384;
    float *x = (float *)dalloc(g, (size_t)NB * XN * sizeof(float));
    float *y0 = (float *)dalloc(g, (size_t)NB * YN * sizeof(float)), *y1 = (float *)dalloc(g, (size_t)NB * YN * sizeof(float));
    {
        float *h = (float *)malloc((size_t)NB * XN * sizeof(float));
        uint32_t r = 12345;
        for (size_t i = 0; i < (size_t)NB * XN; i++) { r = r * 1664525u + 1013904223u; h[i] = ((float)(r >> 9) / 8388608.0f - 0.5f); }
        CK(cudaMemcpy(x, h, (size_t)NB * XN * sizeof(float), cudaMemcpyHostToDevice));
        free(h);
    }
    struct K { const char *name; size_t off; };
#define OFF(f) offsetof(dlayer, f)
    const K ks[] = { {"hc_attn_down", OFF(hc_attn_down)}, {"hc_attn_up", OFF(hc_attn_up)}, {"hc_ffn_down", OFF(hc_ffn_down)}, {"hc_ffn_up", OFF(hc_ffn_up)}, {"lin_qkvz", OFF(lin_qkvz)}, {"lin_ba", OFF(lin_ba)},
                     {"lin_out", OFF(lin_out)}, {"attn_q", OFF(attn_q)}, {"attn_k", OFF(attn_k)}, {"attn_out", OFF(attn_out)},
                     {"idx_q", OFF(idx_q)}, {"idx_k", OFF(idx_k)}, {"router", OFF(router)}, {"sh_gate", OFF(sh_gate)}, {"sh_down", OFF(sh_down)},
                     {"sh_inp", OFF(sh_inp)} };
#undef OFF
    cudaEvent_t ea, eb; CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
    float *h0 = (float *)malloc((size_t)NB * YN * sizeof(float)), *h1 = (float *)malloc((size_t)NB * YN * sizeof(float));
    for (const K &k : ks) {
      for (uint32_t il = 0; il < c->n_trunk; il++) {
        const dmat *m = (const dmat *)((const char *)&g->L[il] + k.off);
        if (!m->d) continue;
        const float *X[8]; float *Y0[8], *Y1[8];
        for (uint32_t b = 0; b < NB; b++) { X[b] = x + (size_t)b * XN; Y0[b] = y0 + (size_t)b * YN; Y1[b] = y1 + (size_t)b * YN; }
        for (uint32_t b = 0; b < NB; b++) mv(g->st, *m, X[b], Y0[b]);
        mv_b(g->st, *m, X, Y1, NB);
        CK(cudaStreamSynchronize(g->st));
        CK(cudaGetLastError());
        CK(cudaMemcpy(h0, y0, (size_t)NB * YN * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h1, y1, (size_t)NB * YN * sizeof(float), cudaMemcpyDeviceToHost));
        double maxe = 0, maxv = 0; uint32_t worst_b = 0, worst_r = 0;
        for (uint32_t b = 0; b < NB; b++)
            for (uint32_t r = 0; r < m->nrows; r++) {
                const double a = h0[(size_t)b * YN + r], d = fabs(a - h1[(size_t)b * YN + r]);
                if (fabs(a) > maxv) maxv = fabs(a);
                if (d > maxe) { maxe = d; worst_b = b; worst_r = r; }
            }
        /* timing: 8 x mv vs mv_b */
        float ms0, ms1;
        CK(cudaEventRecord(ea, g->st));
        for (int it = 0; it < 20; it++) for (uint32_t b = 0; b < NB; b++) mv(g->st, *m, X[b], Y0[b]);
        CK(cudaEventRecord(eb, g->st)); CK(cudaEventSynchronize(eb)); CK(cudaEventElapsedTime(&ms0, ea, eb));
        CK(cudaEventRecord(ea, g->st));
        for (int it = 0; it < 20; it++) mv_b(g->st, *m, X, Y1, NB);
        CK(cudaEventRecord(eb, g->st)); CK(cudaEventSynchronize(eb)); CK(cudaEventElapsedTime(&ms1, ea, eb));
        if (il < 1 || maxe > 1e-4 * maxv)
            printf("L%02u %-13s type %2u %5u x %5u  max|err| %.3g (|y| max %.3g, at b%u r%u)  8xmv %.3f ms  mv_b %.3f ms\n", il, k.name, m->type, m->nrows, m->ncols,
               maxe, maxv, worst_b, worst_r, ms0 / 20, ms1 / 20);
      }
    }
    free(h0); free(h1);
}

extern "C" void q4e_gpu_bench_mv(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    float *x = (float *)dalloc(g, 16384 * sizeof(float));
    { float h[16384]; for (int i = 0; i < 16384; i++) h[i] = 0.01f * (float)((i * 7) % 13 - 6); CK(cudaMemcpy(x, h, sizeof h, cudaMemcpyHostToDevice)); }
    struct K { const char *name; size_t off; };
#define OFF(f) offsetof(dlayer, f)
    const K ks[] = { {"hc_attn_down", OFF(hc_attn_down)}, {"hc_attn_up", OFF(hc_attn_up)}, {"lin_qkvz", OFF(lin_qkvz)}, {"lin_ba", OFF(lin_ba)},
                     {"lin_out", OFF(lin_out)}, {"attn_q", OFF(attn_q)}, {"attn_k", OFF(attn_k)}, {"attn_out", OFF(attn_out)},
                     {"idx_q", OFF(idx_q)}, {"idx_k", OFF(idx_k)}, {"router", OFF(router)}, {"sh_gate", OFF(sh_gate)}, {"sh_down", OFF(sh_down)},
                     {"sh_inp", OFF(sh_inp)} };
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double tot_ms = 0, tot_b = 0;
    for (const K &k : ks) {
        uint32_t nl = 0; double bytes = 0; const dmat *m0 = NULL;
        cudaGraph_t gr; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
        for (uint32_t il = 0; il < c->n_trunk; il++) {
            const dmat *m = (const dmat *)((const char *)&g->L[il] + k.off);
            if (!m->d) continue;
            if (!m0) m0 = m;
            mv(g->st, *m, x, g->logits);
            nl++; bytes += (double)m->rb * m->nrows;
        }
        CK(cudaStreamEndCapture(g->st, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphLaunch(ge, g->st));
        CK(cudaEventRecord(a, g->st));
        for (int r = 0; r < 5; r++) CK(cudaGraphLaunch(ge, g->st));
        CK(cudaEventRecord(b, g->st)); CK(cudaEventSynchronize(b));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= 5;
        if (!nl) continue;
        printf("%-13s type %2u %6u x %-6u x%2u layers: %7.1f us each, %6.1f GB/s, %.3f ms/token\n", k.name, m0->type, m0->nrows, m0->ncols, nl,
               ms * 1e3 / nl, bytes / (ms * 1e-3) / 1e9, ms * (k.off == OFF(hc_attn_down) || k.off == OFF(hc_attn_up) ? 2 : (k.off == OFF(sh_gate) ? 2 : 1)));
        tot_ms += ms * (k.off == OFF(hc_attn_down) || k.off == OFF(hc_attn_up) || k.off == OFF(sh_gate) ? 2 : 1);
        tot_b += bytes * (k.off == OFF(hc_attn_down) || k.off == OFF(hc_attn_up) || k.off == OFF(sh_gate) ? 2 : 1);
    }
    {
        CK(cudaEventRecord(a, g->st));
        for (int r = 0; r < 5; r++) mv(g->st, g->output, x, g->logits);
        CK(cudaEventRecord(b, g->st)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ms /= 5;
        printf("%-13s type %2u %6u x %-6u     : %7.1f us, %6.1f GB/s\n", "output", g->output.type, g->output.nrows, g->output.ncols, ms * 1e3,
               (double)g->output.rb * g->output.nrows / (ms * 1e-3) / 1e9);
        tot_ms += ms; tot_b += (double)g->output.rb * g->output.nrows;
    }
    printf("matvec total %.2f ms/token for %.2f GB = %.1f GB/s\n", tot_ms, tot_b / 1e9, tot_b / (tot_ms * 1e-3) / 1e9);
}

/* ---- VRAM expert cache ---- */
extern "C" uint32_t q4e_gpu_expert_cache(q4e_gpu *g, const uint32_t *order, uint32_t n, uint64_t reserve_bytes) {
    const q4e_config *c = &g->c;
    const q4e_model *m = g->m;
    if (g->graph_ready || g->nslots) return g->nslots;
    const uint32_t E = c->n_embd, F = c->n_ff_exp;
    if (E > 4096 || F > 2048 || E % 256 || F % 256) return 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        const q4e_layer *L = &m->layer[il];
        const uint32_t gt = m->layer[0].gate_exps.type;
        const uint32_t dt = m->layer[0].down_exps.type;
        if ((gt != T_IQ4_XS && gt != T_Q4_K) || L->gate_exps.type != gt || L->up_exps.type != gt ||
            (dt != T_Q4_K && dt != T_IQ4_XS) || L->down_exps.type != dt) return 0;
    }
    g->gu_q4k = m->layer[0].gate_exps.type == T_Q4_K;
    g->dn_iq4 = m->layer[0].down_exps.type == T_IQ4_XS;
    g->rb_gu = (uint32_t)m->layer[0].gate_exps.row_bytes;
    g->rb_dn = (uint32_t)m->layer[0].down_exps.row_bytes;
    g->xs_gu = (uint64_t)F * g->rb_gu;
    g->xs_dn = (uint64_t)E * g->rb_dn;
    const uint64_t per = 2 * g->xs_gu + g->xs_dn;
    size_t fr, tot;
    CK(cudaMemGetInfo(&fr, &tot));
    uint64_t avail = fr > reserve_bytes ? fr - reserve_bytes : 0;
    uint32_t ns = (uint32_t)(avail / per);
    if (ns > n) ns = n;
    if (!ns) return 0;
    while (ns && (cudaMalloc((void **)&g->xg, ns * g->xs_gu) != cudaSuccess ||
                  cudaMalloc((void **)&g->xu, ns * g->xs_gu) != cudaSuccess ||
                  cudaMalloc((void **)&g->xdn, ns * g->xs_dn) != cudaSuccess)) {
        cudaGetLastError();
        if (g->xg) cudaFree(g->xg); if (g->xu) cudaFree(g->xu); if (g->xdn) cudaFree(g->xdn);
        g->xg = g->xu = g->xdn = NULL;
        ns = ns * 15 / 16;
    }
    if (!ns) return 0;
    g->vram += ns * per;
    int32_t *lut = (int32_t *)malloc((size_t)c->n_trunk * c->n_expert * sizeof(int32_t));
    for (size_t i = 0; i < (size_t)c->n_trunk * c->n_expert; i++) lut[i] = -1;
    for (uint32_t s = 0; s < ns; s++) {
        const uint32_t il = order[s] / c->n_expert, e = order[s] % c->n_expert;
        const q4e_layer *L = &m->layer[il];
        CK(cudaMemcpy(g->xg + s * g->xs_gu, L->gate_exps.data + (uint64_t)e * g->xs_gu, g->xs_gu, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g->xu + s * g->xs_gu, L->up_exps.data + (uint64_t)e * g->xs_gu, g->xs_gu, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g->xdn + s * g->xs_dn, L->down_exps.data + (uint64_t)e * g->xs_dn, g->xs_dn, cudaMemcpyHostToDevice));
        lut[order[s]] = (int32_t)s;
    }
    CK(cudaMemcpy(g->elut, lut, (size_t)c->n_trunk * c->n_expert * sizeof(int32_t), cudaMemcpyHostToDevice));
    g->hlut = lut;         /* kept: the streamed prefill knows which experts it need not copy */
    g->nslots = ns;
    return ns;
}

/* ---- batched prompt processing (host) ---- */
#define FOR_B for (uint32_t b = 0; b < nb; b++)
#define VEC(field) do { FOR_B { X[b] = V[b]->field; } } while (0)
static void hc_mix_B(q4e_gpu **V, uint32_t nb, size_t norm_off, size_t down_off, size_t up_off, int inj_ffn, uint32_t il) {
    q4e_gpu *g = V[0];
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc;
    const dlayer *d = &g->L[il];
    const float *norm = *(float *const *)((const char *)d + norm_off);
    const dmat &down = *(const dmat *)((const char *)d + down_off), &upm = *(const dmat *)((const char *)d + up_off);
    const float *X[Q4E_BATCH]; float *Y[Q4E_BATCH];
    FOR_B k_grms<<<hc, 256, 0, g->st>>>(V[b]->R, norm, V[b]->xn, E, c->rms_eps);
    FOR_B { X[b] = V[b]->xn; Y[b] = V[b]->lo; }
    mv_b(g->st, down, X, Y, nb);
    FOR_B k_silu_scale<<<(c->hc_rank + 255) / 256, 256, 0, g->st>>>(V[b]->lo, c->hc_rank, 1.0f / hc);
    FOR_B { X[b] = V[b]->lo; Y[b] = V[b]->gate; }
    mv_b(g->st, upm, X, Y, nb);
    FOR_B k_hc_mixed<<<(E + 255) / 256, 256, 0, g->st>>>(V[b]->gate, V[b]->xn, V[b]->lo, V[b]->mixed, inj_ffn ? V[b]->inj_f : V[b]->inj_a, E, hc, c->hc_rank);
}

/* One half, layer il, up to the expert request (plus the shared expert and the VRAM-cached experts). */
static void enq_pre_B(q4e_gpu **V, uint32_t nb, uint32_t il, q4e_xchgB *xc, const int32_t *seqd, const float *ple_src, int snap = 0) {
    q4e_gpu *g = V[0];
    const q4e_config *c = &g->c;
    const dlayer *d = &g->L[il];
    const uint32_t E = c->n_embd, hc = c->n_hc, K = c->n_expert_used, Fs = c->n_ff_shexp;
    const float *X[Q4E_BATCH]; float *Y[Q4E_BATCH];
#define MVB(W, xf, yf) do { FOR_B { X[b] = V[b]->xf; Y[b] = V[b]->yf; } mv_b(g->st, W, X, Y, nb); } while (0)
    const int cached = g->nslots && il < c->n_trunk;
    if (il == c->ple_layer) FOR_B {
        enq_ple(V[b], d, ple_src + (size_t)b * 2048);
        if (snap && b == 0) CK(cudaMemcpyAsync(g->snap_ple, g->ple_hist, (size_t)(c->ple_conv - 1) * c->ple_ngram * E * hc * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
    }
    hc_mix_B(V, nb, offsetof(dlayer, hc_attn_norm), offsetof(dlayer, hc_attn_down), offsetof(dlayer, hc_attn_up), 0, il);
    if (q4e_layer_is_linear(c, il)) {
        const uint32_t Hk = c->lin_k_heads, Hv = c->lin_v_heads, D = c->lin_head_dim;
        const uint32_t k_dim = Hk * D, conv_dim = 2 * k_dim + Hv * D;
        MVB(d->lin_qkvz, mixed, qkvz);
        MVB(d->lin_ba, mixed, ba);
        FOR_B {
            q4e_gpu *v = V[b];
            k_lin_conv<<<(conv_dim + 255) / 256, 256, 0, g->st>>>(v->qkvz, d->lin_hist, d->lin_conv, v->conv, conv_dim, c->lin_conv);
            k_lin_qknorm<<<2 * Hk, 128, 0, g->st>>>(v->conv, D, Hk);
            k_delta<128><<<Hv, 128, 0, g->st>>>(d->lin_state, v->conv, v->conv + k_dim, v->conv + 2 * k_dim, v->ba, d->lin_a, d->lin_dt,
                                                 v->qkvz + conv_dim, d->lin_norm, v->o, Hk, Hv, c->rms_eps);
            if (snap && b == 0) {
                CK(cudaMemcpyAsync(d->snap_state, d->lin_state, (size_t)Hv * D * D * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
                CK(cudaMemcpyAsync(d->snap_hist, d->lin_hist, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
            }
        }
        MVB(d->lin_out, o, blk);
    } else {
        const uint32_t H = c->n_head, Hkv = c->n_head_kv, D = c->head_dim;
        MVB(d->attn_q, mixed, qg);
        MVB(d->attn_k, mixed, kraw);
        MVB(d->attn_v, mixed, vraw);
        MVB(d->idx_q, mixed, qi);
        MVB(d->idx_k, mixed, ikraw);
        const uint32_t kb = c->idx_top_k / c->idx_ratio, maxb = g->cap / c->idx_ratio + 1;
        FOR_B {
            q4e_gpu *v = V[b];
            k_attn_prep<<<H + Hkv, 256, 0, g->st>>>(v->qg, v->kraw, v->vraw, d->attn_qn, d->attn_kn, g->freq, v->tok, v->q, v->agate,
                                                     d->kc, d->vc, H, Hkv, D, c->n_rot / 2, c->rms_eps);
            k_idx_prep<<<c->idx_heads + 1, 128, 0, g->st>>>(v->qi, v->ikraw, d->idx_qn, d->idx_kn, g->freq, v->tok, d->ik, d->bk,
                                                            c->idx_heads, c->idx_head_dim, c->idx_ratio, c->n_rot / 2, c->rms_eps);
            k_idx_score<<<(maxb * 32 + 255) / 256, 256, 0, g->st>>>(v->qi, d->bk, v->tok, v->score, c->idx_heads, c->idx_ratio, kb);
            k_select<<<1, 1024, 0, g->st>>>(v->score, v->tok, v->sel, v->n_sel, c->idx_ratio, kb);
            k_attn<<<dim3(H, ATT_SPLIT), 256, 0, g->st>>>(v->q, v->agate, d->kc, d->vc, v->sel, v->n_sel, v->o, H, Hkv, D);
        }
        MVB(d->attn_out, o, blk);
    }
    FOR_B k_hc_combine<<<(E * hc + 255) / 256, 256, 0, g->st>>>(V[b]->R, V[b]->blk, V[b]->inj_a, E, hc);
    hc_mix_B(V, nb, offsetof(dlayer, hc_ffn_norm), offsetof(dlayer, hc_ffn_down), offsetof(dlayer, hc_ffn_up), 1, il);
    MVB(d->router, mixed, rl);
    FOR_B k_route<<<1, 32, 0, g->st>>>(V[b]->rl, c->n_expert, K, V[b]->ids, V[b]->wts, NULL, V[b]->tok,
                                        cached ? g->elut + il * c->n_expert : NULL, V[b]->gslot);
    bpub P;
    for (uint32_t b = 0; b < Q4E_HALF; b++) {
        const uint32_t bb = b < nb ? b : 0;
        P.x[b] = V[bb]->mixed; P.ids[b] = V[bb]->ids; P.w[b] = V[bb]->wts; P.slot[b] = cached ? V[bb]->gslot : NULL;
    }
    k_publishB<<<nb, 256, 0, g->st>>>(P, xc, E, K);
    k_reqB<<<1, 1, 0, g->st>>>(xc, seqd);
    /* shared expert and the cached routed experts run while the CPU works */
    MVB(d->sh_gate, mixed, sh_g);
    MVB(d->sh_up, mixed, sh_u);
    FOR_B k_silu_mul<<<(Fs + 255) / 256, 256, 0, g->st>>>(V[b]->sh_g, V[b]->sh_u, V[b]->sh_h, Fs);
    MVB(d->sh_down, sh_h, sh_y);
    MVB(d->sh_inp, mixed, sh_s);
    if (cached) FOR_B enq_experts(V[b], il);
#undef MVB
}

/* One half: wait for the CPU experts, finish the layer. */
static void enq_post_B(q4e_gpu **V, uint32_t nb, q4e_xchgB *xc, const int32_t *seqd, int cached = 1) {
    q4e_gpu *g = V[0];
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, K = c->n_expert_used;
    bwait W;
    for (uint32_t b = 0; b < Q4E_HALF; b++) {
        const uint32_t bb = b < nb ? b : 0;
        W.routed[b] = V[bb]->routed; W.slot[b] = g->nslots && cached ? V[bb]->gslot : NULL; W.yexp[b] = V[bb]->yexp;
    }
    k_waitB<<<nb, 512, 0, g->st>>>(xc, seqd, W, E, K, g->err);
    FOR_B enq_post(V[b]);
}

static void batch_setup(q4e_gpu *g) {
    if (g->batch_ready) return;
    g->vb[0] = g;
    for (uint32_t b = 1; b < Q4E_BATCH; b++) {
        q4e_gpu *v = (q4e_gpu *)malloc(sizeof(q4e_gpu));
        *v = *g;
        v->vram = 0;
        alloc_acts(v);
        g->vram += v->vram;
        g->vb[b] = v;
    }
    const q4e_config *c = &g->c;
    if (!g->bseqd) g->bseqd = (int32_t *)dalloc(g, 16);   /* shared with the parallel graphs: one counter for q4e_xchgB */
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
    btok T;
    for (uint32_t b = 0; b < Q4E_BATCH; b++) T.t[b] = g->vb[b]->tok;
    k_beginB<<<1, 32, 0, g->st>>>(g->bid, T, g->bseqd);
    for (uint32_t b = 0; b < Q4E_BATCH; b++) enq_embed(g->vb[b]);
    /* pipeline: A0 B0 | wait A0, A1 | wait B0, B1 | ... (A, B: the two halves) */
    q4e_gpu **VA = g->vb, **VB = g->vb + Q4E_HALF;
    q4e_xchgB *XA = g->xbd, *XB = g->xbd + Q4E_MAX_LAYERS;
    const float *PA = &g->bid->ple_emb[0][0], *PB = &g->bid->ple_emb[Q4E_HALF][0];
    enq_pre_B(VA, Q4E_HALF, 0, XA, g->bseqd, PA);
    enq_pre_B(VB, Q4E_HALF, 0, XB, g->bseqd, PB);
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        enq_post_B(VA, Q4E_HALF, XA + il, g->bseqd);
        if (il + 1 < c->n_trunk) enq_pre_B(VA, Q4E_HALF, il + 1, XA + il + 1, g->bseqd, PA);
        enq_post_B(VB, Q4E_HALF, XB + il, g->bseqd);
        if (il + 1 < c->n_trunk) enq_pre_B(VB, Q4E_HALF, il + 1, XB + il + 1, g->bseqd, PB);
    }
    k_doneB<<<1, 1, 0, g->st>>>(g->bid, g->bseqd);
    CK(cudaStreamEndCapture(g->st, &gr));
    CK(cudaGraphInstantiate(&g->graph_b, gr, 0));
    CK(cudaGraphDestroy(gr));
    g->batch_ready = 1;
}

extern "C" q4e_xchgB *q4e_gpu_xchgB(q4e_gpu *g) { return g->xbh; }
extern "C" q4e_batch_in *q4e_gpu_batch_in(q4e_gpu *g) { return g->bih; }
extern "C" int32_t q4e_gpu_batch_launch(q4e_gpu *g) {
    batch_setup(g);
    g->bih->seq = ++g->bseq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (g->bthr) { g->bthr->join(); delete g->bthr; }
    g->bthr = new std::thread([g] { CK(cudaGraphLaunch(g->graph_b, g->st)); });
    return g->bseq;
}
#undef VEC
#undef FOR_B

/* ---- MTP speculative decoding (host) ---- */
static void mtp_views(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd;
    for (uint32_t b = 0; b < Q4E_BATCH; b++) {
        q4e_gpu *v = (q4e_gpu *)malloc(sizeof(q4e_gpu));
        *v = *g;
        v->vram = 0;
        alloc_acts(v);
        v->cat = (float *)dalloc(v, (size_t)c->n_hc * 2 * E * sizeof(float));
        g->vram += v->vram;
        g->vm[b] = v;
    }
}

/* The nextn layer for nb MTP views; src[b]: trunk output feeding token b. */
static void enq_mtp(q4e_gpu *g, uint32_t nb, const float *const *src, int head, const float *save_src) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, HD = E * hc, il = c->n_trunk;
    const dlayer *d = &g->L[il];
    btok T;
    for (uint32_t b = 0; b < Q4E_BATCH; b++) T.t[b] = g->vm[b]->tok;
    k_beginM<<<1, 32, 0, g->st>>>(g->mid, T, nb, (int32_t)g->cap, g->mseqd);
    for (uint32_t b = 0; b < nb; b++) {
        q4e_gpu *v = g->vm[b];
        enq_embed(v);   /* e in every stream of v->R */
        k_grms<<<1, 256, 0, g->st>>>(v->R, d->enorm, v->cat, E, c->rms_eps);
        k_grms<<<1, 256, 0, g->st>>>(src[b], d->hnorm, v->xn, HD, c->rms_eps);
        for (uint32_t s = 0; s < hc; s++) {
            if (s) k_copyf<<<8, 256, 0, g->st>>>(v->cat, v->cat + (size_t)s * 2 * E, E);
            k_copyf<<<8, 256, 0, g->st>>>(v->xn + (size_t)s * E, v->cat + (size_t)s * 2 * E + E, E);
        }
        /* R_s = eh_proj [enorm(e) | hnorm(h)_s] */
        for (uint32_t s = 0; s < hc; s++) mv(g->st, d->eh_proj, v->cat + (size_t)s * 2 * E, v->R + (size_t)s * E);
    }
    if (save_src) CK(cudaMemcpyAsync(g->rsaved, save_src, (size_t)HD * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
    q4e_xchgB *XA = g->xbd + il, *XB = g->xbd + Q4E_MAX_LAYERS + il;
    if (nb <= Q4E_HALF) {
        enq_pre_B(g->vm, nb, il, XA, g->mseqd, NULL);
        enq_post_B(g->vm, nb, XA, g->mseqd, 0);
    } else {
        enq_pre_B(g->vm, Q4E_HALF, il, XA, g->mseqd, NULL);
        enq_pre_B(g->vm + Q4E_HALF, nb - Q4E_HALF, il, XB, g->mseqd, NULL);
        enq_post_B(g->vm, Q4E_HALF, XA, g->mseqd, 0);
        enq_post_B(g->vm + Q4E_HALF, nb - Q4E_HALF, XB, g->mseqd, 0);
    }
    if (head) {
        q4e_gpu *v = g->vm[nb - 1];
        enq_hc_mix(v, d->head_norm, d->head_down, d->head_up, NULL);
        mv(g->st, g->output, v->mixed, g->mlogits, 0, g->draft_rows);
        k_argmax_out<<<1, 1024, 0, g->st>>>(g->mlogits, g->draft_rows, g->moutd);
    }
    k_doneM<<<1, 1, 0, g->st>>>(g->moutd, g->mseqd);
}

static cudaGraphExec_t capture_mtp(q4e_gpu *g, uint32_t nb, const float *const *src, int head, const float *save_src) {
    cudaGraph_t gr; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
    enq_mtp(g, nb, src, head, save_src);
    CK(cudaStreamEndCapture(g->st, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    CK(cudaGraphDestroy(gr));
    return ge;
}

static void mtp_setup(q4e_gpu *g) {
    if (g->mtp_ready) return;
    if (!g->mtp) { fprintf(stderr, "q4e cuda: MTP needs Q4E_MTP=1 when the model is loaded\n"); exit(1); }
    batch_setup(g);
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, HD = E * hc;
    const uint32_t k_dim = c->lin_k_heads * c->lin_head_dim, conv_dim = 2 * k_dim + c->lin_v_heads * c->lin_head_dim;
    mtp_views(g);
    g->rsaved = (float *)dalloc(g, (size_t)HD * sizeof(float));
    g->draft_rows = c->n_vocab < 98304 ? c->n_vocab : 98304;   /* drafts from the first 98,304 tokens (as ds4): 2.5x less head */
    if (getenv("Q4E_MTP_ROWS")) { const uint32_t r = (uint32_t)atoi(getenv("Q4E_MTP_ROWS")); if (r && r < c->n_vocab) g->draft_rows = r; }
    g->mlogits = (float *)dalloc(g, (size_t)c->n_vocab * sizeof(float));
    g->snap_ple = (float *)dalloc(g, (size_t)(c->ple_conv - 1) * c->ple_ngram * HD * sizeof(float));
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        dlayer *d = &g->L[il];
        if (!d->lin_state) continue;
        d->snap_state = (float *)dalloc(g, (size_t)c->lin_v_heads * c->lin_head_dim * c->lin_head_dim * sizeof(float));
        d->snap_hist = (float *)dalloc(g, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float));
    }
    /* verify views: own logits and sample slot for the second token */
    q4e_gpu *v1 = g->vb[1];
    v1->logits = (float *)dalloc(g, (size_t)c->n_vocab * sizeof(float));
    v1->sampled = (int32_t *)dalloc(g, 16);
    g->mseqd = (int32_t *)dalloc(g, 16);
    CK(cudaHostAlloc((void **)&g->mih, sizeof(q4e_mtp_in), 0));
    memset(g->mih, 0, sizeof(q4e_mtp_in));
    g->mid = (q4e_mtp_in *)dalloc(g, sizeof(q4e_mtp_in));
    CK(cudaHostAlloc((void **)&g->mouth, sizeof(q4e_mtp_out), cudaHostAllocMapped));
    memset(g->mouth, 0, sizeof(q4e_mtp_out));
    CK(cudaHostGetDevicePointer((void **)&g->moutd, g->mouth, 0));
    CK(cudaHostAlloc((void **)&g->vouth, 2 * sizeof(q4e_tok_out), cudaHostAllocMapped));
    memset(g->vouth, 0, 2 * sizeof(q4e_tok_out));
    CK(cudaHostGetDevicePointer((void **)&g->voutd, g->vouth, 0));
    CK(cudaDeviceSynchronize());

    /* MTP graphs */
    const float *src[Q4E_BATCH];
    src[0] = g->rsaved;
    for (uint32_t b = 1; b < Q4E_BATCH; b++) src[b] = g->vb[b - 1]->R;
    g->graph_m[Q4E_MTP_FILL16] = capture_mtp(g, Q4E_BATCH, src, 0, g->vb[Q4E_BATCH - 1]->R);
    g->graph_m[Q4E_MTP_FILL1] = capture_mtp(g, 1, src, 0, NULL);
    src[0] = g->R;
    g->graph_m[Q4E_MTP_DRAFT1] = capture_mtp(g, 1, src, 1, NULL);
    src[1] = g->vb[1]->R;
    g->graph_m[Q4E_MTP_DRAFT2] = capture_mtp(g, 2, src, 1, NULL);

    /* verify graph: 2 tokens through the trunk, a head and a sample each */
    {
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
        btok T;
        for (uint32_t b = 0; b < Q4E_BATCH; b++) T.t[b] = g->vb[b]->tok;
        k_beginB<<<1, 32, 0, g->st>>>(g->bid, T, g->bseqd);
        for (uint32_t b = 0; b < 2; b++) enq_embed(g->vb[b]);
        for (uint32_t il = 0; il < c->n_trunk; il++) {
            enq_pre_B(g->vb, 2, il, g->xbd + il, g->bseqd, &g->bid->ple_emb[0][0], 1);
            enq_post_B(g->vb, 2, g->xbd + il, g->bseqd);
        }
        for (uint32_t b = 0; b < 2; b++) {
            q4e_gpu *v = g->vb[b];
            enq_hc_mix(v, g->out_hc_norm, g->out_hc_down, g->out_hc_up, NULL);
            mv(g->st, g->output, v->mixed, v->logits);
            k_sample<<<1, 1024, 0, g->st>>>(v->logits, c->n_vocab, g->ind, v->tok, v->sampled, g->voutd + b, g->seen);
        }
        k_doneB<<<1, 1, 0, g->st>>>(g->bid, g->bseqd);
        CK(cudaStreamEndCapture(g->st, &gr));
        CK(cudaGraphInstantiate(&g->graph_v, gr, 0));
        CK(cudaGraphDestroy(gr));
    }
    g->mtp_ready = 1;
}

static void launch_async(q4e_gpu *g, cudaGraphExec_t ge, const void *h2d_src = NULL, void *h2d_dst = NULL, size_t h2d_n = 0) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (g->bthr) { g->bthr->join(); delete g->bthr; }
    g->bthr = new std::thread([=] {
        if (h2d_n) CK(cudaMemcpyAsync(h2d_dst, h2d_src, h2d_n, cudaMemcpyHostToDevice, g->st));
        CK(cudaGraphLaunch(ge, g->st));
    });
}

extern "C" int q4e_gpu_mtp_ready(const q4e_gpu *g) { return g->mtp; }
extern "C" q4e_mtp_out *q4e_gpu_mtp_out(q4e_gpu *g) { return g->mouth; }
extern "C" q4e_tok_out *q4e_gpu_verify_out(q4e_gpu *g) { return g->vouth; }
extern "C" int32_t q4e_gpu_mtp_launch(q4e_gpu *g, int kind, const int32_t *tokens, int32_t idx0) {
    mtp_setup(g);
    const int nb = kind == Q4E_MTP_FILL16 ? Q4E_BATCH : kind == Q4E_MTP_DRAFT2 ? 2 : 1;
    for (int b = 0; b < nb; b++) g->mih->tokens[b] = tokens[b];
    g->mih->idx0 = idx0;
    g->mseq++;
    launch_async(g, g->graph_m[kind], g->mih, g->mid, sizeof(q4e_mtp_in));
    return g->mseq;
}
extern "C" void q4e_gpu_save_trunk_out(q4e_gpu *g) {
    mtp_setup(g);
    CK(cudaMemcpyAsync(g->rsaved, g->R, (size_t)g->c.n_embd * g->c.n_hc * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
}
extern "C" int32_t q4e_gpu_verify_launch(q4e_gpu *g) {
    mtp_setup(g);
    g->bih->seq = ++g->bseq;
    launch_async(g, g->graph_v);
    return g->bseq;
}
extern "C" void q4e_gpu_spec_restore(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint32_t k_dim = c->lin_k_heads * c->lin_head_dim, conv_dim = 2 * k_dim + c->lin_v_heads * c->lin_head_dim;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        dlayer *d = &g->L[il];
        if (!d->snap_state) continue;
        CK(cudaMemcpyAsync(d->lin_state, d->snap_state, (size_t)c->lin_v_heads * c->lin_head_dim * c->lin_head_dim * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
        CK(cudaMemcpyAsync(d->lin_hist, d->snap_hist, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
    }
    CK(cudaMemcpyAsync(g->ple_hist, g->snap_ple, (size_t)(c->ple_conv - 1) * c->ple_ngram * c->n_embd * c->n_hc * sizeof(float), cudaMemcpyDeviceToDevice, g->st));
}

/* ------------------------------------------------------------------ parallel sequences */

struct pslot {
    float *lin_state[Q4E_MAX_LAYERS], *lin_hist[Q4E_MAX_LAYERS];
    __half *kc[Q4E_MAX_LAYERS], *vc[Q4E_MAX_LAYERS];
    float *ik[Q4E_MAX_LAYERS], *bk[Q4E_MAX_LAYERS];
    float *ple_hist;
    uint8_t *seen;
    q4e_tok_in *inh;               /* slot 0: the engine's own; else its view's */
    kvreg *kv[Q4E_MAX_LAYERS * 2]; int nkv; uint32_t npos;   /* slots >= 1: their own KV reservations */
};
struct ptok { const q4e_tok_in *in[Q4E_PAR_MAX]; dtok *t[Q4E_PAR_MAX]; };

__global__ void k_beginP(ptok P, uint32_t n, int32_t *seqd) {
    const uint32_t b = threadIdx.x;
    if (b == 0) *seqd = *seqd + 1;
    if (b < n) { P.t[b]->token = P.in[b]->token; P.t[b]->pos = P.in[b]->pos; P.t[b]->seq = P.t[b]->seq + 1; }
}
__global__ void k_doneP(q4e_par_done *d, const int32_t *seqd) { __threadfence_system(); d->seq = *seqd; }

static size_t lin_state_bytes(const q4e_config *c) { return (size_t)c->lin_v_heads * c->lin_head_dim * c->lin_head_dim * sizeof(float); }
static size_t lin_hist_bytes(const q4e_config *c) {
    return (size_t)(c->lin_conv - 1) * (2 * c->lin_k_heads + c->lin_v_heads) * c->lin_head_dim * sizeof(float);
}
static size_t ple_hist_bytes(const q4e_config *c) { return (size_t)(c->ple_conv - 1) * c->ple_ngram * c->n_embd * c->n_hc * sizeof(float); }

/* Slot 0 as a pslot: pointers to the engine's own states (its KV reservations stay in g). */
static void slot0(q4e_gpu *g, pslot *p) {
    memset(p, 0, sizeof *p);
    for (uint32_t il = 0; il < g->c.n_trunk; il++) {
        const dlayer *d = &g->L[il];
        p->lin_state[il] = d->lin_state; p->lin_hist[il] = d->lin_hist;
        p->kc[il] = d->kc; p->vc[il] = d->vc; p->ik[il] = d->ik; p->bk[il] = d->bk;
    }
    p->ple_hist = g->ple_hist; p->seen = g->seen; p->inh = g->inh;
}
static pslot *slot_of(q4e_gpu *g, uint32_t k, pslot *tmp) {
    if (k == 0) { slot0(g, tmp); return tmp; }
    return g->ps[k];
}

/* The spans of a slot's state for the first pos positions, in a fixed order (two slots give equal lengths). */
static int pspans(q4e_gpu *g, const pslot *p, uint32_t pos, void **ptr, size_t *len, int max) {
    const q4e_config *c = &g->c;
    int n = 0;
#define SPAN(p_, n_) do { if (n >= max) return -1; ptr[n] = (void *)(p_); len[n] = (size_t)(n_); n++; } while (0)
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        if (p->lin_state[il]) { SPAN(p->lin_state[il], lin_state_bytes(c)); SPAN(p->lin_hist[il], lin_hist_bytes(c)); }
        if (p->kc[il]) {
            SPAN(p->kc[il], (size_t)pos * c->n_head_kv * c->head_dim * sizeof(__half));
            SPAN(p->vc[il], (size_t)pos * c->n_head_kv * c->head_dim * sizeof(__half));
            SPAN(p->ik[il], (size_t)c->idx_ratio * c->idx_head_dim * sizeof(float));
            SPAN(p->bk[il], (size_t)(pos / c->idx_ratio + 1) * c->idx_head_dim * sizeof(float));
        }
    }
    SPAN(p->ple_hist, ple_hist_bytes(c));
    SPAN(p->seen, c->n_vocab);
#undef SPAN
    return n;
}

extern "C" uint32_t q4e_gpu_par_n(const q4e_gpu *g) { return g->npar; }
extern "C" uint64_t q4e_gpu_vram_free(q4e_gpu *g) { (void)g; size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot)); return fr; }

extern "C" void q4e_gpu_par_kv_ensure(q4e_gpu *g, uint32_t k, uint32_t npos) {
    if (k == 0) { q4e_gpu_kv_ensure(g, npos); return; }
    pslot *p = g->ps[k];
    kv_ensure_in(g, p->kv, p->nkv, &p->npos, npos);
}

extern "C" int q4e_gpu_par_init(q4e_gpu *g, uint32_t n) {
    if (g->npar) return g->npar == n ? 0 : -1;
    if (n == 0 || n > Q4E_PAR_MAX || g->mtp) return -1;
    const q4e_config *c = &g->c;
    if (c->n_embd > 2048) return -1;
    const uint64_t v0 = g->vram;
    for (uint32_t k = 1; k <= n; k++) {
        pslot *p = (pslot *)calloc(1, sizeof(pslot));
        for (uint32_t il = 0; il < c->n_trunk; il++) {
            const dlayer *d = &g->L[il];
            if (d->lin_state) {
                p->lin_state[il] = (float *)dalloc(g, lin_state_bytes(c));
                p->lin_hist[il] = (float *)dalloc(g, lin_hist_bytes(c));
            }
            if (d->kc) {
                const size_t kv = (size_t)g->cap * c->n_head_kv * c->head_dim * sizeof(__half);
                const size_t pp = (size_t)c->n_head_kv * c->head_dim * sizeof(__half);
                p->kc[il] = (__half *)kv_reserve_in(g, p->kv, &p->nkv, kv, pp);
                p->vc[il] = (__half *)kv_reserve_in(g, p->kv, &p->nkv, kv, pp);
                p->ik[il] = (float *)dalloc(g, (size_t)c->idx_ratio * c->idx_head_dim * sizeof(float));
                p->bk[il] = (float *)dalloc(g, (size_t)(g->cap / c->idx_ratio + 1) * c->idx_head_dim * sizeof(float));
            }
        }
        p->ple_hist = (float *)dalloc(g, ple_hist_bytes(c));
        p->seen = (uint8_t *)dalloc(g, c->n_vocab);
        /* its view: a copy of the engine with its own activations, sampling and states */
        q4e_gpu *v = (q4e_gpu *)malloc(sizeof(q4e_gpu));
        *v = *g;
        v->vram = 0;
        alloc_acts(v);
        v->logits = (float *)dalloc(v, (size_t)c->n_vocab * sizeof(float));
        v->sampled = (int32_t *)dalloc(v, 16);
        g->vram += v->vram;
        CK(cudaHostAlloc((void **)&v->inh, sizeof(q4e_tok_in), cudaHostAllocMapped));
        memset(v->inh, 0, sizeof(q4e_tok_in));
        CK(cudaHostGetDevicePointer((void **)&v->ind, v->inh, 0));
        CK(cudaHostAlloc((void **)&v->outh, sizeof(q4e_tok_out), cudaHostAllocMapped));
        memset(v->outh, 0, sizeof(q4e_tok_out));
        CK(cudaHostGetDevicePointer((void **)&v->outd, v->outh, 0));
        for (uint32_t il = 0; il < c->n_trunk; il++) {
            dlayer *d = &v->L[il];
            d->lin_state = p->lin_state[il]; d->lin_hist = p->lin_hist[il];
            d->kc = p->kc[il]; d->vc = p->vc[il]; d->ik = p->ik[il]; d->bk = p->bk[il];
        }
        v->ple_hist = p->ple_hist; v->seen = p->seen;
        v->graph_ready = 0; v->batch_ready = 0; v->bthr = NULL; v->npar = 0;
        p->inh = v->inh;
        g->ps[k] = p;
        g->vp[k - 1] = v;
    }
    g->swapbuf = (uint8_t *)dalloc(g, (size_t)16 << 20);
    CK(cudaHostAlloc((void **)&g->pdh, sizeof(q4e_par_done), cudaHostAllocMapped));
    memset(g->pdh, 0, sizeof(q4e_par_done));
    CK(cudaHostGetDevicePointer((void **)&g->pdd, g->pdh, 0));
    if (!g->bseqd) g->bseqd = (int32_t *)dalloc(g, 16);
    CK(cudaDeviceSynchronize());
    g->npar = n;
    fprintf(stderr, "q4e: %u parallel sequence slots, %.1f MB of VRAM (plus their caches as they grow)\n", n,
            (double)(g->vram - v0) / (1 << 20));
    return 0;
}

extern "C" void q4e_gpu_par_swap(q4e_gpu *g, uint32_t i, uint32_t j, uint32_t pos_i, uint32_t pos_j) {
    if (i == j) return;
    const uint32_t m = pos_i > pos_j ? pos_i : pos_j;
    q4e_gpu_par_kv_ensure(g, i, m);
    q4e_gpu_par_kv_ensure(g, j, m);
    pslot ta, tb;
    pslot *a = slot_of(g, i, &ta), *b = slot_of(g, j, &tb);
    enum { MAXS = 8 * Q4E_MAX_LAYERS + 8 };
    void *pa[MAXS], *pb[MAXS]; size_t la[MAXS], lb[MAXS];
    const int na = pspans(g, a, m, pa, la, MAXS), nb = pspans(g, b, m, pb, lb, MAXS);
    if (na < 0 || na != nb) { fprintf(stderr, "q4e cuda: slot swap: state layouts differ\n"); exit(1); }
    const size_t CH = (size_t)16 << 20;
    CK(cudaStreamSynchronize(g->st));
    for (int s = 0; s < na; s++) {
        for (size_t o = 0; o < la[s]; o += CH) {
            const size_t k = la[s] - o < CH ? la[s] - o : CH;
            uint8_t *x = (uint8_t *)pa[s] + o, *y = (uint8_t *)pb[s] + o;
            CK(cudaMemcpyAsync(g->swapbuf, x, k, cudaMemcpyDeviceToDevice, g->st));
            CK(cudaMemcpyAsync(x, y, k, cudaMemcpyDeviceToDevice, g->st));
            CK(cudaMemcpyAsync(y, g->swapbuf, k, cudaMemcpyDeviceToDevice, g->st));
        }
    }
    CK(cudaStreamSynchronize(g->st));
    const float t = a->inh->presence; a->inh->presence = b->inh->presence; b->inh->presence = t;
}

extern "C" void q4e_gpu_par_reset(q4e_gpu *g, uint32_t k) {
    if (k == 0) { q4e_gpu_reset(g); return; }
    const q4e_config *c = &g->c;
    pslot *p = g->ps[k];
    for (uint32_t il = 0; il < c->n_trunk; il++)
        if (p->lin_state[il]) {
            CK(cudaMemsetAsync(p->lin_state[il], 0, lin_state_bytes(c), g->st));
            CK(cudaMemsetAsync(p->lin_hist[il], 0, lin_hist_bytes(c), g->st));
        }
    CK(cudaMemsetAsync(p->ple_hist, 0, ple_hist_bytes(c), g->st));
    CK(cudaStreamSynchronize(g->st));
    kv_trim_in(g, p->kv, p->nkv, &p->npos, 0);
}

extern "C" void q4e_gpu_par_presence(q4e_gpu *g, uint32_t k, float presence, const int32_t *ids, int n) {
    if (k == 0) { q4e_gpu_set_presence(g, presence, ids, n); return; }
    const uint32_t V = g->c.n_vocab;
    uint8_t *h = (uint8_t *)calloc(V, 1);
    for (int i = 0; i < n; i++) if (ids[i] >= 0 && (uint32_t)ids[i] < V) h[ids[i]] = 1;
    CK(cudaStreamSynchronize(g->st));
    CK(cudaMemcpy(g->ps[k]->seen, h, V, cudaMemcpyHostToDevice));
    free(h);
    g->ps[k]->inh->presence = presence;
}

extern "C" q4e_tok_in *q4e_gpu_par_in(q4e_gpu *g, uint32_t k) { return g->ps[k]->inh; }
extern "C" q4e_tok_out *q4e_gpu_par_out(q4e_gpu *g, uint32_t k) { return g->vp[k - 1]->outh; }
extern "C" q4e_par_done *q4e_gpu_par_done(q4e_gpu *g) { return g->pdh; }

/* Rows per half: all rows in one half, so that each trunk matrix is read once for all of them (mv_b batches 2, 4
 * and 8 rows). Q4E_PAR_SPLIT=1: two halves, pipelined (the CPU serves one half's experts while the GPU runs the
 * other), measured slower on an 8 GB laptop card: 2 rows 36 tok/s against 53. */
extern "C" void q4e_gpu_par_halves(const q4e_gpu *g, uint32_t n, uint32_t *na, uint32_t *nb) {
    (void)g;
    static int split = -1;
    if (split < 0) split = getenv("Q4E_PAR_SPLIT") && *getenv("Q4E_PAR_SPLIT") == '1';
    if (n <= 1 || !split) { *na = n; *nb = 0; return; }
    *na = (n + 1) / 2; *nb = n - *na;
}

/* One half, layer il, up to the expert request: as enq_pre_B, with each row's own states. */
static void enq_pre_P(q4e_gpu **V, uint32_t nb, uint32_t il, q4e_xchgB *xc, const int32_t *seqd) {
    q4e_gpu *g = V[0];
    const q4e_config *c = &g->c;
    const dlayer *d = &g->L[il];               /* weights (the same in every view) */
    const uint32_t E = c->n_embd, hc = c->n_hc, K = c->n_expert_used, Fs = c->n_ff_shexp;
    const float *X[Q4E_HALF]; float *Y[Q4E_HALF];
#define ROWS for (uint32_t b = 0; b < nb; b++)
#define MVP(W, xf, yf) do { ROWS { X[b] = V[b]->xf; Y[b] = V[b]->yf; } mv_b(g->st, W, X, Y, nb); } while (0)
    const int cached = g->nslots && il < c->n_trunk;
    if (il == c->ple_layer) ROWS enq_ple(V[b], &V[b]->L[il], &V[b]->ind->ple_emb[0]);
    hc_mix_B(V, nb, offsetof(dlayer, hc_attn_norm), offsetof(dlayer, hc_attn_down), offsetof(dlayer, hc_attn_up), 0, il);
    if (q4e_layer_is_linear(c, il)) {
        const uint32_t Hk = c->lin_k_heads, Hv = c->lin_v_heads, D = c->lin_head_dim;
        const uint32_t k_dim = Hk * D, conv_dim = 2 * k_dim + Hv * D;
        MVP(d->lin_qkvz, mixed, qkvz);
        MVP(d->lin_ba, mixed, ba);
        ROWS {
            q4e_gpu *v = V[b];
            const dlayer *dv = &v->L[il];
            k_lin_conv<<<(conv_dim + 255) / 256, 256, 0, g->st>>>(v->qkvz, dv->lin_hist, d->lin_conv, v->conv, conv_dim, c->lin_conv);
            k_lin_qknorm<<<2 * Hk, 128, 0, g->st>>>(v->conv, D, Hk);
            k_delta<128><<<Hv, 128, 0, g->st>>>(dv->lin_state, v->conv, v->conv + k_dim, v->conv + 2 * k_dim, v->ba, d->lin_a, d->lin_dt,
                                                 v->qkvz + conv_dim, d->lin_norm, v->o, Hk, Hv, c->rms_eps);
        }
        MVP(d->lin_out, o, blk);
    } else {
        const uint32_t H = c->n_head, Hkv = c->n_head_kv, D = c->head_dim;
        MVP(d->attn_q, mixed, qg);
        MVP(d->attn_k, mixed, kraw);
        MVP(d->attn_v, mixed, vraw);
        MVP(d->idx_q, mixed, qi);
        MVP(d->idx_k, mixed, ikraw);
        const uint32_t kb = c->idx_top_k / c->idx_ratio, maxb = g->cap / c->idx_ratio + 1;
        ROWS {
            q4e_gpu *v = V[b];
            const dlayer *dv = &v->L[il];
            k_attn_prep<<<H + Hkv, 256, 0, g->st>>>(v->qg, v->kraw, v->vraw, d->attn_qn, d->attn_kn, g->freq, v->tok, v->q, v->agate,
                                                     dv->kc, dv->vc, H, Hkv, D, c->n_rot / 2, c->rms_eps);
            k_idx_prep<<<c->idx_heads + 1, 128, 0, g->st>>>(v->qi, v->ikraw, d->idx_qn, d->idx_kn, g->freq, v->tok, dv->ik, dv->bk,
                                                            c->idx_heads, c->idx_head_dim, c->idx_ratio, c->n_rot / 2, c->rms_eps);
            k_idx_score<<<(maxb * 32 + 255) / 256, 256, 0, g->st>>>(v->qi, dv->bk, v->tok, v->score, c->idx_heads, c->idx_ratio, kb);
            k_select<<<1, 1024, 0, g->st>>>(v->score, v->tok, v->sel, v->n_sel, c->idx_ratio, kb);
            k_attn<<<dim3(H, ATT_SPLIT), 256, 0, g->st>>>(v->q, v->agate, dv->kc, dv->vc, v->sel, v->n_sel, v->o, H, Hkv, D);
        }
        MVP(d->attn_out, o, blk);
    }
    ROWS k_hc_combine<<<(E * hc + 255) / 256, 256, 0, g->st>>>(V[b]->R, V[b]->blk, V[b]->inj_a, E, hc);
    hc_mix_B(V, nb, offsetof(dlayer, hc_ffn_norm), offsetof(dlayer, hc_ffn_down), offsetof(dlayer, hc_ffn_up), 1, il);
    MVP(d->router, mixed, rl);
    ROWS k_route<<<1, 32, 0, g->st>>>(V[b]->rl, c->n_expert, K, V[b]->ids, V[b]->wts, NULL, V[b]->tok,
                                       cached ? g->elut + il * c->n_expert : NULL, V[b]->gslot);
    bpub P;
    for (uint32_t b = 0; b < Q4E_HALF; b++) {
        const uint32_t bb = b < nb ? b : 0;
        P.x[b] = V[bb]->mixed; P.ids[b] = V[bb]->ids; P.w[b] = V[bb]->wts; P.slot[b] = cached ? V[bb]->gslot : NULL;
    }
    k_publishB<<<nb, 256, 0, g->st>>>(P, xc, E, K);
    k_reqB<<<1, 1, 0, g->st>>>(xc, seqd);
    MVP(d->sh_gate, mixed, sh_g);
    MVP(d->sh_up, mixed, sh_u);
    ROWS k_silu_mul<<<(Fs + 255) / 256, 256, 0, g->st>>>(V[b]->sh_g, V[b]->sh_u, V[b]->sh_h, Fs);
    MVP(d->sh_down, sh_h, sh_y);
    MVP(d->sh_inp, mixed, sh_s);
    if (cached) ROWS enq_experts(V[b], il);
#undef MVP
#undef ROWS
}

static void par_capture(q4e_gpu *g, uint32_t mask) {
    const q4e_config *c = &g->c;
    q4e_gpu *R[Q4E_PAR_MAX];
    uint32_t n = 0;
    for (uint32_t k = 1; k <= g->npar; k++) if (mask >> (k - 1) & 1) R[n++] = g->vp[k - 1];
    uint32_t na, nb;
    q4e_gpu_par_halves(g, n, &na, &nb);
    q4e_gpu **VA = R, **VB = R + na;
    q4e_xchgB *XA = g->xbd, *XB = g->xbd + Q4E_MAX_LAYERS;
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
    ptok P;
    for (uint32_t r = 0; r < Q4E_PAR_MAX; r++) { const uint32_t rr = r < n ? r : 0; P.in[r] = R[rr]->ind; P.t[r] = R[rr]->tok; }
    k_beginP<<<1, 32, 0, g->st>>>(P, n, g->bseqd);
    for (uint32_t r = 0; r < n; r++) enq_embed(R[r]);
    enq_pre_P(VA, na, 0, XA, g->bseqd);
    if (nb) enq_pre_P(VB, nb, 0, XB, g->bseqd);
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        enq_post_B(VA, na, XA + il, g->bseqd);
        if (il + 1 < c->n_trunk) enq_pre_P(VA, na, il + 1, XA + il + 1, g->bseqd);
        if (nb) {
            enq_post_B(VB, nb, XB + il, g->bseqd);
            if (il + 1 < c->n_trunk) enq_pre_P(VB, nb, il + 1, XB + il + 1, g->bseqd);
        }
    }
    /* output head: the vocabulary matrix read once per pair of rows */
    const float *X[Q4E_PAR_MAX]; float *Y[Q4E_PAR_MAX];
    for (uint32_t r = 0; r < n; r++) {
        enq_hc_mix(R[r], g->out_hc_norm, g->out_hc_down, g->out_hc_up, NULL);
        X[r] = R[r]->mixed; Y[r] = R[r]->logits;
    }
    mv_b(g->st, g->output, X, Y, n);
    for (uint32_t r = 0; r < n; r++) {
        q4e_gpu *v = R[r];
        k_sample<<<1, 1024, 0, g->st>>>(v->logits, c->n_vocab, v->ind, v->tok, v->sampled, v->outd, v->seen);
    }
    k_doneP<<<1, 1, 0, g->st>>>(g->pdd, g->bseqd);
    CK(cudaStreamEndCapture(g->st, &gr));
    CK(cudaGraphInstantiate(&g->graph_p[mask], gr, 0));
    CK(cudaGraphDestroy(gr));
}

extern "C" int32_t q4e_gpu_par_launch(q4e_gpu *g, uint32_t mask) {
    if (mask == 0 || mask >= (1u << g->npar)) { fprintf(stderr, "q4e cuda: par_launch: slots %#x of %u\n", mask, g->npar); exit(1); }
    if (!g->graph_p[mask]) par_capture(g, mask);
    ++g->bseq;
    launch_async(g, g->graph_p[mask]);
    return g->bseq;
}

#include "gpu_bb.cuh"
#include "gpu_sp.cuh"
