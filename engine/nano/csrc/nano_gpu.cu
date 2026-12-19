// Nano's trunk on the GPU, single-token kernels called through ctypes on PyTorch's current stream
// (so they are captured by the CUDA graphs of nano_graph.py).
//
// nano_fp8_gemv: y[r] = sum_c W[r,c] x[c], W in FP8 e4m3 with one bf16 scale per 32 consecutive values of a row.
// One warp per row; each lane reads 16 bytes (16 values, half a scale block) at a time.
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>

__global__ void fp8_gemv(const float *__restrict__ x, const uint8_t *__restrict__ q, const __nv_bfloat16 *__restrict__ s,
                         float *__restrict__ y, int R, int C) {
    extern __shared__ float xs[];
    const int NC = C / 16;                      /* x transposed by 16-value chunks: xs[i * NC + c] = x[16 c + i], */
    for (int i = threadIdx.x; i < C; i += blockDim.x) xs[(i & 15) * NC + (i >> 4)] = x[i];   /* no bank conflicts */
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= R) return;
    const uint4 *row = (const uint4 *)(q + (size_t)r * C);
    const __nv_bfloat16 *sr = s + (size_t)r * (C / 32);
    float acc = 0.f;
#pragma unroll 4
    for (int c = lane; c < NC; c += 32) {
        uint4 v = __ldg(row + c);
        const __nv_fp8_e4m3 *b = (const __nv_fp8_e4m3 *)&v;
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) part += float(b[i]) * xs[i * NC + c];
        acc += part * __bfloat162float(sr[c >> 1]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

extern "C" __declspec(dllexport) int nano_fp8_gemv(const float *x, const uint8_t *q, const __nv_bfloat16 *s, float *y, int R, int C,
                                                    void *stream) {
    if (C % 32) return 1;
    const int warps = C > 4096 ? 32 : 8;       /* a long x fills shared memory: more warps per block keep loads in flight */
    static int big = 0;
    if (!big) { cudaFuncSetAttribute(fp8_gemv, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024); big = 1; }
    fp8_gemv<<<(R + warps - 1) / warps, warps * 32, C * sizeof(float), (cudaStream_t)stream>>>(x, q, s, y, R, C);
    return cudaGetLastError() != cudaSuccess;
}

// nano_moe_gpu: the routed experts of one token that live in VRAM (MXFP4 as released), for one MoE layer.
// ids/wts: the token's 10 choices (int64 ids, float weights); slot[512]: the expert's VRAM slot or -1 (computed on the CPU).
// Per slot: w1 [4096 x 384 bytes] + scales [4096 x 24], w2 [768 x 2048 bytes] + scales [768 x 128]; E8M0 scales.
// h = relu(c tanh(w1 lat / c))^2 per chosen expert, then out[r] = sum_k wts[k] (w2_k h_k)[r] over the experts in VRAM.
__constant__ float E2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e8m0(uint8_t s) { return __int_as_float((int)s << 23); }

__global__ void moe_a(const int64_t *ids, const int *slot, const uint8_t *w1q, const uint8_t *w1s, const float *lat,
                      float *h, float c) {
    const int k = blockIdx.y, sl = slot[ids[k]];
    if (sl < 0) return;
    __shared__ float xs[768], lut[16];
    for (int i = threadIdx.x; i < 768; i += blockDim.x) xs[i] = lat[i];
    if (threadIdx.x < 16) lut[threadIdx.x] = E2M1[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    const uint8_t *row = w1q + ((size_t)sl * 4096 + r) * 384;
    const uint8_t *sc = w1s + ((size_t)sl * 4096 + r) * 24;
    float acc = 0.f;
    for (int b = lane; b < 96; b += 32) {                 // 4 bytes = 8 values per step, 4 steps per scale block
        uint32_t v = __ldg((const unsigned int *)row + b);
        const float *xv = xs + b * 8;
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            uint32_t by = (v >> (8 * i)) & 255;
            part += lut[by & 15] * xv[2 * i] + lut[by >> 4] * xv[2 * i + 1];
        }
        acc += part * e8m0(sc[b >> 2]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        float t = c * tanhf(acc / c);
        t = t > 0.f ? t : 0.f;
        h[k * 4096 + r] = t * t;
    }
}

__global__ void moe_b(const int64_t *ids, const float *wts, const int *slot, const uint8_t *w2q, const uint8_t *w2s,
                      const float *h, float *out) {
    const int k = blockIdx.y, sl = slot[ids[k]];
    if (sl < 0) return;
    __shared__ float lut[16], hs[4096];
    if (threadIdx.x < 16) lut[threadIdx.x] = E2M1[threadIdx.x];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) hs[i] = h[k * 4096 + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = blockIdx.x * 32 + warp; r < blockIdx.x * 32 + 32; r += 8) {
        const uint8_t *row = w2q + ((size_t)sl * 768 + r) * 2048;
        const uint8_t *sc = w2s + ((size_t)sl * 768 + r) * 128;
        float part = 0.f;
        for (int b = lane; b < 128; b += 32) {            // 16 bytes = 32 values = one scale block
            uint4 v = __ldg((const uint4 *)row + b);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            const float *xv = hs + b * 32;
            float p = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    uint32_t by = (w[j] >> (8 * i)) & 255;
                    p += lut[by & 15] * xv[8 * j + 2 * i] + lut[by >> 4] * xv[8 * j + 2 * i + 1];
                }
            part += p * e8m0(sc[b]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
        if (lane == 0) atomicAdd(out + r, part * wts[k]);
    }
}

extern "C" __declspec(dllexport) int nano_moe_gpu(const int64_t *ids, const float *wts, const int *slot, int topk,
                                                   const uint8_t *w1q, const uint8_t *w1s, const uint8_t *w2q, const uint8_t *w2s,
                                                   const float *lat, float *h, float *out, float c, void *stream) {
    cudaStream_t st = (cudaStream_t)stream;
    moe_a<<<dim3(4096 / 8, topk), 256, 0, st>>>(ids, slot, w1q, w1s, lat, h, c);
    cudaMemsetAsync(out, 0, 768 * sizeof(float), st);
    moe_b<<<dim3(768 / 32, topk), 256, 0, st>>>(ids, wts, slot, w2q, w2s, h, out);
    return cudaGetLastError() != cudaSuccess;
}

// nano_gdp_scan: the GDP recurrence over T tokens for every head (prefill), as nano_gen.Gen.gdp's loop:
//   S *= exp(g[t,h]); for j < N: r = v[t,h,j] - S k[t,h,j]; S += beta[t,h,j] r k[t,h,j]^T;  out[t,h] = S q[t,h] / sqrt(K)
// S [H, V=64, K=128] in and out (float32). One block of 256 threads per head: thread = (row v, quarter of K).
__global__ void gdp_scan(float *S, const float *q, const float *k, const float *v, const float *g, const float *beta,
                         float *out, int T, int H, int N) {
    const int h = blockIdx.x, tid = threadIdx.x, row = tid >> 2, part = tid & 3;
    __shared__ float ks[128], vs[64], qs[128], bs[8];
    float s[32];
    float *Sh = S + ((size_t)h * 64 + row) * 128 + part * 32;
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = Sh[i];
    const float inv = rsqrtf(128.f);
    for (int t = 0; t < T; t++) {
        const float d = __expf(g[t * H + h]);
#pragma unroll
        for (int i = 0; i < 32; i++) s[i] *= d;
        for (int j = 0; j < N; j++) {
            __syncthreads();
            const size_t base = (size_t)(t * H + h) * N + j;
            if (tid < 128) ks[tid] = k[base * 128 + tid];
            else if (tid < 192) vs[tid - 128] = v[base * 64 + tid - 128];
            else if (tid == 192) bs[0] = beta[base];
            __syncthreads();
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i++) dot += s[i] * ks[part * 32 + i];
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            const float c = bs[0] * (vs[row] - dot);
#pragma unroll
            for (int i = 0; i < 32; i++) s[i] += c * ks[part * 32 + i];
        }
        __syncthreads();
        if (tid < 128) qs[tid] = q[(size_t)(t * H + h) * 128 + tid];
        __syncthreads();
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i++) o += s[i] * qs[part * 32 + i];
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (part == 0) out[(size_t)(t * H + h) * 64 + row] = o * inv;
    }
#pragma unroll
    for (int i = 0; i < 32; i++) Sh[i] = s[i];
}

extern "C" __declspec(dllexport) int nano_gdp_scan(float *S, const float *q, const float *k, const float *v, const float *g,
                                                    const float *beta, float *out, int T, int H, int N, void *stream) {
    gdp_scan<<<H, 256, 0, (cudaStream_t)stream>>>(S, q, k, v, g, beta, out, T, H, N);
    return cudaGetLastError() != cudaSuccess;
}

/* ---- one CUDA graph per token: the GPU hands each MoE layer's routing to the CPU through mapped host memory and
 * waits there for the routed experts' sum, so the whole token is one launch and the CPU never calls the driver.
 * flags[0] is written by the GPU (layers posted), flags[1] by the CPU (layers answered); both count up forever. */
extern "C" __declspec(dllexport) int nano_mapped_alloc(size_t bytes, void **host, void **dev) {
    if (cudaHostAlloc(host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return -1;
    memset(*host, 0, bytes);
    return cudaHostGetDevicePointer(dev, *host, 0) == cudaSuccess ? 0 : -2;
}

__global__ void k_post(const float *src, float *dst, int n, volatile unsigned *flags, const unsigned *tick, unsigned add) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { flags[0] = *tick + add; __threadfence_system(); }
}

__global__ void k_wait(volatile unsigned *flags, const unsigned *tick, unsigned add, const volatile float *src, float *dst, int n) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned want = *tick + add;
        long long t0 = clock64();      /* at most ~10 s: a CPU that stopped answering must not hang the GPU */
        while ((int)(flags[1] - want) < 0) { __nanosleep(1000); if (clock64() - t0 > 20000000000LL) break; }
        __threadfence_system();
        ok = 1;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

/* tick: a device counter the graph reads (the host advances it by 64 per token before the launch) */
extern "C" __declspec(dllexport) int nano_post(const float *src, float *dst_mapped, int n, unsigned *flags_mapped,
                                               const unsigned *tick, unsigned add, cudaStream_t st) {
    k_post<<<1, 256, 0, st>>>(src, dst_mapped, n, flags_mapped, tick, add);
    return cudaGetLastError() != cudaSuccess;
}

extern "C" __declspec(dllexport) int nano_wait(unsigned *flags_mapped, const unsigned *tick, unsigned add,
                                               const float *src_mapped, float *dst, int n, cudaStream_t st) {
    k_wait<<<1, 256, 0, st>>>(flags_mapped, tick, add, src_mapped, dst, n);
    return cudaGetLastError() != cudaSuccess;
}

/* ==================================================================================================================
 * Fused single-token trunk kernels (nano_one.py, fused program): the residual streams, the projections that share
 * an input in one launch, the GDP mixer around its scan, the router. All float32 arithmetic, as the PyTorch path.
 * ================================================================================================================== */

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float block_sum(float v, float *red) {          /* red: 33 floats of shared memory */
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = l < nw ? red[l] : 0.f;
        t = warp_sum(t);
        if (l == 0) red[32] = t;
    }
    __syncthreads();
    return red[32];
}

/* out = rmsnorm(sum_s rw[s] S[s]) * nw over C values; S [ns][C] */
__global__ void k_read_norm(const float *S, const float *rw, int ns, const float *nw, float eps, float *out, int C) {
    extern __shared__ float xs[];
    __shared__ float red[33];
    float ss = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = 0.f;
        for (int s = 0; s < ns; s++) v += rw[s] * S[(size_t)s * C + c];
        xs[c] = v; ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) out[c] = xs[c] * inv * nw[c];
}

/* S[s] = S[s] ret[s] + U wr[s] */
__global__ void k_write(float *S, const float *U, const float *wr, const float *ret, int ns, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float u = U[c];
    for (int s = 0; s < ns; s++) S[(size_t)s * C + c] = S[(size_t)s * C + c] * ret[s] + u * wr[s];
}

__global__ void k_fill_streams(float *S, const float *x, int ns, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int s = 0; s < ns; s++) S[(size_t)s * C + c] = x[c];
}

/* Several matrices against one input x[C], one launch. seg[i] = {w, scales, y, add, rows | type << 32}: type 0 FP8
 * with a bf16 scale per 32, type 1 float32. Row space: segment after segment, 8 rows (warps) per block.
 * Input transform: act (clamped relu^2 with c), then nw != NULL: rmsnorm with weight nw. */
struct seg_t { const void *w; const __nv_bfloat16 *s; float *y; const float *add; long long rt; };

__global__ void __launch_bounds__(1024) k_gemv_multi(const float *__restrict__ x, int C, const seg_t *__restrict__ seg, int nseg, int act, float c,
                             const float *__restrict__ nw, float eps, int rpw, int total, int q8x) {
    extern __shared__ float xs[];
    __shared__ float red[33];
    __shared__ float lut[16];
    float ss = 0.f;
    const int NB = C / 32, NP = NB + 1;         /* x transposed by 32-value blocks: value i of block b at xs[i*NP + b];
                                                   the pad keeps the two halves of a block in different banks */
#define XT(i) xs[((i) & 31) * NP + ((i) >> 5)]
    if (threadIdx.x < 16) {
        const float L8[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        lut[threadIdx.x] = threadIdx.x < 8 ? L8[threadIdx.x] : -L8[threadIdx.x - 8];
    }
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = x[i];
        if (act) { v = c * tanhf(v / c); v = v > 0.f ? v * v : 0.f; }
        XT(i) = v; ss += v * v;
    }
    if (nw) {
        const float inv = rsqrtf(block_sum(ss, red) / C + eps);
        for (int i = threadIdx.x; i < C; i += blockDim.x) XT(i) = XT(i) * inv * nw[i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    /* int8 copy of x for the e2m1 x int8 path (type 3): per 32-block amax/127, word j of block b at xq[j*NP + b] */
    unsigned *xq = (unsigned *)(xs + 32 * NP);
    float *xsc = (float *)(xq + 8 * NP);
    if (q8x) {
        for (int bb = warp; bb < NB; bb += blockDim.x >> 5) {
            const float v = xs[lane * NP + bb];
            float am = fabsf(v);
            for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const int qv = am > 0.f ? __float2int_rn(v * (127.f / am)) : 0;
            /* gather 4 lanes' bytes into one word */
            unsigned byte = (unsigned)(qv & 0xff) << (8 * (lane & 3));
            byte |= __shfl_xor_sync(0xffffffffu, byte, 1);
            byte |= __shfl_xor_sync(0xffffffffu, byte, 2);
            if ((lane & 3) == 0) xq[(lane >> 2) * NP + bb] = byte;
            if (lane == 0) xsc[bb] = am / 127.f * 0.5f;         /* 0.5: the e2m1 levels are stored doubled */
        }
        __syncthreads();
    }
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + warp) * rpw;
    for (int rr = 0; rr < rpw; rr++) {
    int r = r0 + rr, k = 0;
    if (r >= total) return;
    for (; k < nseg; k++) {
        const int rows = (int)(seg[k].rt & 0xffffffff);
        if (r < rows) break;
        r -= rows;
    }
    if (k >= nseg) return;
    const int type = (int)(seg[k].rt >> 32);
    float acc = 0.f;
    if (type == 0) {                            /* FP8, a bf16 scale per 32; lane-contiguous 16-byte chunks */
        const uint4 *row = (const uint4 *)((const uint8_t *)seg[k].w + (size_t)r * C);
        const __nv_bfloat16 *sr = seg[k].s + (size_t)r * NB;
#pragma unroll 4
        for (int cc = lane; cc < 2 * NB; cc += 32) {
            const uint4 v = __ldg(row + cc);
            const __nv_fp8_e4m3 *b8 = (const __nv_fp8_e4m3 *)&v;
            const float *xp = xs + (cc & 1) * 16 * NP + (cc >> 1);
            float part = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) part += float(b8[i]) * xp[i * NP];
            acc += part * __bfloat162float(sr[cc >> 1]);
        }
    } else if (type == 2) {                     /* e2m1 codes, 2 per byte, a bf16 scale per 32: 16 B + 2 B per 32 */
        const uint4 *row = (const uint4 *)((const uint8_t *)seg[k].w + (size_t)r * (C / 2));
        const __nv_bfloat16 *sr = seg[k].s + (size_t)r * NB;
#pragma unroll 3
        for (int b = lane; b < NB; b += 32) {
            const uint4 v = __ldg(row + b);
            const unsigned w4[4] = {v.x, v.y, v.z, v.w};
            float part = 0.f;
#pragma unroll
            for (int q = 0; q < 4; q++)
#pragma unroll
                for (int h = 0; h < 8; h++) part += lut[(w4[q] >> (4 * h)) & 15] * xs[(8 * q + h) * NP + b];
            acc += part * __bfloat162float(sr[b]);
        }
    } else if (type == 3) {                     /* e2m1 against the int8 copy of x: prmt decode + dp4a */
        const uint4 *row = (const uint4 *)((const uint8_t *)seg[k].w + (size_t)r * (C / 2));
        const __nv_bfloat16 *sr = seg[k].s + (size_t)r * NB;
#pragma unroll 3
        for (int b = lane; b < NB; b += 32) {
            const uint4 v = __ldg(row + b);
            const unsigned w4[4] = {v.x, v.y, v.z, v.w};
            int sum = 0;
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const unsigned sel = (w4[q >> 1] >> (16 * (q & 1))) & 0xffff, m = sel & 0x7777;
                unsigned pos, neg, sm;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0C080604u), "r"(m));
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0xFDFEFF00u), "r"(0xF4F8FAFCu), "r"(m));
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sm) : "r"(0x7F7F7F7Fu), "r"(0x7F7F7F7Fu), "r"(sel));
                const unsigned M = sm | (sm << 1);                  /* 0xFF where the value is positive */
                sum = __dp4a((int)((pos & M) | (neg & ~M)), (int)xq[q * NP + b], sum);
            }
            acc += (float)sum * __bfloat162float(sr[b]) * xsc[b];
        }
    } else if (type == 5) {                     /* type 3 with a bf16 scale per 16 values (two per block of 32) */
        const uint4 *row = (const uint4 *)((const uint8_t *)seg[k].w + (size_t)r * (C / 2));
        const __nv_bfloat162 *sr = (const __nv_bfloat162 *)(seg[k].s + (size_t)r * (C / 16));
#pragma unroll 3
        for (int b = lane; b < NB; b += 32) {
            const uint4 v = __ldg(row + b);
            const unsigned w4[4] = {v.x, v.y, v.z, v.w};
            int sm2[2] = {0, 0};
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const unsigned sel = (w4[q >> 1] >> (16 * (q & 1))) & 0xffff, m = sel & 0x7777;
                unsigned pos, neg, sm;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0C080604u), "r"(m));
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0xFDFEFF00u), "r"(0xF4F8FAFCu), "r"(m));
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sm) : "r"(0x7F7F7F7Fu), "r"(0x7F7F7F7Fu), "r"(sel));
                const unsigned M = sm | (sm << 1);
                sm2[q >> 2] = __dp4a((int)((pos & M) | (neg & ~M)), (int)xq[q * NP + b], sm2[q >> 2]);
            }
            const float2 s2 = __bfloat1622float2(sr[b]);
            acc += ((float)sm2[0] * s2.x + (float)sm2[1] * s2.y) * xsc[b];
        }
    } else {
        const float4 *row = (const float4 *)((const float *)seg[k].w + (size_t)r * C);
        for (int cc = lane; cc < C / 4; cc += 32) {
            const float4 v = __ldg(row + cc);
            acc += v.x * XT(4 * cc) + v.y * XT(4 * cc + 1) + v.z * XT(4 * cc + 2) + v.w * XT(4 * cc + 3);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) seg[k].y[r] = acc + (seg[k].add ? seg[k].add[r] : 0.f);
    }
#undef XT
}

/* GDP: causal depthwise conv (kernel 4) + silu over the raw q|k|v projections, tails shifted; z and out [ch] */
__global__ void k_gdp_conv(const float *z, float *tails, const float *w, float *out, int ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const float t0 = tails[c], t1 = tails[ch + c], t2 = tails[2 * ch + c], zc = z[c];
    const float v = t0 * w[4 * c] + t1 * w[4 * c + 1] + t2 * w[4 * c + 2] + zc * w[4 * c + 3];
    out[c] = v / (1.f + __expf(-v));
    tails[c] = t1; tails[ch + c] = t2; tails[2 * ch + c] = zc;
}

/* rows of 128 (q: H rows, k: H*N rows) normalized in place; block 0 also makes the decays and the betas */
__global__ void k_gdp_norm(float *q, float *k, int nq, const float *dlog, const float *braw, const float *A_log,
                           const float *dt_bias, float *g, float *beta, int H, int HN) {
    __shared__ float red[33];
    const int r = blockIdx.x;
    float *x = r < nq ? q + (size_t)r * 128 : k + (size_t)(r - nq) * 128;
    const float v = x[threadIdx.x];
    const float n = sqrtf(block_sum(v * v, red));
    x[threadIdx.x] = v / fmaxf(n, 1e-6f);
    if (r == 0) {
        if (threadIdx.x < H) {
            const float t = dlog[threadIdx.x] + dt_bias[threadIdx.x];
            const float sp = t > 20.f ? t : log1pf(expf(t));
            g[threadIdx.x] = -expf(A_log[threadIdx.x]) * sp;
        }
        for (int i = threadIdx.x; i < HN; i += blockDim.x) beta[i] = 1.f / (1.f + expf(-braw[i]));
    }
}

/* o = rmsnorm_head(out * silu(gate)) with weight onw [H*V]; one block of V threads per head */
__global__ void k_gdp_out(const float *out, const float *gate, const float *onw, float eps, float *o, int V) {
    __shared__ float red[33];
    const int h = blockIdx.x, i = h * V + threadIdx.x;
    const float gt = gate[i];
    const float v = out[i] * (gt / (1.f + __expf(-gt)));
    const float inv = rsqrtf(block_sum(v * v, red) / V + eps);
    o[i] = v * inv * onw[i];
}

/* router of one MoE layer and the lookahead of the next one; pack = [ids k | wts k | lat 768 | pred k] (floats) */
__global__ void k_router(const float *logit, const float *bias, const float *nlogit, const float *nbias, const float *lat,
                         int k, float rscale, float *pack, int64_t *ids64, const float *n2logit, const float *n2bias, int kp1) {
    __shared__ float sc[512], sel[512], bv[32];
    __shared__ int bi[32], pick[32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int pass = 0; pass < 3; pass++) {
        if (pass == 2 && !n2logit) break;
        const float *lg = pass == 2 ? n2logit : pass ? nlogit : logit, *bs = pass == 2 ? n2bias : pass ? nbias : bias;
        const float s = 1.f / (1.f + expf(-lg[t]));
        sc[t] = s; sel[t] = s + bs[t];
        __syncthreads();
        const int kk = pass == 1 ? kp1 : k;      /* kp1 = 2k: the next layer's 2k best, the second k in the pred2 slots */
        for (int j = 0; j < kk; j++) {
            float v = sel[t]; int id = t;
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, v, o); const int i2 = __shfl_xor_sync(0xffffffffu, id, o);
                if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
            }
            if (lane == 0) { bv[w] = v; bi[w] = id; }
            __syncthreads();
            if (w == 0) {
                v = lane < 16 ? bv[lane] : -INFINITY; id = lane < 16 ? bi[lane] : 1 << 30;
                for (int o = 16; o; o >>= 1) {
                    const float v2 = __shfl_xor_sync(0xffffffffu, v, o); const int i2 = __shfl_xor_sync(0xffffffffu, id, o);
                    if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
                }
                if (lane == 0) { pick[j] = id; sel[id] = -INFINITY; }
            }
            __syncthreads();
        }
        if (t == 0) {
            if (!pass) {
                float sum = 0.f;
                for (int j = 0; j < k; j++) sum += sc[pick[j]];
                for (int j = 0; j < k; j++) {
                    pack[j] = (float)pick[j]; pack[k + j] = sc[pick[j]] / sum * rscale;
                    if (ids64) ids64[j] = pick[j];
                }
            } else {
                for (int j = 0; j < kk; j++) pack[(pass == 2 ? 3 * k : 2 * k) + 768 + j] = (float)pick[j];
            }
        }
        __syncthreads();
        if (!nlogit) {                         /* no next MoE: the lookahead is this layer's own choice */
            if (t < k) pack[2 * k + 768 + t] = pack[t];
            if (t < k && n2bias) pack[3 * k + 768 + t] = -1.f;
            break;
        }
        if (pass == 1 && !n2logit && n2bias && kp1 <= k && t < k) pack[3 * k + 768 + t] = -1.f;   /* no MoE two ahead */
    }
    for (int i = t; i < 768; i += blockDim.x) pack[2 * k + i] = lat[i];
}

/* e2m1 codes (2 per byte) with a bf16 scale per bs values -> bf16 matrix, for the prefill's batched products */
__global__ void k_fp4_dequant(const uint8_t *p, const __nv_bfloat16 *s, __nv_bfloat16 *out, long long nbytes, int C, int bs) {
    const float L[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nbytes) return;
    const long long v = 2 * i, r = v / C, c = v % C;
    const float sc = __bfloat162float(s[r * (C / bs) + c / bs]);
    const uint8_t b = p[i];
    __nv_bfloat162 o; o.x = __float2bfloat16(L[b & 15] * sc); o.y = __float2bfloat16(L[b >> 4] * sc);
    ((__nv_bfloat162 *)out)[i] = o;
}

#define ST(s) ((cudaStream_t)(s))
extern "C" __declspec(dllexport) int nano_fp4_dequant(const void *p, const void *s, void *out, long long rows, int C, int bs, void *st) {
    const long long nb = rows * C / 2;
    k_fp4_dequant<<<(unsigned)((nb + 255) / 256), 256, 0, ST(st)>>>((const uint8_t *)p, (const __nv_bfloat16 *)s, (__nv_bfloat16 *)out, nb, C, bs);
    return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_read_norm(const float *S, const float *rw, int ns, const float *nw, float eps, float *out, int C, void *s) {
    k_read_norm<<<1, 1024, C * sizeof(float), ST(s)>>>(S, rw, ns, nw, eps, out, C); return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_write(float *S, const float *U, const float *wr, const float *ret, int ns, int C, void *s) {
    k_write<<<(C + 255) / 256, 256, 0, ST(s)>>>(S, U, wr, ret, ns, C); return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_fill_streams(float *S, const float *x, int ns, int C, void *s) {
    k_fill_streams<<<(C + 255) / 256, 256, 0, ST(s)>>>(S, x, ns, C); return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_gemv_multi(const float *x, int C, const void *seg, int nseg, int rows, int act, float c,
                                                     const float *nw, float eps, void *s) {
    static int big = 0;
    if (!big) { cudaFuncSetAttribute(k_gemv_multi, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024); big = 1; }
    static int rpw = 0;
    if (!rpw) rpw = getenv("NANO_RPW") ? atoi(getenv("NANO_RPW")) : 4;
    const int w = C > 4096 ? 32 : 8, per = w * rpw;
    static int q8x = -1;
    if (q8x < 0) q8x = getenv("NANO_FP4X8") ? atoi(getenv("NANO_FP4X8")) : 1;
    const size_t sh = (size_t)(C + 32) * 4 + (q8x ? (size_t)8 * (C / 32 + 1) * 4 + (size_t)(C / 32) * 4 : 0);
    k_gemv_multi<<<(rows + per - 1) / per, w * 32, sh, ST(s)>>>(x, C, (const seg_t *)seg, nseg, act, c, nw, eps, rpw, rows, q8x);
    return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_gdp_conv(const float *z, float *tails, const float *w, float *out, int ch, void *s) {
    k_gdp_conv<<<(ch + 255) / 256, 256, 0, ST(s)>>>(z, tails, w, out, ch); return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_gdp_norm(float *q, float *k, int nq, int nk, const float *dlog, const float *braw, const float *A_log,
                                                   const float *dt_bias, float *g, float *beta, int H, int HN, void *s) {
    k_gdp_norm<<<nq + nk, 128, 0, ST(s)>>>(q, k, nq, dlog, braw, A_log, dt_bias, g, beta, H, HN); return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_gdp_out(const float *out, const float *gate, const float *onw, float eps, float *o, int H, int V, void *s) {
    k_gdp_out<<<H, V, 0, ST(s)>>>(out, gate, onw, eps, o, V); return cudaGetLastError() != cudaSuccess;
}
extern "C" __declspec(dllexport) int nano_router(const float *logit, const float *bias, const float *nlogit, const float *nbias, const float *lat,
                                                 int k, float rscale, float *pack, int64_t *ids64, const float *n2logit,
                                                 const float *n2bias, int kp1, void *s) {
    if (kp1 > 32 || kp1 > 2 * k) return 1;
    k_router<<<1, 512, 0, ST(s)>>>(logit, bias, nlogit, nbias, lat, k, rscale, pack, ids64, n2logit, n2bias, kp1); return cudaGetLastError() != cudaSuccess;
}

/* ---- two-stage head: approximate logits from a 4-bit copy of the head (E2M1 values, one bf16 scale per 32), then
 * the exact FP8 rows for every token whose approximate logit is within `margin` of the largest one. */
__device__ __forceinline__ unsigned f2ord(float f) { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : u | 0x80000000u; }
__device__ __forceinline__ float ord2f(unsigned u) { return __uint_as_float((u & 0x80000000u) ? u & 0x7fffffffu : ~u); }

/* state: [0] max (ordered uint), [1] candidate count */
__global__ void k_head_reset(unsigned *state) { state[0] = 0u; state[1] = 0u; }

/* int4 head (value = (nibble - 8) * scale, bf16 scale per 32, low nibble = even column) against x quantized to int8
 * per 32: two dp4a per 8 values. g_hx: per 32-chunk c, words j = 0..3 even values, 4..7 odd ones, at [j * NC + c],
 * then NC floats (scale), then NC ints (8 * sum of the chunk). */
__device__ int g_hx[10 * 128];

__global__ void k_head_xq(const float *__restrict__ x, int C) {
    const int NC = C / 32;
    float *xsc = (float *)(g_hx + 8 * NC);
    int *xs8 = (int *)(xsc + NC);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int c = warp; c < NC; c += blockDim.x >> 5) {
        const float v = x[32 * c + lane];
        float m = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
        const int qv = __float2int_rn(v * inv);
        int sum = qv;
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const int word = (lane & 1) * 4 + (lane >> 3), byte = (lane & 7) >> 1;
        ((int8_t *)&g_hx[word * NC + c])[byte] = (int8_t)qv;
        if (lane == 0) { xsc[c] = sc; xs8[c] = 8 * sum; }
    }
}

__global__ void k_head4(const uint8_t *__restrict__ q, const __nv_bfloat16 *__restrict__ s, float *__restrict__ y, int R, int C,
                        unsigned *state) {
    extern __shared__ int xw[];
    __shared__ unsigned bmax;
    const int NC = C / 32;
    for (int i = threadIdx.x; i < 10 * NC; i += blockDim.x) xw[i] = g_hx[i];
    if (threadIdx.x == 0) bmax = 0u;
    __syncthreads();
    const float *xsc = (const float *)(xw + 8 * NC);
    const int *xs8 = (const int *)(xsc + NC);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    unsigned mymax = 0u;
    for (int r = blockIdx.x * nw + warp; r < R; r += gridDim.x * nw) {
        const uint4 *row = (const uint4 *)(q + (size_t)r * (C / 2));
        const __nv_bfloat16 *sr = s + (size_t)r * NC;
        float acc = 0.f;
#pragma unroll 3
        for (int c = lane; c < NC; c += 32) {
            const uint4 v = __ldg(row + c);
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
            int d = -xs8[c];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                d = __dp4a((int)(w[k] & 0x0F0F0F0Fu), xw[k * NC + c], d);
                d = __dp4a((int)((w[k] >> 4) & 0x0F0F0F0Fu), xw[(4 + k) * NC + c], d);
            }
            acc += (float)d * xsc[c] * __bfloat162float(sr[c]);
        }
        acc = warp_sum(acc);
        if (lane == 0) { y[r] = acc; mymax = max(mymax, f2ord(acc)); }
    }
    if (lane == 0) atomicMax(&bmax, mymax);
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(state, bmax);
}

__global__ void k_head_pick(const float *y, int R, float margin, unsigned *state, int *cand, int maxc) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    if (y[r] >= ord2f(state[0]) - margin) {
        const unsigned i = atomicAdd(&state[1], 1u);
        if (i < (unsigned)maxc) cand[i] = r;
    }
}

/* exact rows (FP8 head, bf16 scales per 32) for the candidates; one warp per candidate */
__global__ void k_head_exact(const float *__restrict__ x, const uint8_t *__restrict__ q, const __nv_bfloat16 *__restrict__ s,
                             float *__restrict__ y, int C, const unsigned *state, const int *cand, int maxc) {
    extern __shared__ float xs[];
    const int NC = C / 16;
    for (int i = threadIdx.x; i < C; i += blockDim.x) xs[(i & 15) * NC + (i >> 4)] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned n = min(state[1], (unsigned)maxc);
    for (unsigned k = blockIdx.x * (blockDim.x >> 5) + warp; k < n; k += gridDim.x * (blockDim.x >> 5)) {
        const int r = cand[k];
        const uint4 *row = (const uint4 *)(q + (size_t)r * C);
        const __nv_bfloat16 *sr = s + (size_t)r * (C / 32);
        float acc = 0.f;
        for (int c = lane; c < NC; c += 32) {
            uint4 v = __ldg(row + c);
            const __nv_fp8_e4m3 *b = (const __nv_fp8_e4m3 *)&v;
            float part = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) part += float(b[i]) * xs[i * NC + c];
            acc += part * __bfloat162float(sr[c >> 1]);
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}

extern "C" __declspec(dllexport) int nano_head2(const float *x, const uint8_t *q4, const __nv_bfloat16 *s4, const uint8_t *q8,
                                                const __nv_bfloat16 *s8, float *y, int R, int C, float margin, unsigned *state,
                                                int *cand, int maxc, void *st) {
    k_head_reset<<<1, 1, 0, ST(st)>>>(state);
    if (C > 4096) return 1;
    k_head_xq<<<1, 1024, 0, ST(st)>>>(x, C);
    k_head4<<<24 * 8, 256, (C / 32) * 10 * sizeof(int), ST(st)>>>(q4, s4, y, R, C, state);
    k_head_pick<<<(R + 255) / 256, 256, 0, ST(st)>>>(y, R, margin, state, cand, maxc);
    k_head_exact<<<64, 256, C * sizeof(float), ST(st)>>>(x, q8, s8, y, C, state, cand, maxc);
    return cudaGetLastError() != cudaSuccess;
}
