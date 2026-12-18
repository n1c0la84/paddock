// Nano's trunk on the GPU, single-token kernels called through ctypes on PyTorch's current stream
// (so they are captured by the CUDA graphs of nano_graph.py).
//
// nano_fp8_gemv: y[r] = sum_c W[r,c] x[c], W in FP8 e4m3 with one float scale per 32 consecutive values of a row.
// One warp per row; each lane reads 16 bytes (16 values, half a scale block) at a time.
#include <cuda_fp8.h>
#include <stdint.h>

__global__ void fp8_gemv(const float *__restrict__ x, const uint8_t *__restrict__ q, const float *__restrict__ s,
                         float *__restrict__ y, int R, int C) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= R) return;
    const uint4 *row = (const uint4 *)(q + (size_t)r * C);
    const float *sr = s + (size_t)r * (C / 32);
    float acc = 0.f;
    for (int c = lane; c < C / 16; c += 32) {
        uint4 v = __ldg(row + c);
        const __nv_fp8_e4m3 *b = (const __nv_fp8_e4m3 *)&v;
        const float *xv = xs + c * 16;
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) part += float(b[i]) * xv[i];
        acc += part * __ldg(sr + (c >> 1));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

extern "C" __declspec(dllexport) int nano_fp8_gemv(const float *x, const uint8_t *q, const float *s, float *y, int R, int C,
                                                    void *stream) {
    if (C % 32) return 1;
    const int warps = 8;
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
