/* Big-batch prompt processing (included at the end of gpu.cu).
 *
 * Q4E_BBN tokens per graph launch in two halves of Q4E_BBH, pipelined with the CPU as the small batches are.
 * Activations are [token][dim] arrays; the trunk matrices go through one GEMM per half:
 *   - Q8_0 / Q5_K / Q6_K: int8 tensor cores (mma.sync m16n8k16 s8). The activations are quantized to int8 per
 *     32 values as on the matvec path; every 16 columns the int32 result is scaled by the weight's sub-block
 *     scale (minus its min term) and by the activation scale, so the arithmetic is the matvec's, reordered;
 *   - float types (router, PLE, indexer): CUDA cores.
 * The recurrences (causal conv, DeltaNet, PLE conv, indexer key pooling) loop over the tokens of a half inside one
 * kernel; everything else runs with the token in blockIdx.y. */

#define BB_NT (Q4E_BBH)              /* tokens per half */

struct bbacts {
    float *R, *xn, *lo, *gate, *mixed, *blk, *inj_a, *inj_f, *ple_emb;
    float *qkvz, *ba, *conv, *o, *qg, *kraw, *vraw, *q, *agate, *qi, *ikraw, *score;
    int32_t *sel, *n_sel;
    float *rl, *sh_g, *sh_u, *sh_h, *sh_y, *sh_s, *wts, *eg, *eu, *yexp;
    int32_t *ids, *gslot;
    float *ple_key, *ple_keyn, *ple_query, *ple_value, *ple_gated, *ple_normed;
    dtok *tok;
    int8_t *xq; float *xd; int32_t *xs;   /* GEMM input, quantized */
    /* strides (floats per token) */
    uint32_t sHD, sLO, sE, sQKVZ, sBA, sCONV, sO, sQG, sKV, sQ, sQI, sSC, sRL, sFS, sEG, sYE;
};

struct bbstate {
    bbacts a;
    q4e_xchgBB *xh, *xd;
    q4e_bb_in *inh, *ind;
    int32_t *seqd, hseq;
    cudaGraphExec_t graph;
    std::thread *thr;
    uint32_t maxc;                    /* largest GEMM input width */
};

/* ---------------------------------------------------------------- GEMM */

/* y[t][r] += nothing: plain store. X quantized per 32 values: xq int8, xd scale, xs sum of every 16 q. */
__global__ void __launch_bounds__(256) k_bbq(const float *X, uint32_t ldx, uint32_t cols, uint32_t n, int8_t *xq, float *xd, int32_t *xs) {
    const uint32_t t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t e = blockIdx.x * 256 + w * 32 + lane;
    if (t >= n || e >= cols) return;
    const float v = X[(uint64_t)t * ldx + e];
    const float m = warp_max(fabsf(v));
    const float id = m > 0.0f ? 127.0f / m : 0.0f;
    const int q = __float2int_rn(v * id);
    xq[(uint64_t)t * cols + e] = (int8_t)q;
    int s = q;
    s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4); s += __shfl_xor_sync(0xffffffffu, s, 8);
    if ((lane & 15) == 0) xs[(uint64_t)t * (cols / 16) + e / 16] = s;
    if (lane == 0) xd[(uint64_t)t * (cols / 32) + e / 32] = m / 127.0f;
}

/* 8 weights from e (a multiple of 8) as int8 plus the scale a and min m of their 16-group: w = a q - m. */
template <int T> __device__ __forceinline__ void deq_i8(const uint8_t *row, uint32_t e, int &v0, int &v1, float &a, float &m);
template <> __device__ __forceinline__ void deq_i8<T_Q8_0>(const uint8_t *row, uint32_t e, int &v0, int &v1, float &a, float &m) {
    const uint8_t *b = row + (e >> 5) * 34;
    const uint16_t *q = (const uint16_t *)(b + 2 + (e & 31));
    v0 = (int)((uint32_t)q[0] | ((uint32_t)q[1] << 16));
    v1 = (int)((uint32_t)q[2] | ((uint32_t)q[3] << 16));
    a = h2f(b); m = 0.0f;
}
template <> __device__ __forceinline__ void deq_i8<T_Q5_K>(const uint8_t *row, uint32_t e, int &v0, int &v1, float &a, float &m) {
    const kq8 k = deckq<T_Q5_K>(row, e); v0 = k.v0; v1 = k.v1; a = k.a; m = k.m;
}
template <> __device__ __forceinline__ void deq_i8<T_Q6_K>(const uint8_t *row, uint32_t e, int &v0, int &v1, float &a, float &m) {
    const kq8 k = deckq<T_Q6_K>(row, e); v0 = k.v0; v1 = k.v1; a = k.a; m = 0.0f;
}

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}

#define TC_M 64
#define TC_N 64
#define TC_NT (TC_N / 8)
#define TC_LD (256 + 16)
/* Y[t][r] = W.row(r) . X[t]: block = 64 rows x 64 tokens, 4 warps of 16 rows x 8 tiles of 8 tokens. */
template <int T> __global__ void __launch_bounds__(128) k_tc(dmat W, const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                                             const int32_t *__restrict__ xs, float *Y, uint32_t ldy, uint32_t n) {
    __shared__ __align__(16) int8_t Ws[TC_M][TC_LD];
    __shared__ __align__(16) int8_t Xs[TC_N][TC_LD];
    __shared__ float Wa[TC_M][16], Wm[TC_M][16], Xd[TC_N][8];
    __shared__ int16_t Xm[TC_N][16];   /* sums of 16 int8: |s| <= 2032 */
    const uint32_t C = W.ncols, r0 = blockIdx.x * TC_M, t0 = blockIdx.y * TC_N;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    float acc[TC_NT][4];
#pragma unroll
    for (int i = 0; i < TC_NT; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (uint32_t kb = 0; kb < C; kb += 256) {
        for (uint32_t i = tid; i < TC_N * 16; i += 128) {
            const uint32_t t = i >> 4, c = (i & 15) * 16;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (t0 + t < n) v = *(const uint4 *)(xq + (uint64_t)(t0 + t) * C + kb + c);
            *(uint4 *)&Xs[t][c] = v;
        }
        for (uint32_t i = tid; i < TC_N * 16; i += 128) {
            const uint32_t t = i >> 4, j = i & 15;
            Xm[t][j] = t0 + t < n ? (int16_t)xs[(uint64_t)(t0 + t) * (C / 16) + kb / 16 + j] : (int16_t)0;
            if (j < 8) Xd[t][j] = t0 + t < n ? xd[(uint64_t)(t0 + t) * (C / 32) + kb / 32 + j] : 0.0f;
        }
        for (uint32_t i = tid; i < TC_M * 32; i += 128) {
            const uint32_t r = i >> 5, ch = i & 31;
            int v0 = 0, v1 = 0; float a = 0.0f, m = 0.0f;
            if (r0 + r < W.nrows) deq_i8<T>(W.d + (uint64_t)(r0 + r) * W.rb, kb + ch * 8, v0, v1, a, m);
            *(int2 *)&Ws[r][ch * 8] = make_int2(v0, v1);
            if (!(ch & 1)) { Wa[r][ch >> 1] = a; Wm[r][ch >> 1] = m; }
        }
        __syncthreads();
        const uint32_t ra = warp * 16 + g, rb = ra + 8;
#pragma unroll 4
        for (uint32_t ks = 0; ks < 16; ks++) {
            const uint32_t kc = ks * 16 + qd * 4;
            const uint32_t a0 = *(const uint32_t *)&Ws[ra][kc], a1 = *(const uint32_t *)&Ws[rb][kc];
            const float wa0 = Wa[ra][ks], wa1 = Wa[rb][ks], wm0 = Wm[ra][ks], wm1 = Wm[rb][ks];
#pragma unroll
            for (int nt = 0; nt < TC_NT; nt++) {
                const uint32_t b0 = *(const uint32_t *)&Xs[nt * 8 + g][kc];
                int c[4] = { 0, 0, 0, 0 };
                mma_s8(c, a0, a1, b0);
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const uint32_t tt = nt * 8 + qd * 2 + j;
                    const float d = Xd[tt][ks >> 1], sm = (float)Xm[tt][ks];
                    acc[nt][j] += d * (wa0 * (float)c[j] - wm0 * sm);
                    acc[nt][2 + j] += d * (wa1 * (float)c[2 + j] - wm1 * sm);
                }
            }
        }
        __syncthreads();
    }
    const uint32_t ra = r0 + warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < TC_NT; nt++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint32_t tt = t0 + nt * 8 + qd * 2 + j;
            if (tt >= n) continue;
            if (ra < W.nrows) Y[(uint64_t)tt * ldy + ra] = acc[nt][j];
            if (ra + 8 < W.nrows) Y[(uint64_t)tt * ldy + ra + 8] = acc[nt][2 + j];
        }
}

/* Float weights: block = 8 rows (one per warp) x 32 tokens (one per lane), X tile in shared memory. */
template <int T> __global__ void __launch_bounds__(256) k_bbf(dmat W, const float *X, uint32_t ldx, float *Y, uint32_t ldy, uint32_t n) {
    __shared__ float Xs[32][257];
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w, t0 = blockIdx.y * 32;
    float acc = 0.0f;
    for (uint32_t kb = 0; kb < W.ncols; kb += 256) {
        for (uint32_t i = threadIdx.x; i < 32 * 256; i += 256) {
            const uint32_t t = i >> 8, k = i & 255;
            Xs[t][k] = t0 + t < n ? X[(uint64_t)(t0 + t) * ldx + kb + k] : 0.0f;
        }
        __syncthreads();
        float v[8];
        if (r < W.nrows) deq8<T>(W.d + (uint64_t)r * W.rb, kb + lane * 8, v);
        else for (int k = 0; k < 8; k++) v[k] = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 32; j++)
#pragma unroll
            for (int k = 0; k < 8; k++) acc += __shfl_sync(0xffffffffu, v[k], j) * Xs[lane][j * 8 + k];
        __syncthreads();
    }
    if (r < W.nrows && t0 + lane < n) Y[(uint64_t)(t0 + lane) * ldy + r] = acc;
}

/* Y[t] = W X[t] for n tokens. */
static void bb_gemm(q4e_gpu *g, const dmat &W, const float *X, uint32_t ldx, float *Y, uint32_t ldy, uint32_t n) {
    bbacts &A = g->bb->a;
    cudaStream_t s = g->st;
    const bool tc = W.type == T_Q8_0 || W.type == T_Q5_K || W.type == T_Q6_K;
    if (tc) {
        k_bbq<<<dim3(W.ncols / 256, n), 256, 0, s>>>(X, ldx, W.ncols, n, A.xq, A.xd, A.xs);
        const dim3 grid((W.nrows + TC_M - 1) / TC_M, (n + TC_N - 1) / TC_N);
        if (W.type == T_Q8_0) k_tc<T_Q8_0><<<grid, 128, 0, s>>>(W, A.xq, A.xd, A.xs, Y, ldy, n);
        else if (W.type == T_Q5_K) k_tc<T_Q5_K><<<grid, 128, 0, s>>>(W, A.xq, A.xd, A.xs, Y, ldy, n);
        else k_tc<T_Q6_K><<<grid, 128, 0, s>>>(W, A.xq, A.xd, A.xs, Y, ldy, n);
        return;
    }
    const dim3 grid((W.nrows + 7) / 8, (n + 31) / 32);
    switch (W.type) {
    case T_F32: k_bbf<T_F32><<<grid, 256, 0, s>>>(W, X, ldx, Y, ldy, n); break;
    case T_F16: k_bbf<T_F16><<<grid, 256, 0, s>>>(W, X, ldx, Y, ldy, n); break;
    case T_BF16: k_bbf<T_BF16><<<grid, 256, 0, s>>>(W, X, ldx, Y, ldy, n); break;
    default: for (uint32_t t = 0; t < n; t++) mv(s, W, X + (uint64_t)t * ldx, Y + (uint64_t)t * ldy); break;
    }
}

/* ---------------------------------------------------------------- batched trunk kernels (token = blockIdx.y) */

__global__ void k_bb_begin(const q4e_bb_in *in, dtok *tok, int32_t *seqd) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b == 0) *seqd = *seqd + 1;
    if (b < Q4E_BBN) { tok[b].token = in->tokens[b]; tok[b].pos = in->pos0 + (int32_t)b; }
}
template <int T> __global__ void k_bb_embed(dmat W, const dtok *t, float *R, uint32_t sR, uint32_t E, uint32_t hc) {
    const uint32_t e = (blockIdx.x * blockDim.x + threadIdx.x) * 8, b = blockIdx.y;
    if (e >= E) return;
    float v[8];
    deq8<T>(W.d + (uint64_t)t[b].token * W.rb, e, v);
    float *r = R + (uint64_t)b * sR;
    for (uint32_t s = 0; s < hc; s++)
        for (int k = 0; k < 8; k++) r[s * E + e + k] = v[k];
}
__global__ void k_bb_grms(const float *x, uint32_t sx, const float *gw, float *out, uint32_t so, uint32_t n, float eps) {
    __shared__ float sh[32];
    const float *xg = x + (uint64_t)blockIdx.y * sx + (uint64_t)blockIdx.x * n;
    float *og = out + (uint64_t)blockIdx.y * so + (uint64_t)blockIdx.x * n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) og[i] = xg[i] * sc * (gw ? gw[(uint64_t)blockIdx.x * n + i] : 1.0f);
}
__global__ void k_bb_silu_scale(float *x, uint32_t sx, uint32_t n, float scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float *v = x + (uint64_t)blockIdx.y * sx;
    if (i < n) v[i] = silu(v[i] * scale);
}
__global__ void k_bb_hc_mixed(const float *gate, const float *xn, uint32_t sHD, const float *lo, uint32_t sLO, float *mixed, uint32_t sE,
                              float *inj, uint32_t E, uint32_t hc, uint32_t rank) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    const float *gt = gate + (uint64_t)b * sHD, *x = xn + (uint64_t)b * sHD;
    if (d < E) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; s++) acc += sigm(gt[s * E + d]) * x[s * E + d];
        mixed[(uint64_t)b * sE + d] = acc / hc;
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < hc) inj[b * 16 + threadIdx.x] = 2.0f * sigm(lo[(uint64_t)b * sLO + rank + threadIdx.x] / hc);
}
__global__ void k_bb_hc_combine(float *R, uint32_t sR, const float *out, uint32_t so, const float *inj, uint32_t E, uint32_t hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i < E * hc) R[(uint64_t)b * sR + i] += inj[b * 16 + i / E] * out[(uint64_t)b * so + i % E];
}
/* Causal conv over the tokens of the half, in order: one thread per channel. */
__global__ void k_bb_lin_conv(const float *qkv, uint32_t sq, float *hist, const float *cw, float *out, uint32_t so, uint32_t C, uint32_t K, uint32_t n) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C || K > 8) return;
    float h[8], w[8];
    for (uint32_t k = 0; k + 1 < K; k++) h[k] = hist[k * C + ch];
    for (uint32_t k = 0; k < K; k++) w[k] = cw[ch * K + k];
    for (uint32_t t = 0; t < n; t++) {
        const float x = qkv[(uint64_t)t * sq + ch];
        float acc = w[K - 1] * x;
        for (uint32_t k = 0; k + 1 < K; k++) acc += w[k] * h[k];
        out[(uint64_t)t * so + ch] = silu(acc);
        for (uint32_t k = 0; k + 2 < K; k++) h[k] = h[k + 1];
        h[K - 2] = x;
    }
    for (uint32_t k = 0; k + 1 < K; k++) hist[k * C + ch] = h[k];
}
__global__ void k_bb_lin_qknorm(float *qk, uint32_t sq, uint32_t D, uint32_t Hk) {
    __shared__ float sh[32];
    float *v = qk + (uint64_t)blockIdx.y * sq + (uint64_t)blockIdx.x * D;
    const float x = threadIdx.x < D ? v[threadIdx.x] : 0.0f;
    const float ss = block_sum<128>(x * x, sh);
    float sc = rsqrtf(ss + 1e-6f);
    if (blockIdx.x < Hk) sc *= rsqrtf((float)D);
    if (threadIdx.x < D) v[threadIdx.x] = x * sc;
}
/* DeltaNet over the tokens of the half: block = value head, the state column stays in registers. */
template <int D> __global__ void __launch_bounds__(D) k_bb_delta(float *state, const float *conv, uint32_t sc_, uint32_t k_dim,
                                                             const float *ba, uint32_t sba, const float *A, const float *dt,
                                                             const float *zb, uint32_t sz, const float *nw, float *o, uint32_t so,
                                                             uint32_t Hk, uint32_t Hv, float eps, uint32_t n) {
    __shared__ float qs[D], ks[D], sh[32];
    const uint32_t j = blockIdx.x, dv = threadIdx.x, kh = j % Hk;
    float *S = state + (uint64_t)j * D * D;
    float s[D];
#pragma unroll
    for (int dk = 0; dk < D; dk++) s[dk] = S[dk * D + dv];
    for (uint32_t t = 0; t < n; t++) {
        const float *cv = conv + (uint64_t)t * sc_;
        const float *bat = ba + (uint64_t)t * sba;
        __syncthreads();
        qs[dv] = cv[kh * D + dv];
        ks[dv] = cv[k_dim + kh * D + dv];
        const float gdec = expf(A[j] * softplus(bat[Hv + j] + dt[j]));
        const float beta = sigm(bat[j]);
        __syncthreads();
        float kv = 0.0f;
#pragma unroll
        for (int dk = 0; dk < D; dk++) { s[dk] *= gdec; kv += s[dk] * ks[dk]; }
        const float delta = (cv[2 * k_dim + j * D + dv] - kv) * beta;
        float acc = 0.0f;
#pragma unroll
        for (int dk = 0; dk < D; dk++) { s[dk] += ks[dk] * delta; acc += s[dk] * qs[dk]; }
        const float ss = block_sum<D>(acc * acc, sh);
        const float scl = rsqrtf(ss / D + eps);
        o[(uint64_t)t * so + j * D + dv] = acc * scl * nw[dv] * sigm(zb[(uint64_t)t * sz + j * D + dv]);
    }
#pragma unroll
    for (int dk = 0; dk < D; dk++) S[dk * D + dv] = s[dk];
}
__global__ void k_bb_attn_prep(const float *qg, uint32_t sqg, const float *kraw, const float *vraw, uint32_t skv, const float *qn, const float *kn,
                               const float *freq, const dtok *tk, float *q, float *gate, uint32_t sq, __half *kc, __half *vc,
                               uint32_t H, uint32_t Hkv, uint32_t D, uint32_t half, float eps) {
    __shared__ float buf[512], sh[32];
    const uint32_t b = blockIdx.x, i = threadIdx.x, t = blockIdx.y;
    const int pos = tk[t].pos;
    const float *qgt = qg + (uint64_t)t * sqg;
    const float *src = b < H ? qgt + (uint64_t)b * 2 * D : kraw + (uint64_t)t * skv + (uint64_t)(b - H) * D;
    const float x = src[i];
    const float ss = block_sum<256>(x * x, sh);
    buf[i] = x * rsqrtf(ss / D + eps) * (b < H ? qn[i] : kn[i]);
    __syncthreads();
    rope_pair(buf, half, freq, pos);
    __syncthreads();
    if (b < H) {
        q[(uint64_t)t * sq + b * D + i] = buf[i];
        gate[(uint64_t)t * sq + b * D + i] = qgt[(uint64_t)b * 2 * D + D + i];
    } else {
        const uint32_t h = b - H;
        kc[((uint64_t)pos * Hkv + h) * D + i] = __float2half(buf[i]);
        vc[((uint64_t)pos * Hkv + h) * D + i] = __float2half(vraw[(uint64_t)t * skv + h * D + i]);
    }
}
/* Indexer queries: rms + rope, one block per (head, token). */
__global__ void k_bb_idx_q(float *qi, uint32_t sqi, const float *qn, const float *freq, const dtok *tk, uint32_t Di, uint32_t half, float eps) {
    __shared__ float buf[256], sh[32];
    const uint32_t b = blockIdx.x, i = threadIdx.x, t = blockIdx.y;
    float *v = qi + (uint64_t)t * sqi + b * Di;
    const float x = v[i];
    const float ss = block_sum<128>(x * x, sh);
    buf[i] = x * rsqrtf(ss / Di + eps) * qn[i];
    __syncthreads();
    rope_pair(buf, half, freq, tk[t].pos);
    __syncthreads();
    v[i] = buf[i];
}
/* Indexer keys of the half, in order: raw keys into the ring, a pooled key per completed block. One block. */
__global__ void k_bb_idx_k(const float *kraw, const float *kn, const float *freq, const dtok *tk, float *ik, float *bk,
                           uint32_t Di, uint32_t ratio, uint32_t half, float eps, uint32_t n) {
    __shared__ float buf[256], sh[32];
    const uint32_t i = threadIdx.x;
    for (uint32_t t = 0; t < n; t++) {
        const int pos = tk[t].pos;
        const float kr = kraw[(uint64_t)t * Di + i];
        ik[(uint64_t)(pos % ratio) * Di + i] = kr;
        if ((uint32_t)(pos + 1) % ratio) continue;          /* uniform across the block: pos is shared */
        const uint32_t blk = (uint32_t)pos / ratio;
        float acc = 0.0f;
        for (uint32_t r = 0; r < ratio; r++) acc += r + 1 == ratio ? kr : ik[(uint64_t)r * Di + i];
        acc /= ratio;
        const float ss = block_sum<128>(acc * acc, sh);
        buf[i] = acc * rsqrtf(ss / Di + eps) * kn[i];
        __syncthreads();
        rope_pair(buf, half, freq, (int)(blk * ratio));
        __syncthreads();
        bk[(uint64_t)blk * Di + i] = buf[i];
        __syncthreads();
    }
}
__global__ void k_bb_idx_score(const float *qi, uint32_t sqi, const float *bk, const dtok *tk, float *score, uint32_t ssc,
                               uint32_t Hi, uint32_t ratio, uint32_t k_blocks) {
    const uint32_t t = blockIdx.y;
    const uint32_t nb = (uint32_t)(tk[t].pos + 1) / ratio;
    if (nb <= k_blocks) return;
    const uint32_t w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= nb) return;
    const float4 kv = *(const float4 *)(bk + (uint64_t)w * 128 + lane * 4);
    const float *q = qi + (uint64_t)t * sqi;
    float sum = 0.0f;
    for (uint32_t h = 0; h < Hi; h++) {
        const float4 qv = *(const float4 *)(q + h * 128 + lane * 4);
        const float d = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
        if (d > 0.0f) sum += d;
    }
    if (lane == 0) score[(uint64_t)t * ssc + w] = sum;
}
__global__ void __launch_bounds__(1024) k_bb_select(const float *score_b, uint32_t ssc, const dtok *tk, int32_t *sel_b, int32_t *n_sel_b,
                                                    uint32_t ratio, uint32_t k_blocks) {
    __shared__ uint32_t cnt_sh[32];
    __shared__ uint32_t scan[1024];
    const uint32_t tt = blockIdx.y;
    const float *score = score_b + (uint64_t)tt * ssc;
    int32_t *sel = sel_b + (uint64_t)tt * ATT_MAX, *n_sel = n_sel_b + tt;
    const uint32_t n_vis = (uint32_t)tk[tt].pos + 1, nb = n_vis / ratio, tid = threadIdx.x;
    if (nb <= k_blocks) {
        for (uint32_t i = tid; i < n_vis; i += 1024) sel[i] = (int32_t)i;
        if (tid == 0) *n_sel = (int32_t)n_vis;
        return;
    }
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
    const uint32_t thr = prefix, need_eq = want;
    const uint32_t per = (nb + 1023) / 1024, b0 = tid * per, b1 = min(nb, b0 + per);
    uint32_t eq = 0;
    for (uint32_t b = b0; b < b1; b++) eq += fkey(score[b]) == thr;
    scan[tid] = eq;
    __syncthreads();
    for (uint32_t o = 1; o < 1024; o <<= 1) { const uint32_t v = tid >= o ? scan[tid - o] : 0; __syncthreads(); scan[tid] += v; __syncthreads(); }
    const uint32_t eq_prefix = scan[tid] - eq;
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
        for (uint32_t tk2 = nb * ratio; tk2 < n_vis; tk2++) sel[o++] = (int32_t)tk2;
        *n_sel = (int32_t)o;
    }
}
__global__ void __launch_bounds__(256) k_bb_attn(const float *q_b, const float *gate_b, uint32_t sq, const __half *kc, const __half *vc,
                                                 const int32_t *sel_b, const int32_t *n_sel_b, float *o_b, uint32_t so, uint32_t H, uint32_t Hkv, uint32_t D) {
    __shared__ float p[ATT_MAX], sh[32], qsh[256];
    const uint32_t h = blockIdx.x, t = blockIdx.y, kvh = h / (H / Hkv), tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float *q = q_b + (uint64_t)t * sq, *gate = gate_b + (uint64_t)t * sq;
    const int32_t *sel = sel_b + (uint64_t)t * ATT_MAX;
    const int n_sel = n_sel_b[t];
    const float scale = rsqrtf((float)D);
    qsh[tid] = q[h * D + tid];
    __syncthreads();
    for (int i = w; i < n_sel; i += 8) {
        const uint4 raw = *(const uint4 *)(kc + ((uint64_t)sel[i] * Hkv + kvh) * D + lane * 8);
        const __half2 *kt = (const __half2 *)&raw;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) { const float2 f = __half22float2(kt[k]); acc += qsh[lane * 8 + 2 * k] * f.x + qsh[lane * 8 + 2 * k + 1] * f.y; }
        acc = warp_sum(acc);
        if (lane == 0) p[i] = acc * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = tid; i < n_sel; i += 256) mx = fmaxf(mx, p[i]);
    mx = block_max<256>(mx, sh);
    float sum = 0.0f;
    for (int i = tid; i < n_sel; i += 256) { const float e = expf(p[i] - mx); p[i] = e; sum += e; }
    sum = block_sum<256>(sum, sh);
    float acc = 0.0f;
    for (int i = 0; i < n_sel; i++) acc += p[i] * __half2float(vc[((uint64_t)sel[i] * Hkv + kvh) * D + tid]);
    o_b[(uint64_t)t * so + h * D + tid] = acc / sum * sigm(gate[h * D + tid]);
}
/* Routing of token blockIdx.x; writes the CPU request (ids, cached as -(id + 1), weights) straight into the slot. */
__global__ void k_bb_route(const float *logits_b, uint32_t sl, uint32_t NE, uint32_t K, int32_t *ids_b, float *w_b, const int32_t *lut,
                           int32_t *gslot_b, q4e_xchgBB *xc) {
    __shared__ float pr[512];
    __shared__ int32_t sel[16];
    const uint32_t lane = threadIdx.x, t = blockIdx.x;
    const float *logits = logits_b + (uint64_t)t * sl;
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
        const float pi = expf(logits[sel[lane]] - mx) / s;
        const int32_t slot = lut ? lut[sel[lane]] : -1;
        ids_b[t * 16 + lane] = sel[lane];
        w_b[t * 16 + lane] = pi / wsum;
        gslot_b[t * 16 + lane] = slot;
        xc->ids[t * Q4E_BBK + lane] = slot >= 0 ? -(sel[lane] + 1) : sel[lane];
        xc->w[t * Q4E_BBK + lane] = pi / wsum;
    }
}
__global__ void k_bb_publish(const float *x, uint32_t sx, q4e_xchgBB *xc, uint32_t E) {
    const uint32_t t = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) xc->x[t][i] = x[(uint64_t)t * sx + i];
    __threadfence_system();
}
__global__ void k_bb_req(q4e_xchgBB *xc, const int32_t *seqd) { __threadfence_system(); xc->req_seq = *seqd; }
__global__ void k_bb_silu_mul(const float *g, const float *u, float *h, uint32_t s, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < n) h[(uint64_t)t * s + i] = silu(g[(uint64_t)t * s + i]) * u[(uint64_t)t * s + i];
}
/* Cached experts, token t = blockIdx.y / K: as k_exp_gu / k_exp_down on that token's rows. */
__global__ void __launch_bounds__(256) k_bb_exp_gu(const uint8_t *gbase, const uint8_t *ubase, uint64_t slot_bytes, uint32_t rb,
                                                   const int32_t *gslot_b, const float *x_b, uint32_t sx, uint32_t E, uint32_t F, uint32_t K,
                                                   float *gout_b, float *uout_b) {
    __shared__ int xq[4096 / 4];
    __shared__ float xd[4096 / 32];
    const uint32_t t = blockIdx.y / K, k = blockIdx.y % K;
    const int32_t slot = gslot_b[t * 16 + k];
    if (slot < 0) return;
    quant_x_smem(x_b + (uint64_t)t * sx, NULL, E, xq, xd);
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    const uint8_t *row = (blockIdx.z ? ubase : gbase) + (uint64_t)slot * slot_bytes + (uint64_t)r * rb;
    const uint32_t ib = lane >> 2, tq = lane & 3;
    float acc = 0.0f;
#pragma unroll 4
    for (uint32_t base = 0; base < E; base += 256) {
        const uint8_t *b = row + (base >> 8) * 136;
        const float d = h2f(b);
        const uint16_t sh = *(const uint16_t *)(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const int2 v = iq4_lookup(*(const uint32_t *)(b + 8 + 16 * ib + 4 * tq));
        const uint32_t e0 = base + 32 * ib + 4 * tq;
        const int dot = __dp4a(v.x, xq[e0 >> 2], __dp4a(v.y, xq[(e0 + 16) >> 2], 0));
        acc += d * (float)(ls - 32) * xd[(base + 32 * ib) >> 5] * (float)dot;
    }
    acc = warp_sum(acc);
    if (lane == 0) (blockIdx.z ? uout_b : gout_b)[((uint64_t)t * K + k) * F + r] = acc;
}
__global__ void __launch_bounds__(256) k_bb_exp_gu_q4k(const uint8_t *gbase, const uint8_t *ubase, uint64_t slot_bytes, uint32_t rb,
                                                       const int32_t *gslot_b, const float *x_b, uint32_t sx, uint32_t E, uint32_t F, uint32_t K,
                                                       float *gout_b, float *uout_b) {
    __shared__ int xq[4096 / 4];
    __shared__ float xd[4096 / 32];
    const uint32_t t = blockIdx.y / K, k = blockIdx.y % K;
    const int32_t slot = gslot_b[t * 16 + k];
    if (slot < 0) return;
    quant_x_smem(x_b + (uint64_t)t * sx, NULL, E, xq, xd);
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    const uint8_t *row = (blockIdx.z ? ubase : gbase) + (uint64_t)slot * slot_bytes + (uint64_t)r * rb;
    const float acc = q4k_row_dot(row, xq, xd, E, lane);
    if (lane == 0) (blockIdx.z ? uout_b : gout_b)[((uint64_t)t * K + k) * F + r] = acc;
}
__global__ void __launch_bounds__(256) k_bb_exp_down(const uint8_t *dbase, uint64_t slot_bytes, uint32_t rb, const int32_t *gslot_b,
                                                     const float *gin_b, const float *uin_b, const float *wts_b, uint32_t E, uint32_t F, uint32_t K, float *y_b, int dn_iq4) {
    __shared__ int xq[2048 / 4];
    __shared__ float xd[2048 / 32];
    const uint32_t t = blockIdx.y / K, k = blockIdx.y % K;
    const int32_t slot = gslot_b[t * 16 + k];
    if (slot < 0) return;
    quant_x_smem(gin_b + ((uint64_t)t * K + k) * F, uin_b + ((uint64_t)t * K + k) * F, F, xq, xd);
    __syncthreads();
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    const uint8_t *row = dbase + (uint64_t)slot * slot_bytes + (uint64_t)r * rb;
    const float acc = dn_iq4 ? iq4xs_row_dot(row, xq, xd, F, lane) : q4k_row_dot(row, xq, xd, F, lane);
    if (lane == 0) y_b[((uint64_t)t * K + k) * E + r] = wts_b[t * 16 + k] * acc;
}
/* routed = CPU answer + cached experts; blk = routed + sigmoid(sg) * shared. One block per token. */
__global__ void k_bb_wait_finish(q4e_xchgBB *xc, const int32_t *seqd, const int32_t *gslot_b, const float *yexp_b, const float *sh_y, uint32_t sE,
                                 const float *sh_s, float *blk, uint32_t E, uint32_t K, int32_t *err) {
    __shared__ int ok;
    __shared__ int any[16];
    const uint32_t t = blockIdx.x;
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        ok = 1;
        const int32_t want = *seqd;
        while (xc->done_seq != want)
            if (clock64() - t0 > 20000000000LL) { ok = 0; *err = 4; break; }
        __threadfence_system();
    }
    if (threadIdx.x < K) any[threadIdx.x] = gslot_b[t * 16 + threadIdx.x] >= 0;
    __syncthreads();
    const float sg = sigm(sh_s[t * 16]);
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        float v = ok ? __ldcv(&xc->y[t][i]) : 0.0f;
        for (uint32_t k = 0; k < K; k++)
            if (any[k]) v += yexp_b[((uint64_t)t * K + k) * E + i];
        blk[(uint64_t)t * sE + i] = v + sg * sh_y[(uint64_t)t * sE + i];
    }
}
__global__ void k_bb_done(q4e_bb_in *in, const int32_t *seqd) { __threadfence_system(); in->done_seq = *seqd; }
/* PLE: gate per (group, token); conv over the tokens in order, one thread per channel. */
__global__ void k_bb_ple_gate(const float *keyn, const float *query, uint32_t sHD, const float *value, uint32_t sE, float *gated, uint32_t E) {
    __shared__ float sh[32];
    const uint32_t s = blockIdx.x, t = blockIdx.y;
    const float *kk = keyn + (uint64_t)t * sHD, *qq = query + (uint64_t)t * sHD;
    float d = 0.0f;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) d += kk[s * E + i] * qq[s * E + i];
    d = block_sum<256>(d, sh);
    float gg = d / sqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(gg), 1e-6f));
    gg = sigm(gg > 0.0f ? mag : (gg < 0.0f ? -mag : 0.0f));
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) gated[(uint64_t)t * sHD + s * E + i] = gg * value[(uint64_t)t * sE + i];
}
__global__ void k_bb_ple_conv(float *R, const float *gated, const float *normed, uint32_t sHD, float *hist, const float *cw,
                              uint32_t C, uint32_t K, uint32_t ng, uint32_t n) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t rows = (K - 1) * ng;
    if (ch >= C || rows > 32 || K > 8) return;
    float h[32], w[8];
    for (uint32_t r = 0; r < rows; r++) h[r] = hist[(uint64_t)r * C + ch];
    for (uint32_t k = 0; k < K; k++) w[k] = cw[ch * K + k];
    for (uint32_t t = 0; t < n; t++) {
        const float nv = normed[(uint64_t)t * sHD + ch];
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t back = (K - 1 - k) * ng;
            acc += w[k] * (back == 0 ? nv : h[rows - back]);
        }
        R[(uint64_t)t * sHD + ch] += gated[(uint64_t)t * sHD + ch] + silu(acc);
        for (uint32_t r = 0; r + 1 < rows; r++) h[r] = h[r + 1];
        h[rows - 1] = nv;
    }
    for (uint32_t r = 0; r < rows; r++) hist[(uint64_t)r * C + ch] = h[r];
}
__global__ void k_bb_copy(const float *src, float *dst, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

/* ---------------------------------------------------------------- host side */

extern "C" int q4e_gpu_bb_ok(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    static int off = -1;
    if (off < 0) { const char *v = getenv("Q4E_NO_BB"); off = v && *v == '1'; }
    return !off && c->n_embd == 2048 && c->n_expert_used <= Q4E_BBK && c->n_expert <= 512 && c->lin_conv <= 8 &&
           (c->ple_conv - 1) * c->ple_ngram <= 32 && c->ple_conv <= 8;
}

static void bb_alloc(q4e_gpu *g) {
    if (g->bb) return;
    const q4e_config *c = &g->c;
    bbstate *s = (bbstate *)calloc(1, sizeof(bbstate));
    g->bb = s;
    bbacts &A = s->a;
    const uint32_t N = Q4E_BBN, E = c->n_embd, hc = c->n_hc, HD = E * hc, cap = g->cap;
    const uint32_t k_dim = c->lin_k_heads * c->lin_head_dim, conv_dim = 2 * k_dim + c->lin_v_heads * c->lin_head_dim;
    A.sHD = HD; A.sLO = c->hc_rank + hc; A.sE = E;
    A.sQKVZ = conv_dim + c->lin_v_heads * c->lin_head_dim; A.sBA = 2 * c->lin_v_heads; A.sCONV = conv_dim;
    A.sO = c->n_head * c->head_dim + c->lin_v_heads * c->lin_head_dim;
    A.sQG = 2 * c->n_head * c->head_dim; A.sKV = c->n_head_kv * c->head_dim; A.sQ = c->n_head * c->head_dim;
    A.sQI = c->idx_heads * c->idx_head_dim; A.sSC = cap / c->idx_ratio + 1; A.sRL = c->n_expert; A.sFS = c->n_ff_shexp;
    A.sEG = c->n_expert_used * c->n_ff_exp; A.sYE = c->n_expert_used * E;
/* Per half (live from the expert request to its answer, while the other half runs): R, inj_f, sh_y, sh_s, yexp,
 * gslot, tok. Everything else is a temporary of one bb_pre / bb_post and is shared by the halves (one stream). */
#define BA(n) (float *)dalloc(g, (size_t)BB_NT * (n) * sizeof(float))
#define BH(n) (float *)dalloc(g, (size_t)N * (n) * sizeof(float))
    A.R = BH(HD); A.xn = BA(HD); A.lo = BA(A.sLO); A.gate = BA(HD); A.mixed = BA(E); A.blk = BA(E);
    A.inj_a = BA(16); A.inj_f = BH(16); A.ple_emb = BA(E);
    A.qkvz = BA(A.sQKVZ); A.ba = BA(A.sBA); A.conv = BA(conv_dim); A.o = BA(A.sO); A.qg = BA(A.sQG);
    A.kraw = BA(A.sKV); A.vraw = BA(A.sKV); A.q = BA(A.sQ); A.agate = BA(A.sQ); A.qi = BA(A.sQI); A.ikraw = BA(c->idx_head_dim);
    A.score = BA(A.sSC);
    A.sel = (int32_t *)dalloc(g, (size_t)BB_NT * ATT_MAX * 4); A.n_sel = (int32_t *)dalloc(g, (size_t)BB_NT * 4);
    A.rl = BA(A.sRL); A.sh_g = BA(A.sFS); A.sh_u = BA(A.sFS); A.sh_h = BA(A.sFS); A.sh_y = BH(E); A.sh_s = BH(16);
    A.wts = BA(16); A.eg = BA(A.sEG); A.eu = BA(A.sEG); A.yexp = BH(A.sYE);
    A.ids = (int32_t *)dalloc(g, (size_t)BB_NT * 16 * 4); A.gslot = (int32_t *)dalloc(g, (size_t)N * 16 * 4);
    CK(cudaMemset(A.gslot, 0xFF, (size_t)N * 16 * 4));
    A.ple_key = BA(HD); A.ple_keyn = BA(HD); A.ple_query = BA(HD); A.ple_value = BA(E); A.ple_gated = BA(HD); A.ple_normed = BA(HD);
#undef BA
#undef BH
    A.tok = (dtok *)dalloc(g, (size_t)N * sizeof(dtok));
    s->maxc = HD > A.sO ? HD : A.sO;
    if (A.sQKVZ > s->maxc) s->maxc = A.sQKVZ;
    if (4096 > s->maxc) s->maxc = 4096;
    A.xq = (int8_t *)dalloc(g, (size_t)BB_NT * s->maxc);
    A.xd = (float *)dalloc(g, (size_t)BB_NT * (s->maxc / 32) * 4);
    A.xs = (int32_t *)dalloc(g, (size_t)BB_NT * (s->maxc / 16) * 4);
    CK(cudaHostAlloc((void **)&s->xh, sizeof(q4e_xchgBB) * 2 * Q4E_MAX_LAYERS, cudaHostAllocMapped));
    memset(s->xh, 0, sizeof(q4e_xchgBB) * 2 * Q4E_MAX_LAYERS);
    CK(cudaHostGetDevicePointer((void **)&s->xd, s->xh, 0));
    CK(cudaHostAlloc((void **)&s->inh, sizeof(q4e_bb_in), cudaHostAllocMapped));
    memset(s->inh, 0, sizeof(q4e_bb_in));
    CK(cudaHostGetDevicePointer((void **)&s->ind, s->inh, 0));
    s->seqd = (int32_t *)dalloc(g, 16);
}

/* Views of the half starting at token t0 (all [token][dim] arrays offset by t0 rows). */
static bbacts bb_half(const bbacts &A, uint32_t t0) {
    bbacts h = A;
#define OFF(f, s) h.f = A.f + (size_t)t0 * (s)
    OFF(R, A.sHD); OFF(inj_f, 16); OFF(sh_y, A.sE); OFF(sh_s, 16); OFF(yexp, A.sYE); OFF(gslot, 16); OFF(tok, 1);
#undef OFF
    return h;
}

static void bb_hc_mix(q4e_gpu *g, const bbacts &h, uint32_t n, const float *norm, const dmat &down, const dmat &upm, float *inj) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc;
    cudaStream_t s = g->st;
    k_bb_grms<<<dim3(hc, n), 256, 0, s>>>(h.R, h.sHD, norm, h.xn, h.sHD, E, c->rms_eps);
    bb_gemm(g, down, h.xn, h.sHD, h.lo, h.sLO, n);
    k_bb_silu_scale<<<dim3((c->hc_rank + 255) / 256, n), 256, 0, s>>>(h.lo, h.sLO, c->hc_rank, 1.0f / hc);
    bb_gemm(g, upm, h.lo, h.sLO, h.gate, h.sHD, n);
    k_bb_hc_mixed<<<dim3((E + 255) / 256, n), 256, 0, s>>>(h.gate, h.xn, h.sHD, h.lo, h.sLO, h.mixed, h.sE, inj, E, hc, c->hc_rank);
}

/* sp: for the streamed prefill (gpu_sp.cuh): the routing goes to h.ids/h.wts only, no CPU request, no cached experts
 * (the routed experts of the whole block run later, grouped). */
static void bb_pre(q4e_gpu *g, const bbacts &h, uint32_t n, uint32_t il, q4e_xchgBB *xc, const float *ple_src, int sp = 0) {
    const q4e_config *c = &g->c;
    const dlayer *d = &g->L[il];
    const uint32_t E = c->n_embd, hc = c->n_hc, HD = E * hc, K = c->n_expert_used, F = c->n_ff_exp;
    cudaStream_t s = g->st;
    if (il == c->ple_layer) {
        k_bb_copy<<<64, 256, 0, s>>>(ple_src, h.ple_emb, n * E);
        bb_gemm(g, d->ple_key, h.ple_emb, h.sE, h.ple_key, h.sHD, n);
        k_bb_grms<<<dim3(hc, n), 256, 0, s>>>(h.ple_key, h.sHD, d->ple_nk, h.ple_keyn, h.sHD, E, c->rms_eps);
        k_bb_grms<<<dim3(hc, n), 256, 0, s>>>(h.R, h.sHD, d->ple_nq, h.ple_query, h.sHD, E, c->rms_eps);
        bb_gemm(g, d->ple_value, h.ple_emb, h.sE, h.ple_value, h.sE, n);
        k_bb_ple_gate<<<dim3(hc, n), 256, 0, s>>>(h.ple_keyn, h.ple_query, h.sHD, h.ple_value, h.sE, h.ple_gated, E);
        k_bb_grms<<<dim3(hc, n), 256, 0, s>>>(h.ple_gated, h.sHD, d->ple_nc, h.ple_normed, h.sHD, E, c->rms_eps);
        k_bb_ple_conv<<<(HD + 127) / 128, 128, 0, s>>>(h.R, h.ple_gated, h.ple_normed, h.sHD, g->ple_hist, d->ple_conv, HD, c->ple_conv, c->ple_ngram, n);
    }
    bb_hc_mix(g, h, n, d->hc_attn_norm, d->hc_attn_down, d->hc_attn_up, h.inj_a);
    if (q4e_layer_is_linear(c, il)) {
        const uint32_t Hk = c->lin_k_heads, Hv = c->lin_v_heads, D = c->lin_head_dim;
        const uint32_t k_dim = Hk * D, conv_dim = 2 * k_dim + Hv * D;
        bb_gemm(g, d->lin_qkvz, h.mixed, h.sE, h.qkvz, h.sQKVZ, n);
        bb_gemm(g, d->lin_ba, h.mixed, h.sE, h.ba, h.sBA, n);
        k_bb_lin_conv<<<(conv_dim + 127) / 128, 128, 0, s>>>(h.qkvz, h.sQKVZ, d->lin_hist, d->lin_conv, h.conv, h.sCONV, conv_dim, c->lin_conv, n);
        k_bb_lin_qknorm<<<dim3(2 * Hk, n), 128, 0, s>>>(h.conv, h.sCONV, D, Hk);
        k_bb_delta<128><<<Hv, 128, 0, s>>>(d->lin_state, h.conv, h.sCONV, k_dim, h.ba, h.sBA, d->lin_a, d->lin_dt, h.qkvz + conv_dim, h.sQKVZ,
                                           d->lin_norm, h.o, h.sO, Hk, Hv, c->rms_eps, n);
        bb_gemm(g, d->lin_out, h.o, h.sO, h.blk, h.sE, n);
    } else {
        const uint32_t H = c->n_head, Hkv = c->n_head_kv, D = c->head_dim;
        bb_gemm(g, d->attn_q, h.mixed, h.sE, h.qg, h.sQG, n);
        bb_gemm(g, d->attn_k, h.mixed, h.sE, h.kraw, h.sKV, n);
        bb_gemm(g, d->attn_v, h.mixed, h.sE, h.vraw, h.sKV, n);
        k_bb_attn_prep<<<dim3(H + Hkv, n), 256, 0, s>>>(h.qg, h.sQG, h.kraw, h.vraw, h.sKV, d->attn_qn, d->attn_kn, g->freq, h.tok, h.q, h.agate, h.sQ,
                                                        d->kc, d->vc, H, Hkv, D, c->n_rot / 2, c->rms_eps);
        bb_gemm(g, d->idx_q, h.mixed, h.sE, h.qi, h.sQI, n);
        bb_gemm(g, d->idx_k, h.mixed, h.sE, h.ikraw, c->idx_head_dim, n);
        k_bb_idx_q<<<dim3(c->idx_heads, n), 128, 0, s>>>(h.qi, h.sQI, d->idx_qn, g->freq, h.tok, c->idx_head_dim, c->n_rot / 2, c->rms_eps);
        k_bb_idx_k<<<1, 128, 0, s>>>(h.ikraw, d->idx_kn, g->freq, h.tok, d->ik, d->bk, c->idx_head_dim, c->idx_ratio, c->n_rot / 2, c->rms_eps, n);
        const uint32_t kb = c->idx_top_k / c->idx_ratio, maxb = g->cap / c->idx_ratio + 1;
        k_bb_idx_score<<<dim3((maxb * 32 + 255) / 256, n), 256, 0, s>>>(h.qi, h.sQI, d->bk, h.tok, h.score, h.sSC, c->idx_heads, c->idx_ratio, kb);
        k_bb_select<<<dim3(1, n), 1024, 0, s>>>(h.score, h.sSC, h.tok, h.sel, h.n_sel, c->idx_ratio, kb);
        k_bb_attn<<<dim3(H, n), 256, 0, s>>>(h.q, h.agate, h.sQ, d->kc, d->vc, h.sel, h.n_sel, h.o, h.sO, H, Hkv, D);
        bb_gemm(g, d->attn_out, h.o, h.sO, h.blk, h.sE, n);
    }
    k_bb_hc_combine<<<dim3((E * hc + 255) / 256, n), 256, 0, s>>>(h.R, h.sHD, h.blk, h.sE, h.inj_a, E, hc);
    bb_hc_mix(g, h, n, d->hc_ffn_norm, d->hc_ffn_down, d->hc_ffn_up, h.inj_f);
    bb_gemm(g, d->router, h.mixed, h.sE, h.rl, h.sRL, n);
    const int cached = !sp && g->nslots && il < c->n_trunk;
    k_bb_route<<<n, 32, 0, s>>>(h.rl, h.sRL, c->n_expert, K, h.ids, h.wts, cached ? g->elut + il * c->n_expert : NULL, h.gslot, xc);
    if (!sp) {
        k_bb_publish<<<n, 256, 0, s>>>(h.mixed, h.sE, xc, E);
        k_bb_req<<<1, 1, 0, s>>>(xc, g->bb->seqd);
    }
    /* shared expert and the cached routed experts run while the CPU works */
    bb_gemm(g, d->sh_gate, h.mixed, h.sE, h.sh_g, h.sFS, n);
    bb_gemm(g, d->sh_up, h.mixed, h.sE, h.sh_u, h.sFS, n);
    k_bb_silu_mul<<<dim3((c->n_ff_shexp + 255) / 256, n), 256, 0, s>>>(h.sh_g, h.sh_u, h.sh_h, h.sFS, c->n_ff_shexp);
    bb_gemm(g, d->sh_down, h.sh_h, h.sFS, h.sh_y, h.sE, n);
    bb_gemm(g, d->sh_inp, h.mixed, h.sE, h.sh_s, 16, n);
    if (cached) {
        if (g->gu_q4k)
            k_bb_exp_gu_q4k<<<dim3(F / 8, K * n, 2), 256, 0, s>>>(g->xg, g->xu, g->xs_gu, g->rb_gu, h.gslot, h.mixed, h.sE, E, F, K, h.eg, h.eu);
        else
            k_bb_exp_gu<<<dim3(F / 8, K * n, 2), 256, 0, s>>>(g->xg, g->xu, g->xs_gu, g->rb_gu, h.gslot, h.mixed, h.sE, E, F, K, h.eg, h.eu);
        k_bb_exp_down<<<dim3(E / 8, K * n), 256, 0, s>>>(g->xdn, g->xs_dn, g->rb_dn, h.gslot, h.eg, h.eu, h.wts, E, F, K, h.yexp, g->dn_iq4);
    }
}

static void bb_post(q4e_gpu *g, const bbacts &h, uint32_t n, uint32_t il, q4e_xchgBB *xc) {
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc, K = c->n_expert_used;
    const int cached = g->nslots && il < c->n_trunk;
    if (!cached) CK(cudaMemsetAsync(h.gslot, 0xFF, (size_t)n * 16 * 4, g->st));
    k_bb_wait_finish<<<n, 512, 0, g->st>>>(xc, g->bb->seqd, h.gslot, h.yexp, h.sh_y, h.sE, h.sh_s, h.blk, E, K, g->err);
    k_bb_hc_combine<<<dim3((E * hc + 255) / 256, n), 256, 0, g->st>>>(h.R, h.sHD, h.blk, h.sE, h.inj_f, E, hc);
}

static void bb_setup(q4e_gpu *g) {
    bb_alloc(g);
    bbstate *s = g->bb;
    if (s->graph) return;
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, H = BB_NT;
    const bbacts &A = s->a;
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(g->st, cudaStreamCaptureModeThreadLocal));
    k_bb_begin<<<(Q4E_BBN + 255) / 256, 256, 0, g->st>>>(s->ind, A.tok, s->seqd);
    {
        const dim3 grid((E / 8 + 255) / 256, Q4E_BBN);
        switch (g->tok_embd.type) {
        case T_Q5_K: k_bb_embed<T_Q5_K><<<grid, 256, 0, g->st>>>(g->tok_embd, A.tok, A.R, A.sHD, E, c->n_hc); break;
        case T_Q6_K: k_bb_embed<T_Q6_K><<<grid, 256, 0, g->st>>>(g->tok_embd, A.tok, A.R, A.sHD, E, c->n_hc); break;
        case T_Q8_0: k_bb_embed<T_Q8_0><<<grid, 256, 0, g->st>>>(g->tok_embd, A.tok, A.R, A.sHD, E, c->n_hc); break;
        case T_BF16: k_bb_embed<T_BF16><<<grid, 256, 0, g->st>>>(g->tok_embd, A.tok, A.R, A.sHD, E, c->n_hc); break;
        case T_F16: k_bb_embed<T_F16><<<grid, 256, 0, g->st>>>(g->tok_embd, A.tok, A.R, A.sHD, E, c->n_hc); break;
        default: k_bb_embed<T_F32><<<grid, 256, 0, g->st>>>(g->tok_embd, A.tok, A.R, A.sHD, E, c->n_hc); break;
        }
    }
    const bbacts HA = bb_half(A, 0), HB = bb_half(A, H);
    q4e_xchgBB *XA = s->xd, *XB = s->xd + Q4E_MAX_LAYERS;
    const float *PA = &s->ind->ple_emb[0][0], *PB = &s->ind->ple_emb[H][0];
    bb_pre(g, HA, H, 0, XA, PA);
    bb_pre(g, HB, H, 0, XB, PB);
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        bb_post(g, HA, H, il, XA + il);
        if (il + 1 < c->n_trunk) bb_pre(g, HA, H, il + 1, XA + il + 1, PA);
        bb_post(g, HB, H, il, XB + il);
        if (il + 1 < c->n_trunk) bb_pre(g, HB, H, il + 1, XB + il + 1, PB);
    }
    k_bb_done<<<1, 1, 0, g->st>>>(s->ind, s->seqd);
    CK(cudaStreamEndCapture(g->st, &gr));
    CK(cudaGraphInstantiate(&s->graph, gr, 0));
    CK(cudaGraphDestroy(gr));
}

extern "C" q4e_xchgBB *q4e_gpu_xchgBB(q4e_gpu *g) { bb_alloc(g); return g->bb->xh; }
extern "C" q4e_bb_in *q4e_gpu_bb_in(q4e_gpu *g) { bb_alloc(g); return g->bb->inh; }
extern "C" int32_t q4e_gpu_bb_launch(q4e_gpu *g) {
    bb_setup(g);
    bbstate *s = g->bb;
    s->inh->seq = ++s->hseq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (s->thr) { s->thr->join(); delete s->thr; }
    s->thr = new std::thread([g, s] { CK(cudaGraphLaunch(s->graph, g->st)); });
    return s->hseq;
}
