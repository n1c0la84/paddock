/* Streamed prefill (included at the end of gpu.cu, after gpu_bb.cuh).
 *
 * Long prompts in blocks of up to SP_MAXN tokens, layer by layer instead of token block by token block: for each
 * layer the trunk of every 128-token piece runs as in the big batches (bb_pre, sub-batches in order, so the
 * recurrences and the KV of the layer see the earlier pieces), then the routed experts of the whole block run on
 * the GPU's tensor cores, grouped by expert, and only then the pieces are finished (bb's combine). The experts that
 * are not in the VRAM cache are copied from RAM over PCIe in chunks of SP_CH experts, two staging buffers
 * alternating on a copy stream, so the copy of one chunk overlaps the GEMMs of the one before (and the next
 * layer's first chunks overlap this layer's trunk). With thousands of tokens per block every expert's weights cross
 * the bus once per layer and serve ~N*K/n_expert tokens: the bus (~12 GB/s on PCIe 4.0 x8) sets the speed, not the
 * CPU. Nothing from the CPU path is needed: the CPU only fills the n-gram (PLE) rows.
 *
 * The sums of the routed experts are accumulated with atomics: results match the other paths to float rounding,
 * not bit for bit. */

#define SP_CH 32                 /* experts per staging chunk */
#define SP_MAXN 4096             /* tokens per block at most */

struct spexp { const uint8_t *w[SP_CH]; };

struct spstate {
    uint32_t N;                  /* block capacity of the buffers now allocated (0: none) */
    float *R, *mixed, *sh_y, *y, *ple, *inj_f, *sh_s, *wts, *pw;
    __half *G, *U;               /* gate and up of the pairs */
    int32_t *ids, *gslot, *tokd, *cnt, *off, *ptok;
    dtok *tok;
    int8_t *xq; float *xd; int32_t *xs;
    int8_t *hq; float *hd; int32_t *hs;     /* silu(g) * u of the pairs, int8 */
    uint8_t *stage[2];
    cudaStream_t cs;
    cudaEvent_t full[2], freed[2];
    float *ple_h; int32_t *tok_h;    /* pinned host: the n-gram rows and tokens of a block */
    q4e_xchgBB *dummy;               /* k_bb_route also writes a CPU request: here it goes nowhere */
    int pinned;                      /* host experts page-locked: 1 yes, -1 could not, 0 not tried */
    uint8_t *hstage[2];              /* pinned host twins of stage[]: the CPU gathers the experts there, then one DMA */
    cudaEvent_t hfreed[2];           /* the DMA out of hstage[i] is done */
    int hstaged;                     /* 1: copies go through hstage (default), 0: straight from pageable RAM */
    uint64_t xs_gu, xs_dn;
    uint32_t rb_gu, rb_dn, tgu, tdn;
};

/* ---------------------------------------------------------------- int8 decoding of the expert types */

template <> __device__ __forceinline__ void deq_i8<T_Q4_K>(const uint8_t *row, uint32_t e, int &v0, int &v1, float &a, float &m) {
    const uint8_t *b = row + (e >> 8) * 144;
    const uint32_t i = e & 255, j = i >> 6, l0 = i & 63, hi = l0 >= 32, ll = l0 & 31, sub = 2 * j + hi;
    int sc, mn;
    scale_min_k4((int)sub, b + 4, sc, mn);
    const uint2 qv = *(const uint2 *)(b + 16 + 32 * j + ll);
    const uint32_t s4 = hi ? 4 : 0;
    v0 = (int)((qv.x >> s4) & 0x0F0F0F0Fu);
    v1 = (int)((qv.y >> s4) & 0x0F0F0F0Fu);
    const float2 dm = __half22float2(*(const __half2 *)b);
    a = dm.x * (float)sc; m = dm.y * (float)mn;
}
template <> __device__ __forceinline__ void deq_i8<T_IQ4_XS>(const uint8_t *row, uint32_t e, int &v0, int &v1, float &a, float &m) {
    const uint8_t *b = row + (e >> 8) * 136;
    const uint32_t ib = (e & 255) >> 5, o = e & 31;
    const uint16_t sh = *(const uint16_t *)(b + 2);
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const uint8_t *q = b + 8 + 16 * ib + (o & 15);
    const int2 l0 = iq4_lookup(*(const uint32_t *)q), l1 = iq4_lookup(*(const uint32_t *)(q + 4));
    v0 = o < 16 ? l0.x : l0.y;
    v1 = o < 16 ? l1.x : l1.y;
    a = h2f(b) * (float)(ls - 32); m = 0.0f;
}

/* ---------------------------------------------------------------- kernels */

__global__ void k_sp_begin(const int32_t *tokd, int32_t pos0, uint32_t n, dtok *tok) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < n) { tok[b].token = tokd[b]; tok[b].pos = pos0 + (int32_t)b; }
}

/* Pairs (token, k) routed to expert blockIdx.x. ids/w are [token][16]. */
__global__ void k_sp_count(const int32_t *ids, uint32_t n, uint32_t K, int32_t *cnt) {
    __shared__ float sh[32];
    const int32_t e = (int32_t)blockIdx.x;
    float c = 0.0f;
    for (uint32_t i = threadIdx.x; i < n * 16; i += blockDim.x)
        if ((i & 15) < K && ids[i] == e) c += 1.0f;
    c = block_sum<256>(c, sh);
    if (threadIdx.x == 0) cnt[e] = (int32_t)c;
}
__global__ void k_sp_scan(const int32_t *cnt, int32_t *off, uint32_t NE) {
    int32_t s = 0;
    for (uint32_t e = 0; e < NE; e++) { off[e] = s; s += cnt[e]; }
    off[NE] = s;
}
/* The pairs of expert blockIdx.x in token order (deterministic): ptok = token, pw = routing weight. */
__global__ void __launch_bounds__(256) k_sp_fill(const int32_t *ids, const float *w, uint32_t n, uint32_t K, const int32_t *off,
                                                 int32_t *ptok, float *pw) {
    __shared__ int32_t wsum[8], base;
    const int32_t e = (int32_t)blockIdx.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    if (tid == 0) base = off[e];
    __syncthreads();
    for (uint32_t i0 = 0; i0 < n * 16; i0 += 256) {
        const uint32_t i = i0 + tid;
        const bool f = i < n * 16 && (i & 15) < K && ids[i] == e;
        const unsigned mk = __ballot_sync(0xffffffffu, f);
        if (lane == 0) wsum[wp] = __popc(mk);
        __syncthreads();
        int32_t pre = base;
        for (uint32_t k = 0; k < wp; k++) pre += wsum[k];
        if (f) {
            const int32_t p = pre + __popc(mk & ((1u << lane) - 1u));
            ptok[p] = (int32_t)(i >> 4);
            pw[p] = w[i];
        }
        __syncthreads();
        if (tid == 0) { int32_t s = 0; for (int k = 0; k < 8; k++) s += wsum[k]; base += s; }
        __syncthreads();
    }
}

/* Grouped expert GEMM, block = 64 rows x TC_N pairs of expert e0 + blockIdx.z (as k_tc). X is int8 per 32 (xq/xd/xs).
 * MODE 0 (gate or up): X rows = the routed tokens (by ptok); Y[p][r] = W.row(r) . X.
 * MODE 1 (down): X rows = the pairs (silu(g) * u, k_sp_hq); Y[ptok[p]][r] += pw[p] * W.row(r) . X (atomics). */
template <int T, int MODE> __global__ void __launch_bounds__(128) k_sp_tc(spexp ex, uint32_t e0, uint32_t rb, uint32_t nrows, uint32_t C,
                                                                          const int32_t *__restrict__ cnt, const int32_t *__restrict__ off,
                                                                          const int32_t *__restrict__ ptok, const float *__restrict__ pw,
                                                                          const int8_t *__restrict__ xq, const float *__restrict__ xd,
                                                                          const int32_t *__restrict__ xs, void *Yv, uint32_t ldy) {
    __shared__ __align__(16) int8_t Ws[TC_M][TC_LD];
    __shared__ __align__(16) int8_t Xs[TC_N][TC_LD];
    __shared__ float Wa[TC_M][16], Wm[TC_M][16], Xd[TC_N][8];
    __shared__ int16_t Xm[TC_N][16];   /* sums of 16 int8: |s| <= 2032 */
    __shared__ int32_t rowsrc[TC_N];
    const uint32_t z = blockIdx.z, e = e0 + z;
    const int32_t ce = cnt[e], tbase = (int32_t)(blockIdx.y * TC_N);
    if (tbase >= ce) return;
    const uint32_t n = (uint32_t)min(ce - tbase, TC_N), p0 = (uint32_t)(off[e] + tbase);
    const uint8_t *Wb = ex.w[z];
    const uint32_t r0 = blockIdx.x * TC_M;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    if (tid < TC_N) rowsrc[tid] = tid < n ? (MODE == 0 ? ptok[p0 + tid] : (int32_t)(p0 + tid)) : -1;
    __syncthreads();
    float acc[TC_NT][4];
#pragma unroll
    for (int i = 0; i < TC_NT; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (uint32_t kb = 0; kb < C; kb += 256) {
        for (uint32_t i = tid; i < TC_N * 16; i += 128) {
            const uint32_t t = i >> 4, c = (i & 15) * 16;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (rowsrc[t] >= 0) v = *(const uint4 *)(xq + (uint64_t)rowsrc[t] * C + kb + c);
            *(uint4 *)&Xs[t][c] = v;
        }
        for (uint32_t i = tid; i < TC_N * 16; i += 128) {
            const uint32_t t = i >> 4, j = i & 15;
            const int32_t src = rowsrc[t];
            Xm[t][j] = src >= 0 ? (int16_t)xs[(uint64_t)src * (C / 16) + kb / 16 + j] : (int16_t)0;
            if (j < 8) Xd[t][j] = src >= 0 ? xd[(uint64_t)src * (C / 32) + kb / 32 + j] : 0.0f;
        }
        for (uint32_t i = tid; i < TC_M * 32; i += 128) {
            const uint32_t r = i >> 5, ch = i & 31;
            int v0 = 0, v1 = 0; float a = 0.0f, m = 0.0f;
            if (r0 + r < nrows) deq_i8<T>(Wb + (uint64_t)(r0 + r) * rb, kb + ch * 8, v0, v1, a, m);
            *(int2 *)&Ws[r][ch * 8] = make_int2(v0, v1);
            if (!(ch & 1)) { Wa[r][ch >> 1] = a; Wm[r][ch >> 1] = m; }
        }
        __syncthreads();
        const uint32_t ra = warp * 16 + g, rb2 = ra + 8;
#pragma unroll 4
        for (uint32_t ks = 0; ks < 16; ks++) {
            const uint32_t kc = ks * 16 + qd * 4;
            const uint32_t a0 = *(const uint32_t *)&Ws[ra][kc], a1 = *(const uint32_t *)&Ws[rb2][kc];
            const float wa0 = Wa[ra][ks], wa1 = Wa[rb2][ks], wm0 = Wm[ra][ks], wm1 = Wm[rb2][ks];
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
            const uint32_t tt = nt * 8 + qd * 2 + j;
            if (tt >= n) continue;
            if (MODE == 0) {
                __half *Y = (__half *)Yv;
                if (ra < nrows) Y[(uint64_t)(p0 + tt) * ldy + ra] = __float2half(acc[nt][j]);
                if (ra + 8 < nrows) Y[(uint64_t)(p0 + tt) * ldy + ra + 8] = __float2half(acc[nt][2 + j]);
            } else {
                const float wt = pw[p0 + tt];
                float *yr = (float *)Yv + (uint64_t)ptok[p0 + tt] * ldy;
                if (ra < nrows) atomicAdd(yr + ra, wt * acc[nt][j]);
                if (ra + 8 < nrows) atomicAdd(yr + ra + 8, wt * acc[nt][2 + j]);
            }
        }
}

/* silu(G) * U of the pairs of experts [e0, e1), quantized per 32 for the down GEMM: one warp per 32-group. */
__global__ void k_sp_hq(const __half *G, const __half *U, const int32_t *off, uint32_t e0, uint32_t e1, uint32_t F,
                        int8_t *hq, float *hd, int32_t *hs) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t lo = (uint32_t)off[e0], hi = (uint32_t)off[e1], gpr = F / 32;
    const uint64_t ng = (uint64_t)(hi - lo) * gpr;
    for (uint64_t gi = (blockIdx.x * (uint64_t)blockDim.x + threadIdx.x) >> 5; gi < ng; gi += (gridDim.x * (uint64_t)blockDim.x) >> 5) {
        const uint64_t p = lo + gi / gpr, j = gi % gpr, o = p * F + j * 32 + lane;
        const float gv = __half2float(G[o]), v = gv / (1.0f + __expf(-gv)) * __half2float(U[o]);
        const float mx = warp_max(fabsf(v));
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        const int q = __float2int_rn(v * id);
        hq[o] = (int8_t)q;
        int sm = q;
        sm += __shfl_xor_sync(0xffffffffu, sm, 1); sm += __shfl_xor_sync(0xffffffffu, sm, 2);
        sm += __shfl_xor_sync(0xffffffffu, sm, 4); sm += __shfl_xor_sync(0xffffffffu, sm, 8);
        if ((lane & 15) == 0) hs[p * (F / 16) + j * 2 + (lane >> 4)] = sm;
        if (lane == 0) hd[p * gpr + j] = mx / 127.0f;
    }
}

/* blk = routed + sigmoid(sg) * shared, one block per token */
__global__ void k_sp_finish(const float *y, const float *sh_y, uint32_t sE, const float *sh_s, float *blk, uint32_t E) {
    const uint32_t t = blockIdx.x;
    const float sg = sigm(sh_s[t * 16]);
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x)
        blk[(uint64_t)t * sE + i] = y[(uint64_t)t * E + i] + sg * sh_y[(uint64_t)t * sE + i];
}

/* ---------------------------------------------------------------- host side */

extern "C" int q4e_gpu_sp_ok(q4e_gpu *g) {
    static int off = -1;
    if (off < 0) { const char *v = getenv("Q4E_NO_SP"); off = v && *v == '1'; }
    if (off || !q4e_gpu_bb_ok(g)) return 0;
    const q4e_config *c = &g->c;
    const q4e_model *m = g->m;
    const uint32_t gt = m->layer[0].gate_exps.type, dt = m->layer[0].down_exps.type;
    if ((gt != T_IQ4_XS && gt != T_Q4_K) || (dt != T_IQ4_XS && dt != T_Q4_K)) return 0;
    if (c->n_ff_exp % 256 || c->n_embd % 256 || c->n_ff_exp % TC_M || c->n_embd % TC_M) return 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        const q4e_layer *L = &m->layer[il];
        if (L->gate_exps.type != gt || L->up_exps.type != gt || L->down_exps.type != dt) return 0;
    }
    return 1;
}

static uint64_t sp_per_token(q4e_gpu *g) {
    const q4e_config *c = &g->c;
    const uint64_t E = c->n_embd, HD = E * c->n_hc, K = c->n_expert_used, F = c->n_ff_exp;
    return 4 * (HD + 3 * E + 16 * 4) + sizeof(dtok) + 4 + 4 + E + E / 8 + E / 4 + K * (4 * F + 8) + K * (F + F / 8 + F / 4);
}

static void sp_free_bufs(spstate *s) {
    void *bufs[] = { s->R, s->mixed, s->sh_y, s->ple, s->inj_f, s->sh_s, s->wts, s->G, s->U, s->pw, s->ids, s->gslot, s->tokd,
                     s->ptok, s->tok, s->xq, s->xd, s->xs, s->hq, s->hd, s->hs, s->stage[0], s->stage[1] };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) if (bufs[i]) cudaFree(bufs[i]);
    if (s->ple_h) cudaFreeHost(s->ple_h);
    if (s->tok_h) cudaFreeHost(s->tok_h);
    s->R = s->mixed = s->sh_y = s->y = s->ple = s->inj_f = s->sh_s = s->wts = s->pw = NULL;
    s->G = s->U = NULL;
    s->ids = s->gslot = s->tokd = s->ptok = NULL;
    s->tok = NULL; s->xq = NULL; s->xd = NULL; s->xs = NULL; s->hq = NULL; s->hd = NULL; s->hs = NULL; s->stage[0] = s->stage[1] = NULL;
    s->ple_h = NULL; s->tok_h = NULL;
    s->N = 0;
}

/* Page-locks the experts in RAM once, so the copies run asynchronously at full bus speed. */
static void sp_pin(q4e_gpu *g, spstate *s) {
    if (s->pinned) return;
    /* off unless asked: page-locking all the experts (~17 GB) passes what Windows lets the GPU map, and the next
     * copies fail with "out of memory"; from pageable RAM the copies still run at ~8.5 GB/s */
    { const char *v = getenv("Q4E_SP_PIN"); if (!v || *v != '1') { s->pinned = -1; return; } }
    const q4e_config *c = &g->c;
    const q4e_model *m = g->m;
    const double t0 = (double)clock() / CLOCKS_PER_SEC;
    s->pinned = 1;
    for (uint32_t il = 0; il < c->n_trunk && s->pinned > 0; il++) {
        const q4e_mat *ms[3] = { &m->layer[il].gate_exps, &m->layer[il].up_exps, &m->layer[il].down_exps };
        for (int k = 0; k < 3; k++) {
            const size_t bytes = (size_t)c->n_expert * (k < 2 ? s->xs_gu : s->xs_dn);
            if (cudaHostRegister((void *)ms[k]->data, bytes, cudaHostRegisterPortable) != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "q4e: cannot page-lock the experts in RAM: the streamed prefill copies them synchronously\n");
                s->pinned = -1;
                break;
            }
        }
    }
    if (s->pinned > 0) fprintf(stderr, "q4e: experts page-locked for the streamed prefill in %.1f s\n", (double)clock() / CLOCKS_PER_SEC - t0);
}

/* Buffers for blocks of up to want tokens, as many as the free VRAM allows (multiple of BB_NT). 0: not now. */
extern "C" uint32_t q4e_gpu_sp_begin(q4e_gpu *g, uint32_t want) {
    if (!q4e_gpu_sp_ok(g)) return 0;
    const q4e_config *c = &g->c;
    const q4e_model *m = g->m;
    bb_alloc(g);
    spstate *s = g->sp;
    if (!s) {
        s = g->sp = (spstate *)calloc(1, sizeof(spstate));
        CK(cudaStreamCreateWithFlags(&s->cs, cudaStreamNonBlocking));
        for (int i = 0; i < 2; i++) { CK(cudaEventCreateWithFlags(&s->full[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&s->freed[i], cudaEventDisableTiming)); }
        CK(cudaMalloc((void **)&s->dummy, sizeof(q4e_xchgBB)));
        CK(cudaMalloc((void **)&s->cnt, 2 * 1024 * sizeof(int32_t)));
        s->off = s->cnt + 1024;
        s->tgu = m->layer[0].gate_exps.type; s->tdn = m->layer[0].down_exps.type;
        s->rb_gu = (uint32_t)m->layer[0].gate_exps.row_bytes; s->rb_dn = (uint32_t)m->layer[0].down_exps.row_bytes;
        s->xs_gu = (uint64_t)c->n_ff_exp * s->rb_gu; s->xs_dn = (uint64_t)c->n_embd * s->rb_dn;
        /* a copy from pageable RAM goes through the driver's own bounce buffer (~9.3 GB/s here) and holds the host
         * thread until it is done; from pinned memory the DMA runs at ~11.6 GB/s and asynchronously, while the CPU
         * gathers the next chunk (Q4E_SP_STAGE=0: the old way) */
        const char *v = getenv("Q4E_SP_STAGE");
        s->hstaged = !(v && *v == '0');
        const size_t hs = SP_CH * (2 * s->xs_gu + s->xs_dn);
        for (int i = 0; i < 2 && s->hstaged; i++) {
            if (cudaHostAlloc((void **)&s->hstage[i], hs, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); s->hstaged = 0; break; }
            CK(cudaEventCreateWithFlags(&s->hfreed[i], cudaEventDisableTiming));
            CK(cudaEventRecord(s->hfreed[i], s->cs));
        }
    }
    if (s->N) return s->N;
    sp_pin(g, s);
    want = want > SP_MAXN ? SP_MAXN : want;
    want = want / BB_NT * BB_NT;
    const uint64_t stage = SP_CH * (2 * s->xs_gu + s->xs_dn), per = sp_per_token(g), safety = 96ull << 20;
    size_t fr, tot;
    CK(cudaMemGetInfo(&fr, &tot));
    if (fr < 2 * stage + safety + 384 * per) return 0;
    uint64_t n = (fr - 2 * stage - safety) / per;
    if (n > want) n = want;
    n = n / BB_NT * BB_NT;
    if (n < 384) return 0;
    const uint32_t N = (uint32_t)n, E = c->n_embd, HD = E * c->n_hc, K = c->n_expert_used, F = c->n_ff_exp;
    bool ok = true;
#define SA(p, bytes) do { if (ok && cudaMalloc((void **)&(p), (size_t)(bytes)) != cudaSuccess) { cudaGetLastError(); ok = false; } } while (0)
    SA(s->R, (size_t)N * HD * 4); SA(s->mixed, (size_t)N * E * 4); SA(s->sh_y, (size_t)N * E * 4);
    SA(s->ple, (size_t)N * E * 4); SA(s->inj_f, (size_t)N * 64); SA(s->sh_s, (size_t)N * 64); SA(s->wts, (size_t)N * 64);
    SA(s->ids, (size_t)N * 64); SA(s->gslot, (size_t)BB_NT * 64); SA(s->tokd, (size_t)N * 4); SA(s->tok, (size_t)N * sizeof(dtok));
    SA(s->xq, (size_t)N * E); SA(s->xd, (size_t)N * E / 8); SA(s->xs, (size_t)N * E / 4);
    SA(s->G, (size_t)N * K * F * 2); SA(s->U, (size_t)N * K * F * 2); SA(s->ptok, (size_t)N * K * 4); SA(s->pw, (size_t)N * K * 4);
    SA(s->hq, (size_t)N * K * F); SA(s->hd, (size_t)N * K * F / 8); SA(s->hs, (size_t)N * K * F / 4);
    SA(s->stage[0], stage); SA(s->stage[1], stage);
#undef SA
    if (ok && cudaHostAlloc((void **)&s->ple_h, (size_t)N * E * 4, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); ok = false; }
    if (ok && cudaHostAlloc((void **)&s->tok_h, (size_t)N * 4, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); ok = false; }
    if (!ok) { sp_free_bufs(s); return 0; }
    s->y = s->mixed;             /* mixed is quantized (xq) before the routed sums start: they can take its place */
    s->N = N;
    if (getenv("Q4E_SP_DEBUG")) {
        size_t f2, t2;
        cudaMemGetInfo(&f2, &t2);
        fprintf(stderr, "q4e: sp block %u tokens, %.0f MB per token block, staging 2 x %.0f MB, free %.0f -> %.0f MB\n", N,
                (double)per * N / 1048576, (double)stage / 1048576, (double)fr / 1048576, (double)f2 / 1048576);
    }
    return N;
}

extern "C" float *q4e_gpu_sp_ple(q4e_gpu *g) { return g->sp ? g->sp->ple_h : NULL; }
extern "C" int32_t *q4e_gpu_sp_tokens(q4e_gpu *g) { return g->sp ? g->sp->tok_h : NULL; }
extern "C" void q4e_gpu_sp_end(q4e_gpu *g) { if (g->sp && g->sp->N) { CK(cudaStreamSynchronize(g->st)); CK(cudaStreamSynchronize(g->sp->cs)); sp_free_bufs(g->sp); } }

/* The piece of the block starting at token t0, on the big-batch temporaries. */
static bbacts sp_view(q4e_gpu *g, uint32_t t0) {
    spstate *s = g->sp;
    bbacts h = g->bb->a;
    h.R = s->R + (size_t)t0 * h.sHD; h.inj_f = s->inj_f + (size_t)t0 * 16; h.sh_y = s->sh_y + (size_t)t0 * h.sE;
    h.sh_s = s->sh_s + (size_t)t0 * 16; h.tok = s->tok + t0; h.mixed = s->mixed + (size_t)t0 * h.sE;
    h.ids = s->ids + (size_t)t0 * 16; h.wts = s->wts + (size_t)t0 * 16; h.gslot = s->gslot;
    return h;
}

template <int MODE> static void sp_gemm(q4e_gpu *g, uint32_t T, const spexp &ex, uint32_t e0, uint32_t ne, uint32_t rb, uint32_t nrows, uint32_t C,
                                        void *Y, uint32_t ldy, uint32_t n) {
    spstate *s = g->sp;
    const dim3 grid(nrows / TC_M, (n + TC_N - 1) / TC_N, ne);
    const int8_t *xq = MODE ? s->hq : s->xq;
    const float *xd = MODE ? s->hd : s->xd;
    const int32_t *xs = MODE ? s->hs : s->xs;
    if (T == T_Q4_K)
        k_sp_tc<T_Q4_K, MODE><<<grid, 128, 0, g->st>>>(ex, e0, rb, nrows, C, s->cnt, s->off, s->ptok, s->pw, xq, xd, xs, Y, ldy);
    else
        k_sp_tc<T_IQ4_XS, MODE><<<grid, 128, 0, g->st>>>(ex, e0, rb, nrows, C, s->cnt, s->off, s->ptok, s->pw, xq, xd, xs, Y, ldy);
}

/* The routed experts of layer il for the n tokens of the block, chunk by chunk of SP_CH experts. */
static void sp_experts(q4e_gpu *g, uint32_t il, uint32_t n, int &buf) {
    spstate *s = g->sp;
    const q4e_config *c = &g->c;
    const q4e_model *m = g->m;
    const uint32_t E = c->n_embd, F = c->n_ff_exp, K = c->n_expert_used, NE = c->n_expert;
    cudaStream_t st = g->st;
    k_sp_count<<<NE, 256, 0, st>>>(s->ids, n, K, s->cnt);
    k_sp_scan<<<1, 1, 0, st>>>(s->cnt, s->off, NE);
    k_sp_fill<<<NE, 256, 0, st>>>(s->ids, s->wts, n, K, s->off, s->ptok, s->pw);
    k_bbq<<<dim3(E / 256, n), 256, 0, st>>>(s->mixed, E, E, n, s->xq, s->xd, s->xs);
    CK(cudaMemsetAsync(s->y, 0, (size_t)n * E * 4, st));
    const int32_t *lut = g->hlut && il < c->n_trunk ? g->hlut + (size_t)il * NE : NULL;
    const q4e_layer *L = &m->layer[il];
    for (uint32_t e0 = 0; e0 < NE; e0 += SP_CH) {
        const uint32_t ne = NE - e0 < SP_CH ? NE - e0 : SP_CH;
        spexp eg, eu, ed;
        int staged = 0;
        uint8_t *sb = s->stage[buf];
        uint8_t *sg = sb, *su = sb + SP_CH * s->xs_gu, *sd = sb + 2 * SP_CH * s->xs_gu;
        for (uint32_t z = 0; z < ne; z++) {
            const int32_t slot = lut ? lut[e0 + z] : -1;
            if (slot >= 0) {
                eg.w[z] = g->xg + (uint64_t)slot * g->xs_gu; eu.w[z] = g->xu + (uint64_t)slot * g->xs_gu;
                ed.w[z] = g->xdn + (uint64_t)slot * g->xs_dn;
            } else {
                eg.w[z] = sg + (uint64_t)z * s->xs_gu; eu.w[z] = su + (uint64_t)z * s->xs_gu; ed.w[z] = sd + (uint64_t)z * s->xs_dn;
                staged = 1;
            }
        }
        if (staged && s->hstaged) {
            /* the CPU gathers the runs of experts not in the cache into the pinned twin of the buffer (after its last
             * DMA), with a few threads; then one asynchronous DMA per run and matrix */
            uint8_t *hb = s->hstage[buf];
            CK(cudaEventSynchronize(s->hfreed[buf]));
            struct run { const uint8_t *src; uint8_t *dst; size_t n; };
            run rs[3 * SP_CH]; int nr = 0; size_t tot = 0;
            for (uint32_t z = 0; z < ne;) {
                if (lut && lut[e0 + z] >= 0) { z++; continue; }
                uint32_t z1 = z + 1;
                while (z1 < ne && !(lut && lut[e0 + z1] >= 0)) z1++;
                const uint64_t a = (uint64_t)(e0 + z), k = z1 - z;
                rs[nr++] = { L->gate_exps.data + a * s->xs_gu, hb + z * s->xs_gu, k * s->xs_gu };
                rs[nr++] = { L->up_exps.data + a * s->xs_gu, hb + SP_CH * s->xs_gu + z * s->xs_gu, k * s->xs_gu };
                rs[nr++] = { L->down_exps.data + a * s->xs_dn, hb + 2 * SP_CH * s->xs_gu + z * s->xs_dn, k * s->xs_dn };
                tot += k * (2 * s->xs_gu + s->xs_dn);
                z = z1;
            }
            const int NT = 6;
            auto work = [&](int t) {           /* thread t copies its share of every run (whole 64-byte pieces) */
                for (int r = 0; r < nr; r++) {
                    const size_t per = (rs[r].n / NT + 63) & ~(size_t)63, b = per * t;
                    if (b < rs[r].n) memcpy(rs[r].dst + b, rs[r].src + b, rs[r].n - b < per ? rs[r].n - b : per);
                }
            };
            std::thread th[NT - 1];
            for (int t = 1; t < NT; t++) th[t - 1] = std::thread(work, t);
            work(0);
            for (int t = 1; t < NT; t++) th[t - 1].join();
            (void)tot;
            CK(cudaStreamWaitEvent(s->cs, s->freed[buf], 0));
            for (int r = 0; r < nr; r++)
                CK(cudaMemcpyAsync(sb + (rs[r].dst - hb), rs[r].dst, rs[r].n, cudaMemcpyHostToDevice, s->cs));
            CK(cudaEventRecord(s->hfreed[buf], s->cs));
            CK(cudaEventRecord(s->full[buf], s->cs));
            CK(cudaStreamWaitEvent(st, s->full[buf], 0));
        } else if (staged) {
            /* runs of consecutive experts not in the cache: one copy per run and matrix */
            CK(cudaStreamWaitEvent(s->cs, s->freed[buf], 0));
            for (uint32_t z = 0; z < ne;) {
                if (lut && lut[e0 + z] >= 0) { z++; continue; }
                uint32_t z1 = z + 1;
                while (z1 < ne && !(lut && lut[e0 + z1] >= 0)) z1++;
                const uint64_t a = (uint64_t)(e0 + z), k = z1 - z;
                CK(cudaMemcpyAsync(sg + z * s->xs_gu, L->gate_exps.data + a * s->xs_gu, k * s->xs_gu, cudaMemcpyHostToDevice, s->cs));
                CK(cudaMemcpyAsync(su + z * s->xs_gu, L->up_exps.data + a * s->xs_gu, k * s->xs_gu, cudaMemcpyHostToDevice, s->cs));
                CK(cudaMemcpyAsync(sd + z * s->xs_dn, L->down_exps.data + a * s->xs_dn, k * s->xs_dn, cudaMemcpyHostToDevice, s->cs));
                z = z1;
            }
            CK(cudaEventRecord(s->full[buf], s->cs));
            CK(cudaStreamWaitEvent(st, s->full[buf], 0));
        }
        sp_gemm<0>(g, s->tgu, eg, e0, ne, s->rb_gu, F, E, s->G, F, n);
        sp_gemm<0>(g, s->tgu, eu, e0, ne, s->rb_gu, F, E, s->U, F, n);
        k_sp_hq<<<96, 256, 0, st>>>(s->G, s->U, s->off, e0, e0 + ne, F, s->hq, s->hd, s->hs);
        sp_gemm<1>(g, s->tdn, ed, e0, ne, s->rb_dn, E, F, s->y, E, n);
        if (staged) {
            CK(cudaEventRecord(s->freed[buf], st));
            buf ^= 1;
        }
    }
}

/* One block of n tokens (at most N; the last 128-piece may be short) at positions pos0..: tokens and n-gram rows are in the
 * pinned host buffers. Synchronous. */
extern "C" void q4e_gpu_sp_run(q4e_gpu *g, uint32_t n, int32_t pos0) {
    spstate *s = g->sp;
    const q4e_config *c = &g->c;
    const uint32_t E = c->n_embd, hc = c->n_hc;
    cudaStream_t st = g->st;
    CK(cudaMemcpyAsync(s->tokd, s->tok_h, (size_t)n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(s->ple, s->ple_h, (size_t)n * E * 4, cudaMemcpyHostToDevice, st));
    k_sp_begin<<<(n + 255) / 256, 256, 0, st>>>(s->tokd, pos0, n, s->tok);
    {
        const dim3 grid((E / 8 + 255) / 256, n);
        const uint32_t sHD = g->bb->a.sHD;
        switch (g->tok_embd.type) {
        case T_Q5_K: k_bb_embed<T_Q5_K><<<grid, 256, 0, st>>>(g->tok_embd, s->tok, s->R, sHD, E, hc); break;
        case T_Q6_K: k_bb_embed<T_Q6_K><<<grid, 256, 0, st>>>(g->tok_embd, s->tok, s->R, sHD, E, hc); break;
        case T_Q8_0: k_bb_embed<T_Q8_0><<<grid, 256, 0, st>>>(g->tok_embd, s->tok, s->R, sHD, E, hc); break;
        case T_BF16: k_bb_embed<T_BF16><<<grid, 256, 0, st>>>(g->tok_embd, s->tok, s->R, sHD, E, hc); break;
        case T_F16: k_bb_embed<T_F16><<<grid, 256, 0, st>>>(g->tok_embd, s->tok, s->R, sHD, E, hc); break;
        default: k_bb_embed<T_F32><<<grid, 256, 0, st>>>(g->tok_embd, s->tok, s->R, sHD, E, hc); break;
        }
    }
    /* the buffers are free at the start: no copy waits on an earlier use */
    for (int i = 0; i < 2; i++) CK(cudaEventRecord(s->freed[i], st));
    int buf = 0;
    static int prof = -1;
    if (prof < 0) prof = getenv("Q4E_SP_PROF") != NULL;
    cudaEvent_t ev[3];
    float tA = 0, tX = 0, tC = 0;
    if (prof) for (int i = 0; i < 3; i++) CK(cudaEventCreate(&ev[i]));
    const double h0 = (double)clock() / CLOCKS_PER_SEC;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        if (prof) CK(cudaEventRecord(ev[0], st));
        for (uint32_t t0 = 0; t0 < n; t0 += BB_NT) {
            const bbacts h = sp_view(g, t0);
            bb_pre(g, h, n - t0 < BB_NT ? n - t0 : BB_NT, il, s->dummy, s->ple + (size_t)t0 * E, 1);
        }
        if (prof) CK(cudaEventRecord(ev[1], st));
        sp_experts(g, il, n, buf);
        if (prof) {
            CK(cudaEventRecord(ev[2], st));
            CK(cudaEventSynchronize(ev[2]));
            float a, b;
            CK(cudaEventElapsedTime(&a, ev[0], ev[1])); CK(cudaEventElapsedTime(&b, ev[1], ev[2]));
            tA += a; tX += b;
            CK(cudaEventRecord(ev[0], st));
        }
        for (uint32_t t0 = 0; t0 < n; t0 += BB_NT) {
            const bbacts h = sp_view(g, t0);
            const uint32_t nb = n - t0 < BB_NT ? n - t0 : BB_NT;
            k_sp_finish<<<nb, 256, 0, st>>>(s->y + (size_t)t0 * E, h.sh_y, h.sE, h.sh_s, h.blk, E);
            k_bb_hc_combine<<<dim3((E * hc + 255) / 256, nb), 256, 0, st>>>(h.R, h.sHD, h.blk, h.sE, h.inj_f, E, hc);
        }
        if (prof) {
            CK(cudaEventRecord(ev[1], st));
            CK(cudaEventSynchronize(ev[1]));
            float a;
            CK(cudaEventElapsedTime(&a, ev[0], ev[1]));
            tC += a;
        }
    }
    CK(cudaStreamSynchronize(st));
    if (prof) {
        fprintf(stderr, "q4e: sp %u tokens: trunk %.0f ms, experts %.0f ms, finish %.0f ms, host %.0f ms\n", n, tA, tX, tC,
                1e3 * ((double)clock() / CLOCKS_PER_SEC - h0));
        for (int i = 0; i < 3; i++) cudaEventDestroy(ev[i]);
    }
    CK(cudaGetLastError());
}
