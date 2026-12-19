#include <intrin.h>
/* Routed experts of Mistral 5 Nano on the CPU, from the official MXFP4 weights (no requantization).
 *
 * An expert: w1 [F=4096 rows x E=768] and w2 [E rows x F], each row cols/2 bytes of E2M1 pairs (low nibble =
 * even element) plus one E8M0 byte per 32 values (2^(s-127)). y = w2 relu(16 tanh(w1 x / 16))^2.
 *
 * Dot of a row with an activation quantized to int8 per block of 32 (scale d): the 16 nibble bytes of a block
 * become 32 int8 = 2 * E2M1 value through a byte table (vpshufb), the activation block is stored with its even
 * elements first and its odd ones after so the [low | high] nibble vector lines up with it, and vpdpbusd sums the
 * products. 8 blocks at a time: the E8M0 scale byte shifted into a float's exponent is exactly 2^(s-127).
 *
 * nano_moe runs any number of tokens grouped by expert: work unit = (expert, chunk of rows), each row read once
 * and dotted with every token of that expert. Phase A (w1, then the activation of h and its quantization per item),
 * barrier, phase B (w2), barrier, reduction per token. One pool run.
 */
#include "../../src/threads.h"
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define E 768
#define F 4096
#define BE (E / 32)
#define BF (F / 32)
#define CHUNK_A 256
#define CHUNK_B 32
#define MAX_ITEMS 12288

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef struct { int8_t qs[32]; } blk;   /* even elements, then odd ones */
typedef struct { float d; int16_t bs[16]; int8_t qs[256]; } blk256;

static q4e_pool *pool;
static blk *xq;        /* per token: BE blocks */
static float *xd;      /* per token: BE scales */
static float *hbuf;    /* per item: F */
static blk *hq;        /* per item: BF blocks */
static float *hd;      /* per item: BF scales */
static float *ybuf;    /* per item: E */
static blk256 *xq2;    /* per token: E/256 */
static blk256 *hq2;    /* per item: F/256 */
static int max_tok;

/* MXFP4 activations, by pairs of 32-blocks (b, b+1 = 2p, 2p+1): slot 2p holds the even elements of b then of b+1,
 * slot 2p+1 the odd ones, so one 32-byte load of the weights (two blocks of nibbles) lines up with two slots.
 * d[0..nb) are the block scales, d[nb..2nb) scale * (sum of the block's int8 values), for the +12 offset of dot_row. */
static void quant_blocks(const float *x, int nb, blk *q, float *d) {
    for (int b = 0; b < nb; b++) {
        const float *v = x + 32 * b;
        float m = 0;
        for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
        const float s = m / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
        int8_t *ev = q[b & ~1].qs + 16 * (b & 1), *od = q[b | 1].qs + 16 * (b & 1);
        int sum = 0;
        for (int i = 0; i < 16; i++) {
            const int a = (int)lrintf(v[2 * i] * inv), c = (int)lrintf(v[2 * i + 1] * inv);
            ev[i] = (int8_t)a; od[i] = (int8_t)c; sum += a + c;
        }
        d[b] = s; d[nb + b] = s * (float)sum;
    }
}

/* the same for blocks b0 .. b0+n-1 (b0 even) of a vector of nbt blocks: q points at block b0, d at the whole vector */
static void quant_blocks_at(const float *x, int n, blk *q, float *d, int b0, int nbt) {
    for (int b = 0; b < n; b++) {
        const float *v = x + 32 * b;
        float m = 0;
        for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
        const float s = m / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
        int8_t *ev = q[b & ~1].qs + 16 * (b & 1), *od = q[b | 1].qs + 16 * (b & 1);
        int sum = 0;
        for (int i = 0; i < 16; i++) {
            const int a = (int)lrintf(v[2 * i] * inv), c = (int)lrintf(v[2 * i + 1] * inv);
            ev[i] = (int8_t)a; od[i] = (int8_t)c; sum += a + c;
        }
        d[b0 + b] = s; d[nbt + b0 + b] = s * (float)sum;
    }
}

/* row: nb blocks of 16 nibble bytes; sc: nb E8M0 bytes; nb multiple of 8. The E2M1 values (doubled) + 12 are
 * unsigned bytes 0..24, so one dpbusd per 32 values; the +12 comes back out through d[nb..]. */
static inline float dot_row(const uint8_t *row, const uint8_t *sc, const blk *x, const float *xs, int nb) {
    const __m256i lut = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                         12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i i0 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), i1 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    const __m256i i2 = _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), i3 = _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7);
    __m256 acc = _mm256_setzero_ps(), cor = _mm256_setzero_ps();
    for (int b = 0; b < nb; b += 8) {
        const __m256 ws = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sc + b))), 23));
        const __m256 cs = _mm256_mul_ps(ws, _mm256_loadu_ps(xs + b));
        cor = _mm256_fmadd_ps(ws, _mm256_loadu_ps(xs + nb + b), cor);
        __m256i P[4];
        for (int p = 0; p < 4; p++) {
            const __m256i w = _mm256_loadu_si256((const __m256i *)(row + 16 * (b + 2 * p)));
            const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, m4));
            const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), m4));
            P[p] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), lo, _mm256_load_si256((const __m256i *)x[b + 2 * p].qs)),
                                           hi, _mm256_load_si256((const __m256i *)x[b + 2 * p + 1].qs));
        }
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(P[0]), _mm256_permutevar8x32_ps(cs, i0), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(P[1]), _mm256_permutevar8x32_ps(cs, i1), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(P[2]), _mm256_permutevar8x32_ps(cs, i2), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(P[3]), _mm256_permutevar8x32_ps(cs, i3), acc);
    }
    acc = _mm256_fnmadd_ps(_mm256_set1_ps(12.0f), cor, acc);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return 0.5f * _mm_cvtss_f32(s);
}

/* ---- q2k: 84 bytes per 256 values (see nano/q2.py) against an activation quantized per 256 */

static void quant256(const float *x, int nsb, blk256 *q) {
    for (int b = 0; b < nsb; b++) {
        const float *v = x + 256 * b;
        float m = 0;
        for (int i = 0; i < 256; i++) m = fmaxf(m, fabsf(v[i]));
        const float s = m / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
        q[b].d = s;
        for (int g = 0; g < 16; g++) {
            int sum = 0;
            for (int i = 0; i < 16; i++) { const int t = (int)lrintf(v[16 * g + i] * inv); q[b].qs[16 * g + i] = (int8_t)t; sum += t; }
            q[b].bs[g] = (int16_t)sum;
        }
    }
}

static inline float bf16f(const uint8_t *p) { uint32_t u = (uint32_t)(p[0] | (p[1] << 8)) << 16; float f; memcpy(&f, &u, 4); return f; }

/* byte j (as int16) of a 16-byte vector in both 128-bit lanes: low lane sub-block j, high lane j + 1 */
#define SCJ(j) _mm256_setr_epi8(j, -128, j, -128, j, -128, j, -128, j, -128, j, -128, j, -128, j, -128, \
                                j + 1, -128, j + 1, -128, j + 1, -128, j + 1, -128, j + 1, -128, j + 1, -128, j + 1, -128, j + 1, -128)
static inline float dot_q2k(const uint8_t *row, const blk256 *x, int nsb) {
    const __m256i m3 = _mm256_set1_epi8(3), m15 = _mm256_set1_epi8(15);
    const __m256i c00 = SCJ(0), c10 = SCJ(4), c20 = SCJ(8), c30 = SCJ(12), c01 = SCJ(2), c11 = SCJ(6), c21 = SCJ(10), c31 = SCJ(14);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nsb; b++, row += 84) {
        uint32_t u0 = (uint32_t)(row[0] | (row[1] << 8)) << 16, u1 = (uint32_t)(row[2] | (row[3] << 8)) << 16;
        float f0, f1; memcpy(&f0, &u0, 4); memcpy(&f1, &u1, 4);
        const __m256i sm = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(row + 4)));
        const __m256i scb = _mm256_and_si256(sm, m15);
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm256_castsi256_si128(sm), 4), _mm_set1_epi8(15)));
        const __m256i pm = _mm256_madd_epi16(mn, _mm256_loadu_si256((const __m256i *)x[b].bs));
        const __m256i q0 = _mm256_loadu_si256((const __m256i *)(row + 20)), q1 = _mm256_loadu_si256((const __m256i *)(row + 52));
        const int8_t *xq = x[b].qs;
#define STEP(acc_, qv, k, h, ctl) acc_ = _mm256_dpwssd_avx_epi32(acc_, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv, 2 * (k)), m3), \
            _mm256_loadu_si256((const __m256i *)(xq + 64 * (k) + 32 * (h)))), _mm256_shuffle_epi8(scb, ctl))
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        STEP(s0, q0, 0, 0, c00); STEP(s1, q1, 0, 1, c01);
        STEP(s0, q0, 1, 0, c10); STEP(s1, q1, 1, 1, c11);
        STEP(s0, q0, 2, 0, c20); STEP(s1, q1, 2, 1, c21);
        STEP(s0, q0, 3, 0, c30); STEP(s1, q1, 3, 1, c31);
#undef STEP
        const float d = x[b].d;
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), _mm256_set1_ps(f0 * d), acc);
        acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(pm), _mm256_set1_ps(f1 * d), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* h = relu(c tanh(h / c))^2 over n values (n multiple of 8): tanh(y) = 1 - 2 / (exp(2y) + 1) with a Cephes exp */
static inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
static void act_relu2(float *h, int n, float c) {
    const __m256 vc = _mm256_set1_ps(c), two_c = _mm256_set1_ps(2.0f / c), one = _mm256_set1_ps(1.0f), z = _mm256_setzero_ps();
    for (int k = 0; k < n; k += 8) {
        const __m256 x = _mm256_loadu_ps(h + k);
        const __m256 e = exp256(_mm256_mul_ps(x, two_c));                       /* exp(2 x / c) */
        const __m256 t = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one)));
        const __m256 v = _mm256_max_ps(_mm256_mul_ps(vc, t), z);
        _mm256_storeu_ps(h + k, _mm256_mul_ps(v, v));
    }
}

typedef struct {
    int ne, nt;
    const uint8_t *fmt;      /* per expert: bit 0 = w1 is q2k, bit 1 = w2 is q2k (else MXFP4) */
    const uint8_t *const *w1q, *const *w1s, *const *w2q, *const *w2s;
    const int *off, *tok;    /* items of expert e: off[e] .. off[e+1]-1, token tok[i] */
    const float *wt;         /* item weight */
    const float *lat;        /* nt x E */
    float *out;              /* nt x E */
    float clamp;
    int na, nb;              /* units per expert */
} job_t;

static volatile int64_t ph[6];
EXPORT void nano_cpu_phases(double *o) { for (int i = 0; i < 6; i++) { o[i] = (double)ph[i]; ph[i] = 0; } }
#define PH(k) do { if (tid == 0) { int64_t t_ = __rdtsc(); ph[k] += t_ - tp_; tp_ = t_; } } while (0)
static void worker(void *arg, int tid, int nth) {
    job_t *j = arg;
    int64_t tp_ = __rdtsc();
    /* activations of the tokens: split by token */
    for (int t = tid; t < j->nt; t += nth) {
        quant_blocks(j->lat + (size_t)t * E, BE, xq + (size_t)t * BE, xd + (size_t)t * 2 * BE);
        quant256(j->lat + (size_t)t * E, E / 256, xq2 + (size_t)t * (E / 256));
    }
    PH(0);
    q4e_pool_barrier(pool);
    PH(1);
    /* A: h = w1 x for every item */
    for (;;) {
        const int64_t u = q4e_pool_next(pool, 0, 1);
        if (u >= (int64_t)j->ne * j->na) break;
        const int e = (int)(u / j->na), r0 = (int)(u % j->na) * CHUNK_A;
        if (j->fmt[e] & 1) {
            for (int r = r0; r < r0 + CHUNK_A; r++) {
                const uint8_t *row = j->w1q[e] + (size_t)r * (E / 256 * 84);
                for (int i = j->off[e]; i < j->off[e + 1]; i++)
                    hbuf[(size_t)i * F + r] = dot_q2k(row, xq2 + (size_t)j->tok[i] * (E / 256), E / 256);
            }
        } else {
            for (int r = r0; r < r0 + CHUNK_A; r++) {
                const uint8_t *row = j->w1q[e] + (size_t)r * (E / 2), *sc = j->w1s[e] + (size_t)r * BE;
                for (int i = j->off[e]; i < j->off[e + 1]; i++)
                    hbuf[(size_t)i * F + r] = dot_row(row, sc, xq + (size_t)j->tok[i] * BE, xd + (size_t)j->tok[i] * 2 * BE, BE);
            }
        }
        /* this unit's 256 rows of h, for every item: the activation, then the layout of the expert's w2 */
        for (int i = j->off[e]; i < j->off[e + 1]; i++) {
            float *h = hbuf + (size_t)i * F + r0;
            act_relu2(h, CHUNK_A, j->clamp);
            if (j->fmt[e] & 2) quant256(h, CHUNK_A / 256, hq2 + (size_t)i * (F / 256) + r0 / 256);
            else quant_blocks_at(h, CHUNK_A / 32, hq + (size_t)i * BF + r0 / 32, hd + (size_t)i * 2 * BF, r0 / 32, BF);
        }
    }
    PH(2);
    q4e_pool_barrier(pool);
    PH(1);
    /* B: y = w2 h */
    for (;;) {
        const int64_t u = q4e_pool_next(pool, 1, 1);
        if (u >= (int64_t)j->ne * j->nb) break;
        const int e = (int)(u / j->nb), r0 = (int)(u % j->nb) * CHUNK_B;
        if (j->fmt[e] & 2) {
            for (int r = r0; r < r0 + CHUNK_B; r++) {
                const uint8_t *row = j->w2q[e] + (size_t)r * (F / 256 * 84);
                for (int i = j->off[e]; i < j->off[e + 1]; i++)
                    ybuf[(size_t)i * E + r] = dot_q2k(row, hq2 + (size_t)i * (F / 256), F / 256);
            }
        } else {
            for (int r = r0; r < r0 + CHUNK_B; r++) {
                const uint8_t *row = j->w2q[e] + (size_t)r * (F / 2), *sc = j->w2s[e] + (size_t)r * BF;
                for (int i = j->off[e]; i < j->off[e + 1]; i++)
                    ybuf[(size_t)i * E + r] = dot_row(row, sc, hq + (size_t)i * BF, hd + (size_t)i * 2 * BF, BF);
            }
        }
    }
    PH(4);
    q4e_pool_barrier(pool);
    PH(1);
    /* out[t] = sum of w * y over the token's items: split by output column ranges */
    const int items = j->off[j->ne];
    const int cols = (E + nth - 1) / nth, c0 = tid * cols, c1 = c0 + cols < E ? c0 + cols : E;
    if (c0 < c1) {
        for (int t = 0; t < j->nt; t++) memset(j->out + (size_t)t * E + c0, 0, (c1 - c0) * sizeof(float));
        for (int i = 0; i < items; i++) {
            float *o = j->out + (size_t)j->tok[i] * E;
            const float *y = ybuf + (size_t)i * E, w = j->wt[i];
            for (int c = c0; c < c1; c++) o[c] += w * y[c];
        }
    }
    PH(5);
}

EXPORT int nano_cpu_init(int threads, int max_tokens) {
    if (!pool) { const char *m = getenv("NANO_CORES"); pool = q4e_pool_create(m ? (unsigned)atoi(m) : (Q4E_CORES_P | Q4E_CORES_E | Q4E_CORES_P_SMT), threads); }
    if (max_tokens > max_tok) {
        _mm_free(xq); _mm_free(xd);
        xq = _mm_malloc((size_t)max_tokens * BE * sizeof(blk), 64);
        xd = _mm_malloc((size_t)max_tokens * 2 * BE * sizeof(float), 64);
        _mm_free(xq2);
        xq2 = _mm_malloc((size_t)max_tokens * (E / 256) * sizeof(blk256), 64);
        max_tok = max_tokens;
    }
    if (!hbuf) {
        hbuf = _mm_malloc((size_t)MAX_ITEMS * F * sizeof(float), 64);
        hq = _mm_malloc((size_t)MAX_ITEMS * BF * sizeof(blk), 64);
        hd = _mm_malloc((size_t)MAX_ITEMS * 2 * BF * sizeof(float), 64);
        ybuf = _mm_malloc((size_t)MAX_ITEMS * E * sizeof(float), 64);
        hq2 = _mm_malloc((size_t)MAX_ITEMS * (F / 256) * sizeof(blk256), 64);
    }
    return q4e_pool_size(pool);
}

/* ne experts (pointers to their w1/w2 bytes and scales), items grouped by expert (off has ne+1 entries). */
EXPORT int nano_moe(int ne, const uint8_t *fmt, const uint8_t *const *w1q, const uint8_t *const *w1s, const uint8_t *const *w2q,
                    const uint8_t *const *w2s, const int *off, const int *tok, const float *wt,
                    int nt, const float *lat, float *out, float clamp) {
    if (nt > max_tok || off[ne] > MAX_ITEMS) return -1;
    job_t j = {ne, nt, fmt, w1q, w1s, w2q, w2s, off, tok, wt, lat, out, clamp, F / CHUNK_A, E / CHUNK_B};
    q4e_pool_reset_counters(pool);
    q4e_pool_run(pool, worker, &j);
    return 0;
}
