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
#define CHUNK_A 32
#define CHUNK_B 16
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

static void quant_blocks(const float *x, int nb, blk *q, float *d) {
    for (int b = 0; b < nb; b++) {
        const float *v = x + 32 * b;
        float m = 0;
        for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(v[i]));
        const float s = m / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
        d[b] = s;
        for (int i = 0; i < 16; i++) {
            q[b].qs[i] = (int8_t)lrintf(v[2 * i] * inv);
            q[b].qs[16 + i] = (int8_t)lrintf(v[2 * i + 1] * inv);
        }
    }
}

/* row: nb blocks of 16 nibble bytes; sc: nb E8M0 bytes; nb multiple of 8 */
static inline float dot_row(const uint8_t *row, const uint8_t *sc, const blk *x, const float *xs, int nb) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b += 8) {
        __m256i P[8];
        for (int j = 0; j < 8; j++) {
            const __m128i by = _mm_loadu_si128((const __m128i *)(row + 16 * (b + j)));
            const __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(by, 4), m4), _mm_and_si128(by, m4));
            const __m256i w = _mm256_shuffle_epi8(lut, idx);
            const __m256i xv = _mm256_loadu_si256((const __m256i *)x[b + j].qs);
            P[j] = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(w, w), _mm256_sign_epi8(xv, w));
        }
        const __m256i A = _mm256_hadd_epi32(_mm256_hadd_epi32(P[0], P[1]), _mm256_hadd_epi32(P[2], P[3]));
        const __m256i B = _mm256_hadd_epi32(_mm256_hadd_epi32(P[4], P[5]), _mm256_hadd_epi32(P[6], P[7]));
        const __m256i S = _mm256_add_epi32(_mm256_permute2x128_si256(A, B, 0x20), _mm256_permute2x128_si256(A, B, 0x31));
        const __m256 ws = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sc + b))), 23));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(S), _mm256_mul_ps(ws, _mm256_loadu_ps(xs + b)), acc);
    }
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

static inline float dot_q2k(const uint8_t *row, const blk256 *x, int nsb) {
    const __m256i m3 = _mm256_set1_epi8(3);
    float acc = 0.0f;
    for (int b = 0; b < nsb; b++, row += 84) {
        const float dsc = bf16f(row) * x[b].d, dmn = bf16f(row + 2) * x[b].d;
        const __m128i sm = _mm_loadu_si128((const __m128i *)(row + 4));
        const __m128i mn = _mm_and_si128(_mm_srli_epi16(sm, 4), _mm_set1_epi8(15));
        int16_t sc[16];
        _mm256_storeu_si256((__m256i *)sc, _mm256_cvtepu8_epi16(_mm_and_si128(sm, _mm_set1_epi8(15))));
        const __m256i pm = _mm256_madd_epi16(_mm256_cvtepu8_epi16(mn), _mm256_loadu_si256((const __m256i *)x[b].bs));
        __m256i sumi = _mm256_setzero_si256();
        for (int h = 0; h < 2; h++) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *)(row + 20 + 32 * h));
            for (int k = 0; k < 4; k++) {
                const int j = 4 * k + 2 * h;                       /* sub-block of the low lane */
                const __m256i v = _mm256_and_si256(_mm256_srli_epi16(qv, 2 * k), m3);
                const __m256i pr = _mm256_maddubs_epi16(v, _mm256_loadu_si256((const __m256i *)(x[b].qs + 64 * k + 32 * h)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(pr, _mm256_set_m128i(_mm_set1_epi16(sc[j + 1]), _mm_set1_epi16(sc[j]))));
            }
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sumi), _mm256_extracti128_si256(sumi, 1));
        __m128i m4 = _mm_add_epi32(_mm256_castsi256_si128(pm), _mm256_extracti128_si256(pm, 1));
        s4 = _mm_hadd_epi32(_mm_hadd_epi32(s4, m4), _mm_setzero_si128());
        acc += dsc * (float)_mm_extract_epi32(s4, 0) - dmn * (float)_mm_extract_epi32(s4, 1);
    }
    return acc;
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

static void worker(void *arg, int tid, int nth) {
    job_t *j = arg;
    /* activations of the tokens: split by token */
    for (int t = tid; t < j->nt; t += nth) {
        quant_blocks(j->lat + (size_t)t * E, BE, xq + (size_t)t * BE, xd + (size_t)t * BE);
        quant256(j->lat + (size_t)t * E, E / 256, xq2 + (size_t)t * (E / 256));
    }
    q4e_pool_barrier(pool);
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
                    hbuf[(size_t)i * F + r] = dot_row(row, sc, xq + (size_t)j->tok[i] * BE, xd + (size_t)j->tok[i] * BE, BE);
            }
        }
    }
    q4e_pool_barrier(pool);
    const int items = j->off[j->ne];
    for (int i = tid; i < items; i += nth) {
        float *h = hbuf + (size_t)i * F;
        for (int k = 0; k < F; k++) {
            const float v = j->clamp * tanhf(h[k] / j->clamp);
            h[k] = v > 0 ? v * v : 0.0f;
        }
    }
    /* each item's h in the layout of its expert's w2 */
    for (int e = 0; e < j->ne; e++)
        for (int i = j->off[e]; i < j->off[e + 1]; i++)
            if ((i % nth) == tid) {
                if (j->fmt[e] & 2) quant256(hbuf + (size_t)i * F, F / 256, hq2 + (size_t)i * (F / 256));
                else quant_blocks(hbuf + (size_t)i * F, BF, hq + (size_t)i * BF, hd + (size_t)i * BF);
            }
    q4e_pool_barrier(pool);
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
                    ybuf[(size_t)i * E + r] = dot_row(row, sc, hq + (size_t)i * BF, hd + (size_t)i * BF, BF);
            }
        }
    }
    q4e_pool_barrier(pool);
    /* out[t] = sum of w * y over the token's items: split by output column ranges */
    const int cols = (E + nth - 1) / nth, c0 = tid * cols, c1 = c0 + cols < E ? c0 + cols : E;
    if (c0 < c1) {
        for (int t = 0; t < j->nt; t++) memset(j->out + (size_t)t * E + c0, 0, (c1 - c0) * sizeof(float));
        for (int i = 0; i < items; i++) {
            float *o = j->out + (size_t)j->tok[i] * E;
            const float *y = ybuf + (size_t)i * E, w = j->wt[i];
            for (int c = c0; c < c1; c++) o[c] += w * y[c];
        }
    }
}

EXPORT int nano_cpu_init(int threads, int max_tokens) {
    if (!pool) pool = q4e_pool_create(Q4E_CORES_P | Q4E_CORES_E | Q4E_CORES_P_SMT, threads);
    if (max_tokens > max_tok) {
        _mm_free(xq); _mm_free(xd);
        xq = _mm_malloc((size_t)max_tokens * BE * sizeof(blk), 64);
        xd = _mm_malloc((size_t)max_tokens * BE * sizeof(float), 64);
        _mm_free(xq2);
        xq2 = _mm_malloc((size_t)max_tokens * (E / 256) * sizeof(blk256), 64);
        max_tok = max_tokens;
    }
    if (!hbuf) {
        hbuf = _mm_malloc((size_t)MAX_ITEMS * F * sizeof(float), 64);
        hq = _mm_malloc((size_t)MAX_ITEMS * BF * sizeof(blk), 64);
        hd = _mm_malloc((size_t)MAX_ITEMS * BF * sizeof(float), 64);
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
