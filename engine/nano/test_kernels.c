/* Exercise the actual static row kernels and the public CPU expert path, without
 * Python, CUDA or model files. See CPU_KERNELS.md for build and run commands. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
#include "csrc/nano_cpu.c"

static uint32_t seed = 42;

static uint8_t random_byte(void) {
    seed = seed * 1664525u + 1013904223u;
    return (uint8_t)(seed >> 24);
}

/* Exact integer inputs with a maximum magnitude of 127 in each quantization
 * block. Both reference formulas work directly from the packed weight bytes
 * and original activations, independently of the SIMD layout and reductions. */
static int check_rows(int n, int trial) {
    static const int twice_e2m1[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    int x[F];
    float scales[2 * BF];
    blk mx[BF];
    blk256 q2[F / 256];
    uint8_t row[F / 2], sc[BF], packed[F / 256 * 84];
    for (int i = 0; i < n; i++) {
        if (trial == 0) x[i] = 0;
        else if (trial <= 2) x[i] = trial == 1 ? 127 : -127;
        else x[i] = i % 32 == 0 ? 127 : (int)(random_byte() % 255) - 127;
    }
    /* Vary the activation scale exactly, staying on the int8 grid. */
    const float step = 1.f / (1 << (trial % 5));
    float inputs[F] = {0};
    for (int i = 0; i < n; i++) inputs[i] = x[i] * step;
    quant_blocks(inputs, n / 32, mx, scales);
    quant256(inputs, n / 256, q2);
    for (int i = 0; i < n / 2; i++) row[i] = trial <= 2 ? 0x77 : random_byte();
    for (int i = 0; i < n / 32; i++) sc[i] = 127 + (random_byte() & 1);
    int64_t ref_mx = 0, ref_q2 = 0;
    for (int i = 0; i < n; i++) {
        int code = (row[i / 2] >> (4 * (i % 2))) & 15;
        ref_mx += twice_e2m1[code] * (1 << (sc[i / 32] - 127)) * x[i];
    }
    for (int b = 0; b < n / 256; b++) {
        uint8_t *p = packed + 84 * b;
        /* BF16 scale and minimum multipliers of 1 or 2. */
        const int d = 1 + (b & 1), m = 1 + ((b >> 1) & 1);
        p[0] = d == 1 ? 0x80 : 0; p[1] = d == 1 ? 0x3f : 0x40;
        p[2] = m == 1 ? 0x80 : 0; p[3] = m == 1 ? 0x3f : 0x40;
        for (int i = 4; i < 84; i++) p[i] = trial <= 2 ? (i < 20 ? 0x0f : 0xff) : random_byte();
        for (int i = 0; i < 256; i++) {
            int sm = p[4 + i / 16], code = (p[20 + i % 64] >> (2 * (i / 64))) & 3;
            ref_q2 += (d * (sm & 15) * code - m * (sm >> 4)) * x[b * 256 + i];
        }
    }
    float a = dot_row(row, sc, mx, scales, n / 32);
    float b = dot_q2k(packed, q2, n / 256);
    if (a == 0.5f * step * (float)ref_mx && b == step * (float)ref_q2) return 1;
    fprintf(stderr, "width %d trial %d: MXFP4 %.9g vs %.9g, Q2K %.9g vs %.9g\n",
            n, trial, a, 0.5 * step * (double)ref_mx, b, step * (double)ref_q2);
    return 0;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* convert_m.py layout. Rotate eight disjoint layers so the working set
 * exceeds LLC on the target machine. No paging, routing or GPU time. */
enum { NEX = 10, LAYERS = 8, RUNS = 11, UP = E * F / 2, SCALES = E * F / 32,
       DOWN = E * F / 256 * 84, BYTES = UP + SCALES + DOWN };

static int benchmark(int threads) {
    uint8_t *data = malloc((size_t)LAYERS * NEX * BYTES + 4096);
    if (!data) { perror("malloc"); return 1; }
    const uint8_t *up[LAYERS][NEX], *sc[LAYERS][NEX], *down[LAYERS][NEX];
    uint8_t fmt[NEX];
    int off[NEX + 1], tok[NEX] = {0};
    float wt[NEX], x[E], out[E], expected[LAYERS][E];
    for (int i = 0; i < E; i++) x[i] = ((int)random_byte() - 128) / 128.f;
    for (int e = 0; e < NEX; e++) {
        fmt[e] = 2;
        off[e] = e;
        wt[e] = 1.f / NEX;
        for (int l = 0; l < LAYERS; l++) {
            uint8_t *p = data + (l * NEX + e) * BYTES;
            up[l][e] = p; sc[l][e] = p + UP; down[l][e] = p + UP + SCALES;
            for (int i = 0; i < UP; i++) p[i] = random_byte();
            for (int i = 0; i < SCALES; i++) p[UP + i] = 119 + (random_byte() & 3);
            p += UP + SCALES;
            for (int i = 0; i < DOWN; i += 84) {
                p[i] = p[i + 2] = 0x80; p[i + 1] = p[i + 3] = 0x3a; /* 2^-10 */
                for (int k = 4; k < 84; k++) p[i + k] = random_byte();
            }
        }
    }
    off[NEX] = NEX;
    int nth = nano_cpu_init(threads, 1);
    double ms[RUNS], checksum = 0;
    for (int r = -1; r < RUNS; r++) {
        double start = now();
        for (int l = 0; l < LAYERS; l++) {
            if (nano_moe(NEX, fmt, up[l], sc[l], down[l], NULL, off, tok, wt, 1, x, out, 16.f)) return 1;
            if (r < 0) {
                memcpy(expected[l], out, sizeof(out));
                for (int i = 0; i < E; i++) checksum += fabs(out[i]);
            } else if (memcmp(expected[l], out, sizeof(out))) {
                fprintf(stderr, "Non-repeatable output at pass %d layer %d\n", r, l);
                return 1;
            }
        }
        if (r >= 0) ms[r] = (now() - start) * 1000 / LAYERS;
    }
    q4e_pool_destroy(pool);
    pool = NULL;
    free(data);
    if (!isfinite(checksum) || checksum == 0) return 1;
    for (int i = 1; i < RUNS; i++) {
        double v = ms[i];
        int j = i;
        while (j && ms[j - 1] > v) { ms[j] = ms[j - 1]; j--; }
        ms[j] = v;
    }
    double median = ms[RUNS / 2];
    printf("%d threads, %d experts, %.3f ms/layer (min %.3f max %.3f), %.2f GB/s, checksum %.12g\n",
           nth, NEX, median, ms[0], ms[RUNS - 1], NEX * BYTES / (median * 1e6), checksum);
    return 0;
}

int main(int argc, char **argv) {
    const int widths[] = {256, E, F};
    if (argc > 2 || (argc == 2 && atoi(argv[1]) < 1)) {
        fprintf(stderr, "usage: %s [benchmark-threads]\n", argv[0]);
        return 2;
    }
    for (int i = 0; i < 3; i++)
        for (int t = 0; t < 1000; t++)
            if (!check_rows(widths[i], t)) return 1;
    printf("%s: 3000 MXFP4 and 3000 Q2K rows match scalar references\n",
           NANO_USE_VNNI ? "AVX-VNNI" : "AVX2");
    return argc == 2 ? benchmark(atoi(argv[1])) : 0;
}
