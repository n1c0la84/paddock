/* Hybrid token loop. Per token:
 *   1. post token/position/sampling in mapped memory and launch the token graph;
 *   2. while the GPU runs layer 0, fetch the n-gram rows and post the embedding;
 *   3. for each layer, spin until the GPU publishes the expert request, compute the routed
 *      experts on the pool straight into the mapped reply, and post it;
 *   4. spin for the sampled token. */
#include "engine.h"
#include "cpu_kernels.h"
#include "cpu_moe.h"
#include "gpu.h"
#include "ngram.h"
#include "ref.h"
#include "threads.h"
#include "util.h"
#include <immintrin.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_s(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#endif

struct q4e_engine {
    q4e_model m;
    q4e_gpu *gpu;
    q4e_pool *pool;
    q4e_moe_scratch *ms;
    q4e_moe_big *mbig;        /* big batches: CPU experts grouped by expert (allocated on first use) */
    q4e_ngram *ng;
    q4e_moe_w w[Q4E_MAX_LAYERS];
    uint32_t pos, cap;
    int32_t ple_prev[4];
    q4e_engine_stats st;
    int verbose;
    int null_experts;
    int private_experts;     /* experts point into private memory loaded by warm_experts */
    void *expert_buf[3 * Q4E_MAX_LAYERS];   /* those buffers, released by q4e_engine_free */
    uint8_t *on_gpu;         /* [n_trunk][n_expert]: expert served from VRAM */
    uint32_t *route_counts;  /* Q4E_ROUTE_STATS=file: per layer x expert routing counts, accumulated into the file */
    /* MTP */
    int mtp;
    int have_draft, rsaved_ok;   /* a draft for the token after the pending one; saved trunk output of position pos-1 */
    int32_t draft;
    /* parallel sequences: slot 0 is pos / ple_prev above, slots 1..npar here */
    uint32_t npar;
    uint32_t ppos[Q4E_PAR_MAX + 1];
    int32_t pple[Q4E_PAR_MAX + 1][4];
};

/* Startup warm-up: the CPU-side experts are loaded into private memory with large unbuffered
 * reads issued from every pool thread (several GB/s, no page faults later); the expert
 * matrices are then pointed at the private copies. Falls back to touching the mapping. */
#define WARM_CHUNK (4u << 20)
typedef struct {
    q4e_engine *e;
    void *fh;                       /* unbuffered handle of the split holding the experts */
    uint64_t foff[3 * Q4E_MAX_LAYERS];   /* file offset of each expert tensor */
    uint8_t *buf[3 * Q4E_MAX_LAYERS];    /* private copy, aligned like the file (buf[i] + (foff & 4095)) */
    volatile int64_t failed;
} warm_job;

static void warm_worker(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    warm_job *j = (warm_job *)ctx;
    q4e_engine *e = j->e;
    const q4e_config *c = &e->m.c;
    const int64_t n = (int64_t)(c->n_trunk + (e->mtp ? 1u : 0u)) * c->n_expert * 3;   /* the MTP layer too */
    for (int64_t u; (u = q4e_pool_next(e->pool, 0, 1)) < n;) {
        const int64_t i = u / 3;                 /* layer * n_expert + expert */
        const int k = (int)(u % 3);
        if (e->on_gpu && i < (int64_t)c->n_trunk * c->n_expert && e->on_gpu[i]) continue;
        const uint32_t il = (uint32_t)(i / c->n_expert), x = (uint32_t)(i % c->n_expert);
        const q4e_mat *ms[3] = { &e->m.layer[il].gate_exps, &e->m.layer[il].up_exps, &e->m.layer[il].down_exps };
        const int ti = (int)il * 3 + k;
        const uint64_t per = ms[k]->nrows / c->n_expert * ms[k]->row_bytes;
        const uint64_t a0 = j->foff[ti] & ~4095ull;
        uint64_t s0 = (j->foff[ti] + x * per) & ~4095ull, s1 = (j->foff[ti] + (x + 1) * per + 4095) & ~4095ull;
#ifdef _WIN32
        for (uint64_t o = s0; o < s1; o += WARM_CHUNK) {
            const DWORD len = (DWORD)(s1 - o < WARM_CHUNK ? s1 - o : WARM_CHUNK);
            OVERLAPPED ov; memset(&ov, 0, sizeof ov);
            ov.Offset = (DWORD)o; ov.OffsetHigh = (DWORD)(o >> 32);
            DWORD got = 0;
            if (!ReadFile((HANDLE)j->fh, j->buf[ti] + (o - a0), len, &got, &ov) || got != len) { q4e_atomic_store(&j->failed, 1); return; }
        }
#endif
    }
}

static void warm_touch_worker(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    q4e_engine *e = ((warm_job *)ctx)->e;
    const q4e_config *c = &e->m.c;
    const int64_t n = (int64_t)(c->n_trunk + (e->mtp ? 1u : 0u)) * c->n_expert;
    volatile uint8_t sink = 0;
    for (int64_t i; (i = q4e_pool_next(e->pool, 0, 1)) < n;) {
        if (e->on_gpu && i < (int64_t)c->n_trunk * c->n_expert && e->on_gpu[i]) continue;
        const uint32_t il = (uint32_t)(i / c->n_expert), x = (uint32_t)(i % c->n_expert);
        const q4e_mat *ms[3] = { &e->m.layer[il].gate_exps, &e->m.layer[il].up_exps, &e->m.layer[il].down_exps };
        for (int k = 0; k < 3; k++) {
            const uint64_t per = ms[k]->nrows / c->n_expert * ms[k]->row_bytes;
            const uint8_t *p = ms[k]->data + (uint64_t)x * per;
            for (uint64_t o = 0; o < per; o += 4096) sink ^= p[o];
        }
    }
    (void)sink;
}

static void warm_experts(q4e_engine *e) {
    const q4e_config *c = &e->m.c;
    const double t0 = now_s();
    warm_job j;
    memset(&j, 0, sizeof j);
    j.e = e;
    int ok = 0;
    uint64_t bytes = 0;
#ifdef _WIN32
    const gg_tensor *t0t = gg_need(&e->m.gg, "blk.0.ffn_gate_exps.weight");
    const int split = t0t->split;
    const gg_map *mp = &e->m.gg.maps[split];
    j.fh = CreateFileA(mp->path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL);
    ok = j.fh != INVALID_HANDLE_VALUE;
    for (uint32_t il = 0; ok && il < c->n_trunk + (e->mtp ? 1u : 0u); il++) {
        q4e_mat *ms[3] = { &e->m.layer[il].gate_exps, &e->m.layer[il].up_exps, &e->m.layer[il].down_exps };
        for (int k = 0; k < 3 && ok; k++) {
            const int ti = (int)il * 3 + k;
            const uint8_t *d = ms[k]->data, *b = (const uint8_t *)mp->base;
            if (d < b || d >= b + mp->size) { ok = 0; break; }   /* not all in one split */
            j.foff[ti] = (uint64_t)(d - b);
            const uint64_t sz = ms[k]->nrows * ms[k]->row_bytes;
            const uint64_t len = ((j.foff[ti] + sz + 4095) & ~4095ull) - (j.foff[ti] & ~4095ull);
            j.buf[ti] = VirtualAlloc(NULL, (SIZE_T)len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!j.buf[ti]) ok = 0;
            bytes += sz;
        }
    }
    if (ok) {
        /* everything else of this split already lives on the GPU; its mapping would serialize the reads */
        const gg_tensor *ng = gg_need(&e->m.gg, "per_layer_token_embd.weight");
        if (!(ng->split == split && q4e_ngram_backend(e->ng) == 0))   /* the mapping still serves the n-grams */
            gg_unmap_split_if_only(&e->m.gg, split, NULL);
        q4e_pool_reset_counters(e->pool);
        q4e_pool_run(e->pool, warm_worker, &j);
        ok = !j.failed;
        if (!ok) q4e_die("warm-up: reading the experts failed after dropping the mapping");
    }
    if (j.fh && j.fh != INVALID_HANDLE_VALUE) CloseHandle((HANDLE)j.fh);
    if (ok) {
        for (uint32_t il = 0; il < c->n_trunk + (e->mtp ? 1u : 0u); il++) {
            q4e_mat *ms[3] = { &e->m.layer[il].gate_exps, &e->m.layer[il].up_exps, &e->m.layer[il].down_exps };
            for (int k = 0; k < 3; k++) {
                const int ti = (int)il * 3 + k;
                ms[k]->data = j.buf[ti] + (j.foff[ti] & 4095);
                e->expert_buf[ti] = j.buf[ti];
            }
            e->w[il].gate = e->m.layer[il].gate_exps;
            e->w[il].up = e->m.layer[il].up_exps;
            e->w[il].down = e->m.layer[il].down_exps;
        }
        e->private_experts = 1;
    } else {
        for (int ti = 0; ti < 3 * Q4E_MAX_LAYERS; ti++) if (j.buf[ti]) VirtualFree(j.buf[ti], 0, MEM_RELEASE);
        memset(j.buf, 0, sizeof j.buf);
    }
#endif
    if (!ok) {
        q4e_pool_reset_counters(e->pool);
        q4e_pool_run(e->pool, warm_touch_worker, &j);
    }
    if (e->verbose) fprintf(stderr, "q4e: CPU experts %s in %.1f s\n", ok ? "loaded into RAM" : "faulted in", now_s() - t0);
    (void)bytes;
}

static int cmp_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

q4e_engine *q4e_engine_new(const char *path, const q4e_engine_opts *o) {
    q4e_engine_opts d = { 8192, 0, 1u << 20, 0, 0, NULL, 0, 0, 0 };
    if (!o) o = &d;
    q4e_engine *e = q4e_calloc(1, sizeof(*e));
    e->verbose = o->verbose;
    e->null_experts = getenv("Q4E_NULL_EXPERTS") && atoi(getenv("Q4E_NULL_EXPERTS"));
    double t0 = now_s();
    q4e_model_load(&e->m, path);
    const q4e_config *c = &e->m.c;
    e->cap = o->ctx ? o->ctx : 8192;
    e->gpu = q4e_gpu_new(&e->m, e->cap);
    if (e->verbose) fprintf(stderr, "q4e: trunk on GPU, %.2f GB VRAM, %.1f s\n", q4e_gpu_vram_bytes(e->gpu) / 1e9, now_s() - t0);
    if (o->expert_cache >= 0) {
        const double t1 = now_s();
        const uint32_t n = c->n_trunk * c->n_expert;
        uint32_t *order = q4e_malloc(n * sizeof(uint32_t));
        uint32_t *cnt = q4e_calloc(n, sizeof(uint32_t));
        const char *sp = o->expert_stats ? o->expert_stats : getenv("Q4E_EXPERT_STATS");
        int have = 0;
        if (sp) {
            FILE *f = fopen(sp, "rb");
            if (f) { have = fread(cnt, sizeof(uint32_t), n, f) == n; fclose(f); }
            if (!have) fprintf(stderr, "q4e: cannot read expert stats %s, spreading the cache evenly\n", sp);
        }
        /* even spread: expert e of every layer before expert e + 1 (counts tie at 0) */
        for (uint32_t i = 0; i < n; i++) order[i] = (i % c->n_trunk) * c->n_expert + i / c->n_trunk;
        if (have) {   /* stable insertion-free sort: counting by decreasing count via qsort on (count, position) */
            uint64_t *key = q4e_malloc(n * sizeof(uint64_t));
            for (uint32_t i = 0; i < n; i++) key[i] = ((uint64_t)(0xFFFFFFFFu - cnt[order[i]]) << 32) | i;
            qsort(key, n, sizeof(uint64_t), cmp_u64);
            uint32_t *o2 = q4e_malloc(n * sizeof(uint32_t));
            for (uint32_t i = 0; i < n; i++) o2[i] = order[(uint32_t)key[i]];
            memcpy(order, o2, n * sizeof(uint32_t));
            free(o2); free(key);
        }
        e->on_gpu = q4e_calloc(n, 1);
        uint32_t want = n;          /* Q4E_EXPERTS=N: at most N experts in VRAM (the rest of the VRAM stays free) */
        if (getenv("Q4E_EXPERTS") && atoi(getenv("Q4E_EXPERTS")) >= 0) want = (uint32_t)atoi(getenv("Q4E_EXPERTS"));
        if (want > n) want = n;
        const uint32_t ns = q4e_gpu_expert_cache(e->gpu, order, want, (uint64_t)(o->vram_reserve_mb ? o->vram_reserve_mb : 640) << 20);
        if (e->verbose) {
            uint64_t tot = 0, hit = 0;
            for (uint32_t i = 0; i < n; i++) tot += cnt[i];
            for (uint32_t i = 0; i < ns; i++) hit += cnt[order[i]];
            fprintf(stderr, "q4e: %u experts cached in VRAM (%.2f GB VRAM in all), %.1f s%s", ns, q4e_gpu_vram_bytes(e->gpu) / 1e9, now_s() - t1,
                    have ? "" : "\n");
            if (have) fprintf(stderr, ", %.1f%% of the routing in the stats\n", tot ? 100.0 * hit / tot : 0.0);
        }
        for (uint32_t i = 0; i < ns; i++) e->on_gpu[order[i]] = 1;
        free(cnt); free(order);
    }

    e->pool = q4e_pool_create(Q4E_CORES_P | Q4E_CORES_E, o->threads);
    e->ms = q4e_moe_scratch_new(c->n_embd, c->n_ff_exp);
    e->ng = q4e_ngram_new(&e->m, o->ngram_cache ? o->ngram_cache : (1u << 20), o->ngram_mmap);
    e->mtp = q4e_gpu_mtp_ready(e->gpu);
    for (uint32_t il = 0; il < c->n_trunk + (e->mtp ? 1u : 0u); il++) {
        e->w[il].gate = e->m.layer[il].gate_exps;
        e->w[il].up = e->m.layer[il].up_exps;
        e->w[il].down = e->m.layer[il].down_exps;
    }
    if (o->warm) warm_experts(e);
    if (getenv("Q4E_ROUTE_STATS")) e->route_counts = q4e_calloc((size_t)c->n_trunk * c->n_expert, sizeof(uint32_t));
    q4e_engine_reset(e);
    return e;
}

void q4e_engine_free(q4e_engine *e) {
    if (!e) return;
    if (e->route_counts) {
        const size_t n = (size_t)e->m.c.n_trunk * e->m.c.n_expert;
        uint32_t *old = q4e_calloc(n, sizeof(uint32_t));
        FILE *f = fopen(getenv("Q4E_ROUTE_STATS"), "rb");
        if (f) { if (fread(old, sizeof(uint32_t), n, f) != n) memset(old, 0, n * sizeof(uint32_t)); fclose(f); }
        for (size_t i = 0; i < n; i++) old[i] += e->route_counts[i];
        f = fopen(getenv("Q4E_ROUTE_STATS"), "wb");
        if (f) { fwrite(old, sizeof(uint32_t), n, f); fclose(f); }
        free(old); free(e->route_counts);
    }
    free(e->on_gpu);
    q4e_ngram_free(e->ng);
    q4e_moe_scratch_free(e->ms);
    q4e_pool_destroy(e->pool);
    q4e_gpu_free(e->gpu);
#ifdef _WIN32
    for (int i = 0; i < 3 * Q4E_MAX_LAYERS; i++) if (e->expert_buf[i]) VirtualFree(e->expert_buf[i], 0, MEM_RELEASE);
#endif
    q4e_model_free(&e->m);
    free(e);
}

const q4e_model *q4e_engine_model(const q4e_engine *e) { return &e->m; }
uint32_t q4e_engine_pos(const q4e_engine *e) { return e->pos; }

/* ---- sequence state on disk: lets a server switch between conversations without re-reading them ---- */
typedef struct {
    char magic[4];
    uint32_t version, pos, n_trunk, n_embd, n_expert, mtp, idx_ratio;
    int32_t ple_prev[4];
    uint64_t bytes;
} q4e_state_hdr;

int64_t q4e_engine_state_save(q4e_engine *e, const char *path) {
    if (e->pos == 0) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    setvbuf(f, NULL, _IOFBF, 1 << 20);
    q4e_state_hdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, "Q4ST", 4);
    h.version = 2; h.pos = e->pos; h.n_trunk = e->m.c.n_trunk; h.n_embd = e->m.c.n_embd;
    h.n_expert = e->m.c.n_expert; h.mtp = (uint32_t)e->mtp; h.idx_ratio = e->m.c.idx_ratio;
    memcpy(h.ple_prev, e->ple_prev, sizeof h.ple_prev);
    h.bytes = q4e_gpu_state_bytes(e->gpu, e->pos);
    int rc = fwrite(&h, sizeof h, 1, f) == 1 ? q4e_gpu_state_io(e->gpu, e->pos, f, 1) : -1;
    if (fclose(f) != 0) rc = -1;
    if (rc) { remove(path); return -1; }
    return (int64_t)(sizeof h + h.bytes);
}

/* Returns the restored position, or -1 (the engine is then reset: the caller must re-feed its tokens). */
int64_t q4e_engine_state_load(q4e_engine *e, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    setvbuf(f, NULL, _IOFBF, 1 << 20);
    q4e_state_hdr h;
    int ok = fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "Q4ST", 4) && h.version == 2 &&
             h.n_trunk == e->m.c.n_trunk && h.n_embd == e->m.c.n_embd && h.n_expert == e->m.c.n_expert &&
             h.mtp == (uint32_t)e->mtp && h.idx_ratio == e->m.c.idx_ratio && h.pos > 0 && h.pos < e->cap &&
             h.bytes == q4e_gpu_state_bytes(e->gpu, h.pos);
    if (ok) {
        q4e_engine_reset(e);
        ok = q4e_gpu_state_io(e->gpu, h.pos, f, 0) == 0;
    }
    fclose(f);
    if (!ok) { q4e_engine_reset(e); return -1; }
    e->pos = h.pos;
    memcpy(e->ple_prev, h.ple_prev, sizeof e->ple_prev);
    e->have_draft = e->rsaved_ok = 0;
    return h.pos;
}

void q4e_engine_reset(q4e_engine *e) {
    q4e_gpu_reset(e->gpu);
    e->pos = 0;
    e->have_draft = e->rsaved_ok = 0;
    for (int i = 0; i < 4; i++) e->ple_prev[i] = e->m.c.ple_eos_id;
}

/* Answers one batched expert request (nb tokens) of layer il. */
static void serve_slot(q4e_engine *e, q4e_xchgB *x, uint32_t il, uint32_t nb, int32_t seq, double *wait, double *work) {
    const q4e_config *c = &e->m.c;
    const double a = now_s();
    while (x->req_seq != seq) { _mm_pause(); if (now_s() - a > 10) { fprintf(stderr, "q4e: stuck at layer %u (req %d want %d)\n", il, x->req_seq, seq); exit(1); } }
    _mm_lfence();
    const double bt = now_s();
    int32_t ids[Q4E_HALF][16]; float wt[Q4E_HALF][16]; int kc[Q4E_HALF];
    const float *xs[Q4E_HALF]; float *ys[Q4E_HALF]; const int32_t *ip[Q4E_HALF]; const float *wp[Q4E_HALF];
    for (uint32_t b = 0; b < nb; b++) {
        kc[b] = 0;
        for (uint32_t k = 0; k < c->n_expert_used; k++) {
            const int32_t id = x->ids[b][k];
            if (id >= 0) { ids[b][kc[b]] = id; wt[b][kc[b]] = x->w[b][k]; kc[b]++; }
            if (e->route_counts && il < c->n_trunk) e->route_counts[il * c->n_expert + (uint32_t)(id >= 0 ? id : -id - 1)]++;
        }
        if (e->null_experts) kc[b] = 0;
        if (il < c->n_trunk) { e->st.experts += c->n_expert_used; e->st.experts_gpu += c->n_expert_used - (uint32_t)kc[b]; }
        xs[b] = x->x[b]; ys[b] = x->y[b]; ip[b] = ids[b]; wp[b] = wt[b];
    }
    q4e_moe_routed_multi(e->pool, e->ms, &e->w[il], (int)nb, xs, ip, wp, kc, ys);
    _mm_sfence();
    x->done_seq = seq;
    *wait += bt - a; *work += now_s() - bt;
}

/* Runs an MTP graph and returns its draft (kinds with a head). */
static int32_t mtp_run(q4e_engine *e, int kind, const int32_t *tokens, int32_t idx0) {
    const q4e_config *c = &e->m.c;
    const double t0 = now_s();
    q4e_xchgB *xb = q4e_gpu_xchgB(e->gpu);
    const int32_t seq = q4e_gpu_mtp_launch(e->gpu, kind, tokens, idx0);
    q4e_mtp_out *mo = q4e_gpu_mtp_out(e->gpu);   /* allocated by the first launch */
    double wait = 0, work = 0;
    const uint32_t il = c->n_trunk;
    if (kind == Q4E_MTP_FILL16) {
        serve_slot(e, xb + il, il, Q4E_HALF, seq, &wait, &work);
        serve_slot(e, xb + Q4E_MAX_LAYERS + il, il, Q4E_BATCH - Q4E_HALF, seq, &wait, &work);
    } else serve_slot(e, xb + il, il, kind == Q4E_MTP_DRAFT2 ? 2 : 1, seq, &wait, &work);
    const double a = now_s();
    while (mo->seq != seq) { _mm_pause(); if (now_s() - a > 10) { fprintf(stderr, "q4e: MTP end stuck\n"); exit(1); } }
    _mm_lfence();
    q4e_gpu_graph_sync(e->gpu);
    e->st.expert_s += work;
    e->st.wait_gpu_s += wait + (now_s() - a);
    e->st.total_s += now_s() - t0;
    return mo->draft;
}

int q4e_engine_mtp(const q4e_engine *e) { return e->mtp; }

/* ---- parallel sequences (gpu.h) ---- */
int q4e_engine_par_init(q4e_engine *e, uint32_t n) {
    if (e->mtp) { fprintf(stderr, "q4e: parallel sequences need MTP off\n"); return -1; }
    if (q4e_gpu_par_init(e->gpu, n)) return -1;
    e->npar = n;
    for (uint32_t k = 1; k <= n; k++) {
        e->ppos[k] = 0;
        for (int i = 0; i < 4; i++) e->pple[k][i] = e->m.c.ple_eos_id;
    }
    return 0;
}
uint32_t q4e_engine_par_n(const q4e_engine *e) { return e->npar; }
uint64_t q4e_engine_vram_free(q4e_engine *e) { return q4e_gpu_vram_free(e->gpu); }
/* Bytes of sequence state that one more position adds (the caches): about the same in every slot. */
uint64_t q4e_engine_state_per_pos(q4e_engine *e) {
    return (q4e_gpu_state_bytes(e->gpu, 4096) - q4e_gpu_state_bytes(e->gpu, 0)) / 4096;
}
uint32_t q4e_engine_par_pos(const q4e_engine *e, uint32_t k) { return k == 0 ? e->pos : e->ppos[k]; }
static uint32_t *ppos_of(q4e_engine *e, uint32_t k) { return k == 0 ? &e->pos : &e->ppos[k]; }
static int32_t *pple_of(q4e_engine *e, uint32_t k) { return k == 0 ? e->ple_prev : e->pple[k]; }
void q4e_engine_par_swap(q4e_engine *e, uint32_t i, uint32_t j) {
    if (i == j || i > e->npar || j > e->npar) return;
    uint32_t *pi = ppos_of(e, i), *pj = ppos_of(e, j);
    q4e_gpu_par_swap(e->gpu, i, j, *pi, *pj);
    const uint32_t t = *pi; *pi = *pj; *pj = t;
    int32_t *a = pple_of(e, i), *b = pple_of(e, j);
    for (int k = 0; k < 4; k++) { const int32_t x = a[k]; a[k] = b[k]; b[k] = x; }
    e->have_draft = e->rsaved_ok = 0;
}
void q4e_engine_par_reset(q4e_engine *e, uint32_t k) {
    if (k == 0) { q4e_engine_reset(e); return; }
    if (k > e->npar) return;
    q4e_gpu_par_reset(e->gpu, k);
    e->ppos[k] = 0;
    for (int i = 0; i < 4; i++) e->pple[k][i] = e->m.c.ple_eos_id;
}
void q4e_engine_par_presence(q4e_engine *e, uint32_t k, float presence, const int32_t *ids, int n) {
    q4e_gpu_par_presence(e->gpu, k, presence, ids, n);
}
/* One token for each of n slots (distinct, in increasing order, each >= 1): tokens[r] is fed to slots[r] and
 * out[r] gets its sampled next token. */
int q4e_engine_par_step(q4e_engine *e, uint32_t n, const uint32_t *slots, const int32_t *tokens, const q4e_sampling *s, int32_t *out) {
    const q4e_config *c = &e->m.c;
    if (n == 0 || n > e->npar) return -1;
    const double t0 = now_s();
    uint32_t mask = 0;
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t k = slots[r];
        if (k == 0 || k > e->npar || (r && k <= slots[r - 1])) { fprintf(stderr, "q4e: parallel step: bad slot list\n"); return -1; }
        mask |= 1u << (k - 1);
        if (tokens[r] < 0 || (uint32_t)tokens[r] >= c->n_vocab) { fprintf(stderr, "q4e: token %d out of range\n", tokens[r]); return -1; }
        if (e->ppos[k] >= e->cap) { fprintf(stderr, "q4e: context full (%u) in slot %u\n", e->cap, k); return -1; }
        q4e_tok_in *in = q4e_gpu_par_in(e->gpu, k);
        in->token = tokens[r];
        in->pos = (int32_t)e->ppos[k];
        in->use_sampled = 0;
        in->temperature = s[r].temperature; in->top_p = s[r].top_p; in->top_k = s[r].top_k; in->seed = s[r].seed;
        const double tn = now_s();
        uint64_t rows[Q4E_MAX_PLE_HEADS];
        q4e_ple_rows(c, tokens[r], e->pple[k], rows);
        q4e_ngram_fetch(e->ng, rows, in->ple_emb);
        e->st.ngram_s += now_s() - tn;
        q4e_gpu_par_kv_ensure(e->gpu, k, e->ppos[k] + 1);
    }
    _mm_sfence();
    uint32_t na, nb;
    q4e_gpu_par_halves(e->gpu, n, &na, &nb);
    q4e_xchgB *xb = q4e_gpu_xchgB(e->gpu);
    const int32_t seq = q4e_gpu_par_launch(e->gpu, mask);
    double wait = 0, work = 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        serve_slot(e, xb + il, il, na, seq, &wait, &work);
        if (nb) serve_slot(e, xb + Q4E_MAX_LAYERS + il, il, nb, seq, &wait, &work);
    }
    q4e_par_done *dn = q4e_gpu_par_done(e->gpu);
    const double a = now_s();
    while (dn->seq != seq) { _mm_pause(); if (now_s() - a > 10) { fprintf(stderr, "q4e: parallel step end stuck\n"); exit(1); } }
    _mm_lfence();
    q4e_gpu_graph_sync(e->gpu);
    wait += now_s() - a;
    for (uint32_t r = 0; r < n; r++) {
        out[r] = q4e_gpu_par_out(e->gpu, slots[r])->token;
        e->ppos[slots[r]]++;
    }
    e->st.tokens += n;
    e->st.expert_s += work;
    e->st.wait_gpu_s += wait;
    e->st.total_s += now_s() - t0;
    return (int)n;
}

void q4e_engine_set_presence(q4e_engine *e, float presence, const int32_t *ids, int n) {
    q4e_gpu_set_presence(e->gpu, presence, ids, n);
}

static int32_t step_core(q4e_engine *e, int32_t token, const q4e_sampling *s, float *logits, float *prob) {
    const q4e_config *c = &e->m.c;
    if (token < 0 || (uint32_t)token >= c->n_vocab) { fprintf(stderr, "q4e: token %d out of range\n", token); exit(1); }
    if (e->pos >= e->cap) { fprintf(stderr, "q4e: context full (%u)\n", e->cap); exit(1); }
    const double t0 = now_s();
    q4e_tok_in *in = q4e_gpu_tok_in(e->gpu);
    q4e_tok_out *out = q4e_gpu_tok_out(e->gpu);
    q4e_xchg *xc = q4e_gpu_xchg(e->gpu);
    const int32_t seq = q4e_gpu_next_seq(e->gpu);
    in->token = token;
    in->pos = (int32_t)e->pos;
    in->use_sampled = 0;
    in->temperature = s ? s->temperature : 0.0f;
    in->top_p = s ? s->top_p : 1.0f;
    in->top_k = s ? s->top_k : 0;
    in->seed = s ? s->seed : 0;
    _mm_sfence();
    q4e_gpu_kv_ensure(e->gpu, (uint32_t)(e->pos + 1));
    q4e_gpu_graph_launch(e->gpu, !(s == NULL && logits == NULL && prob == NULL));

    const double tn = now_s();
    uint64_t rows[Q4E_MAX_PLE_HEADS];
    q4e_ple_rows(c, token, e->ple_prev, rows);
    q4e_ngram_fetch(e->ng, rows, in->ple_emb);
    _mm_sfence();
    in->ple_seq = seq;
    e->st.ngram_s += now_s() - tn;

    double wait = 0, work = 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) {
        q4e_xchg *x = xc + il;
        const double a = now_s();
        while (x->req_seq != seq) { _mm_pause(); if (now_s() - a > 5) { fprintf(stderr, "q4e: step stuck at layer %u (req %d want %d)\n", il, x->req_seq, seq); exit(1); } }
        _mm_lfence();
        const double b = now_s();
        /* experts cached in VRAM come as -(id + 1): the GPU adds them */
        int32_t ids[16]; float wt[16]; int kc = 0;
        for (uint32_t k = 0; k < c->n_expert_used; k++) {
            const int32_t id = x->ids[k];
            if (id >= 0) { ids[kc] = id; wt[kc] = x->w[k]; kc++; }
            if (e->route_counts) e->route_counts[il * c->n_expert + (uint32_t)(id >= 0 ? id : -id - 1)]++;
        }
        e->st.experts += c->n_expert_used;
        e->st.experts_gpu += c->n_expert_used - (uint32_t)kc;
        if (e->null_experts || kc == 0) memset(x->y, 0, c->n_embd * sizeof(float));
        else q4e_moe_routed(e->pool, e->ms, &e->w[il], x->x, ids, wt, kc, x->y);
        _mm_sfence();
        x->done_seq = seq;
        const double d = now_s();
        wait += b - a; work += d - b;
    }
    const double a = now_s();
    while (out->seq != seq) { _mm_pause(); if (now_s() - a > 5) { fprintf(stderr, "q4e: step end stuck (%d want %d)\n", out->seq, seq); exit(1); } }
    _mm_lfence();
    wait += now_s() - a;
    const int32_t next = out->token;
    if (prob) *prob = out->prob;
    if (logits) { q4e_gpu_graph_sync(e->gpu); q4e_gpu_get_logits(e->gpu, logits); }
    e->pos++;
    e->st.tokens++;
    e->st.expert_s += work;
    e->st.wait_gpu_s += wait;
    e->st.total_s += now_s() - t0;
    return next;
}

int32_t q4e_engine_step(q4e_engine *e, int32_t token, const q4e_sampling *s, float *logits, float *prob) {
    if (!e->mtp) return step_core(e, token, s, logits, prob);
    const uint32_t p = e->pos;
    /* MTP cache entry for position p - 1 (trunk output of p - 1, token p) */
    if (e->rsaved_ok && p > 0) mtp_run(e, Q4E_MTP_FILL1, &token, (int32_t)p - 1);
    const int head = !(s == NULL && logits == NULL && prob == NULL);
    const int32_t next = step_core(e, token, s, logits, prob);
    if (head) {
        e->draft = mtp_run(e, Q4E_MTP_DRAFT1, &next, (int32_t)p);
        e->have_draft = 1;
        e->rsaved_ok = 0;
    } else {
        q4e_gpu_save_trunk_out(e->gpu);
        e->rsaved_ok = 1;
        e->have_draft = 0;
    }
    return next;
}

int q4e_engine_step_spec(q4e_engine *e, int32_t token, const q4e_sampling *s, int32_t *out, float *prob) {
    const q4e_config *c = &e->m.c;
    if (!e->mtp || !e->have_draft || e->pos + 2 > e->cap) {
        float pr;
        out[0] = q4e_engine_step(e, token, s, NULL, &pr);
        if (prob) prob[0] = pr;
        return 1;
    }
    if (token < 0 || (uint32_t)token >= c->n_vocab) { fprintf(stderr, "q4e: token %d out of range\n", token); exit(1); }
    const double t0 = now_s();
    const uint32_t p = e->pos;
    const int32_t d = e->draft;
    q4e_batch_in *bi = q4e_gpu_batch_in(e->gpu);
    q4e_tok_in *in = q4e_gpu_tok_in(e->gpu);
    in->temperature = s ? s->temperature : 0.0f;
    in->top_p = s ? s->top_p : 1.0f;
    in->top_k = s ? s->top_k : 0;
    in->seed = s ? s->seed : 0;
    bi->tokens[0] = token; bi->tokens[1] = d;
    bi->pos0 = (int32_t)p;
    const double tn = now_s();
    uint64_t rows[Q4E_MAX_PLE_HEADS];
    q4e_ple_rows(c, token, e->ple_prev, rows);
    q4e_ngram_fetch(e->ng, rows, bi->ple_emb[0]);
    int32_t prev1[4];
    memcpy(prev1, e->ple_prev, sizeof(prev1));
    q4e_ple_rows(c, d, e->ple_prev, rows);
    q4e_ngram_fetch(e->ng, rows, bi->ple_emb[1]);
    e->st.ngram_s += now_s() - tn;
    _mm_sfence();
    q4e_gpu_kv_ensure(e->gpu, (uint32_t)(e->pos + 2));
    const int32_t seq = q4e_gpu_verify_launch(e->gpu);
    q4e_xchgB *xb = q4e_gpu_xchgB(e->gpu);
    double wait = 0, work = 0;
    for (uint32_t il = 0; il < c->n_trunk; il++) serve_slot(e, xb + il, il, 2, seq, &wait, &work);
    const double a = now_s();
    while (bi->done_seq != seq) { _mm_pause(); if (now_s() - a > 10) { fprintf(stderr, "q4e: verify end stuck\n"); exit(1); } }
    _mm_lfence();
    q4e_gpu_graph_sync(e->gpu);
    wait += now_s() - a;
    const q4e_tok_out *vo = q4e_gpu_verify_out(e->gpu);
    const int32_t y1 = vo[0].token, y2 = vo[1].token;
    const double tv = now_s();
    static int prof = -1; if (prof < 0) prof = getenv("Q4E_SPEC_PROF") != NULL;
    e->st.spec_steps++;
    e->st.expert_s += work;
    e->st.wait_gpu_s += wait;
    e->st.total_s += now_s() - t0;
    int n;
    if (y1 == d) {
        out[0] = y1; out[1] = y2;
        if (prob) { prob[0] = vo[0].prob; prob[1] = vo[1].prob; }
        e->pos = p + 2;
        e->st.tokens += 2;
        e->st.spec_accepted++;
        const int32_t tk[2] = { d, y2 };
        e->draft = mtp_run(e, Q4E_MTP_DRAFT2, tk, (int32_t)p);
        n = 2;
    } else {
        q4e_gpu_spec_restore(e->gpu);
        memcpy(e->ple_prev, prev1, sizeof(prev1));
        out[0] = y1;
        if (prob) prob[0] = vo[0].prob;
        e->pos = p + 1;
        e->st.tokens += 1;
        e->draft = mtp_run(e, Q4E_MTP_DRAFT1, &y1, (int32_t)p);
        n = 1;
    }
    if (prof) fprintf(stderr, "spec: verify %.2f ms (cpu %.2f, wait %.2f), mtp %.2f ms, n %d\n", (tv - t0) * 1e3, work * 1e3, wait * 1e3, (now_s() - tv) * 1e3, n);
    e->have_draft = 1;
    e->rsaved_ok = 0;
    return n;
}


/* Prompt tokens without output: full batches of Q4E_BATCH go through the batch graph (each trunk
 * matrix read once per batch), the rest through no-head steps. */
void q4e_engine_feed(q4e_engine *e, const int32_t *toks, uint32_t n) {
    const q4e_config *c = &e->m.c;
    static int nobatch = -1;
    if (nobatch < 0) { const char *v = getenv("Q4E_NO_BATCH"); nobatch = v && *v == '1'; }
    for (uint32_t k = 0; k < n; k++)
        if (toks[k] < 0 || (uint32_t)toks[k] >= c->n_vocab) { fprintf(stderr, "q4e: token %d out of range\n", toks[k]); exit(1); }
    uint32_t i = 0;
    static uint32_t sp_min = 0;
    if (!sp_min) { const char *v = getenv("Q4E_SP_MIN"); sp_min = v && atoi(v) >= 128 ? (uint32_t)atoi(v) : 512; }
    if (!nobatch && !e->mtp && !e->route_counts && !e->null_experts && n >= sp_min && q4e_gpu_sp_ok(e->gpu)) {
        /* long prompts: the streamed prefill, layer by layer over blocks of thousands of tokens, the routed
         * experts on the GPU (copied from RAM in chunks); below ~512 tokens the copies (~1.6 s) cost more than they save */
        const uint64_t end = e->pos + n < e->cap ? e->pos + n : e->cap;
        q4e_gpu_kv_ensure(e->gpu, (uint32_t)end);         /* before sp_begin measures the free VRAM */
        const uint32_t N = q4e_gpu_sp_begin(e->gpu, (n + 127) / 128 * 128);
        if (N) {
            int32_t *th = q4e_gpu_sp_tokens(e->gpu);
            float *ph = q4e_gpu_sp_ple(e->gpu);
            while (n - i >= sp_min) {
                /* the whole rest when it fits, else full blocks; what is left under sp_min goes the usual ways */
                const uint32_t rem = n - i, nb = (rem + N - 1) / N;      /* equal blocks: each pays the copies once */
                uint32_t blk = rem <= N ? rem : ((rem + nb - 1) / nb + 127) / 128 * 128;
                if (blk > N) blk = N;
                if (e->pos + blk > e->cap) break;
                const double t0 = now_s();
                for (uint32_t b = 0; b < blk; b++) {
                    uint64_t rows[Q4E_MAX_PLE_HEADS];
                    th[b] = toks[i + b];
                    q4e_ple_rows(c, toks[i + b], e->ple_prev, rows);
                    q4e_ngram_fetch(e->ng, rows, ph + (size_t)b * 2048);
                }
                const double tg = now_s();
                e->st.ngram_s += tg - t0;
                q4e_gpu_sp_run(e->gpu, blk, (int32_t)e->pos);
                e->st.wait_gpu_s += now_s() - tg;
                e->st.experts += (uint64_t)blk * c->n_expert_used;
                e->pos += blk;
                e->st.tokens += blk;
                e->st.total_s += now_s() - t0;
                i += blk;
            }
            q4e_gpu_sp_end(e->gpu);
        }
    }
    if (!nobatch && !e->mtp && n - i >= Q4E_BBN && q4e_gpu_bb_ok(e->gpu)) {
        /* long prompts: blocks of Q4E_BBN tokens, trunk on the tensor cores, CPU experts grouped by expert */
        q4e_bb_in *bi = q4e_gpu_bb_in(e->gpu);
        q4e_xchgBB *xb = q4e_gpu_xchgBB(e->gpu);
        const uint32_t K = c->n_expert_used;
        if (!e->mbig) e->mbig = q4e_moe_big_new(c->n_embd, c->n_ff_exp, Q4E_BBH, K);
        for (; i + Q4E_BBN <= n; i += Q4E_BBN) {
            if (e->pos + Q4E_BBN > e->cap) break;
            const double t0 = now_s();
            for (uint32_t b = 0; b < Q4E_BBN; b++) bi->tokens[b] = toks[i + b];
            bi->pos0 = (int32_t)e->pos;
            const double tn = now_s();
            for (uint32_t b = 0; b < Q4E_BBN; b++) {
                uint64_t rows[Q4E_MAX_PLE_HEADS];
                q4e_ple_rows(c, toks[i + b], e->ple_prev, rows);
                q4e_ngram_fetch(e->ng, rows, bi->ple_emb[b]);
            }
            e->st.ngram_s += now_s() - tn;
            _mm_sfence();
            q4e_gpu_kv_ensure(e->gpu, (uint32_t)(e->pos + Q4E_BBN));
            const int32_t seq = q4e_gpu_bb_launch(e->gpu);
            double wait = 0, work = 0;
            for (uint32_t il = 0; il < c->n_trunk; il++)
                for (uint32_t h = 0; h < 2; h++) {
                    q4e_xchgBB *x = xb + h * Q4E_MAX_LAYERS + il;
                    const double a = now_s();
                    while (x->req_seq != seq) { _mm_pause(); if (now_s() - a > 20) { fprintf(stderr, "q4e: big batch stuck at layer %u/%u (req %d want %d)\n", il, h, x->req_seq, seq); exit(1); } }
                    _mm_lfence();
                    const double bt = now_s();
                    for (uint32_t k = 0; k < Q4E_BBH * K; k++) {
                        const int32_t id = x->ids[k];
                        if (e->route_counts) e->route_counts[il * c->n_expert + (uint32_t)(id >= 0 ? id : -id - 1)]++;
                        if (e->null_experts && id >= 0) x->ids[k] = -(id + 1);
                        if (id < 0) e->st.experts_gpu++;
                    }
                    e->st.experts += Q4E_BBH * K;
                    if (e->null_experts) memset(x->y, 0, sizeof x->y);
                    else q4e_moe_grouped(e->pool, e->mbig, &e->w[il], Q4E_BBH, &x->x[0][0], 2048, x->ids, x->w, (int)K, &x->y[0][0], 2048);
                    _mm_sfence();
                    x->done_seq = seq;
                    wait += bt - a; work += now_s() - bt;
                }
            const double a = now_s();
            while (bi->done_seq != seq) { _mm_pause(); if (now_s() - a > 20) { fprintf(stderr, "q4e: big batch end stuck\n"); exit(1); } }
            _mm_lfence();
            q4e_gpu_graph_sync(e->gpu);
            wait += now_s() - a;
            e->pos += Q4E_BBN;
            e->st.tokens += Q4E_BBN;
            e->st.expert_s += work;
            e->st.wait_gpu_s += wait;
            e->st.total_s += now_s() - t0;
        }
    }
    if (!nobatch && e->m.c.n_embd <= 2048) {
        q4e_batch_in *bi = q4e_gpu_batch_in(e->gpu);
        q4e_xchgB *xb = q4e_gpu_xchgB(e->gpu);
        for (; i + Q4E_BATCH <= n; i += Q4E_BATCH) {
            if (e->pos + Q4E_BATCH > e->cap) break;
            double t0 = now_s();
            for (uint32_t b = 0; b < Q4E_BATCH; b++) bi->tokens[b] = toks[i + b];
            bi->pos0 = (int32_t)e->pos;
            const double tn = now_s();
            for (uint32_t b = 0; b < Q4E_BATCH; b++) {
                uint64_t rows[Q4E_MAX_PLE_HEADS];
                q4e_ple_rows(c, toks[i + b], e->ple_prev, rows);
                q4e_ngram_fetch(e->ng, rows, bi->ple_emb[b]);
            }
            e->st.ngram_s += now_s() - tn;
            _mm_sfence();
            q4e_gpu_kv_ensure(e->gpu, (uint32_t)(e->pos + Q4E_BATCH));
            const int32_t seq = q4e_gpu_batch_launch(e->gpu);
            double wait = 0, work = 0;
            for (uint32_t il = 0; il < c->n_trunk; il++)
                for (uint32_t h = 0; h < 2; h++) {
                    q4e_xchgB *x = xb + h * Q4E_MAX_LAYERS + il;
                    const double a = now_s();
                    while (x->req_seq != seq) { _mm_pause(); if (now_s() - a > 5) { fprintf(stderr, "q4e: batch stuck at layer %u/%u (req %d want %d)\n", il, h, x->req_seq, seq); exit(1); } }
                    _mm_lfence();
                    const double bt = now_s();
                    int32_t ids[Q4E_HALF][16]; float wt[Q4E_HALF][16]; int kc[Q4E_HALF];
                    const float *xs[Q4E_HALF]; float *ys[Q4E_HALF]; const int32_t *ip[Q4E_HALF]; const float *wp[Q4E_HALF];
                    for (uint32_t b = 0; b < Q4E_HALF; b++) {
                        kc[b] = 0;
                        for (uint32_t k = 0; k < c->n_expert_used; k++) {
                            const int32_t id = x->ids[b][k];
                            if (id >= 0) { ids[b][kc[b]] = id; wt[b][kc[b]] = x->w[b][k]; kc[b]++; }
                            if (e->route_counts) e->route_counts[il * c->n_expert + (uint32_t)(id >= 0 ? id : -id - 1)]++;
                        }
                        if (e->null_experts) kc[b] = 0;
                        e->st.experts += c->n_expert_used;
                        e->st.experts_gpu += c->n_expert_used - (uint32_t)kc[b];
                        xs[b] = x->x[b]; ys[b] = x->y[b]; ip[b] = ids[b]; wp[b] = wt[b];
                    }
                    q4e_moe_routed_multi(e->pool, e->ms, &e->w[il], Q4E_HALF, xs, ip, wp, kc, ys);
                    _mm_sfence();
                    x->done_seq = seq;
                    wait += bt - a; work += now_s() - bt;
                }
            const double a = now_s();
            while (bi->done_seq != seq) { _mm_pause(); if (now_s() - a > 5) { fprintf(stderr, "q4e: batch end stuck\n"); exit(1); } }
            _mm_lfence();
            q4e_gpu_graph_sync(e->gpu);
            wait += now_s() - a;
            if (e->mtp) {   /* MTP cache entries for positions pos0 - 1 .. pos0 + 14 */
                const double tm = now_s();
                mtp_run(e, Q4E_MTP_FILL16, toks + i, (int32_t)e->pos - 1);
                e->rsaved_ok = 1;
                e->have_draft = 0;
                t0 += now_s() - tm;   /* mtp_run accounts for itself */
            }
            e->pos += Q4E_BATCH;
            e->st.tokens += Q4E_BATCH;
            e->st.expert_s += work;
            e->st.wait_gpu_s += wait;
            e->st.total_s += now_s() - t0;
        }
    }
    for (; i < n; i++) q4e_engine_step(e, toks[i], NULL, NULL, NULL);
}

void q4e_engine_stats_get(const q4e_engine *e, q4e_engine_stats *s) { *s = e->st; }
void q4e_engine_stats_reset(q4e_engine *e) { memset(&e->st, 0, sizeof(e->st)); }
