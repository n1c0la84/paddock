#ifndef Q4E_ENGINE_H
#define Q4E_ENGINE_H

#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The hybrid engine: trunk on the GPU as one CUDA Graph per token, routed experts on
 * the CPU pool, n-gram rows from the SSD. One token in, one sampled token out. */

typedef struct q4e_engine q4e_engine;

typedef struct {
    float temperature;   /* <= 0: greedy */
    float top_p;         /* 0 or 1: off */
    uint32_t top_k;      /* 0: 256 (the kernel's limit) */
    uint32_t seed;
} q4e_sampling;

typedef struct {
    uint32_t ctx;            /* context capacity in tokens (default 8192) */
    int threads;             /* CPU expert threads, 0 = all P and E cores */
    uint64_t ngram_cache;    /* rows in the n-gram RAM cache (default 1M) */
    int ngram_mmap;          /* read n-grams through the mapping instead of unbuffered I/O */
    int verbose;
    const char *expert_stats;  /* routing counts (uint32 [n_trunk][n_expert]) ranking experts for the VRAM cache;
                                  NULL: env Q4E_EXPERT_STATS, else an even spread over the layers */
    int expert_cache;          /* 0: default (on), -1: off */
    uint32_t vram_reserve_mb;  /* VRAM left free after the expert cache (default 640) */
    int warm;                  /* 1: read and fault in the CPU-side expert pages at startup */
} q4e_engine_opts;

typedef struct {
    uint64_t tokens;
    double total_s;          /* wall time inside q4e_engine_step */
    double expert_s;         /* CPU time computing routed experts */
    double wait_gpu_s;       /* CPU time spinning for the GPU (expert requests and the final token) */
    double ngram_s;          /* n-gram fetch */
    uint64_t experts, experts_gpu;   /* routed expert evaluations, and those served from VRAM */
    uint64_t spec_steps, spec_accepted;   /* MTP: verify passes, and drafts accepted */
} q4e_engine_stats;

q4e_engine *q4e_engine_new(const char *model_path, const q4e_engine_opts *opts);
void q4e_engine_free(q4e_engine *e);
const q4e_model *q4e_engine_model(const q4e_engine *e);
void q4e_engine_reset(q4e_engine *e);        /* new sequence at position 0 */
uint32_t q4e_engine_pos(const q4e_engine *e);
/* Sequence state to/from a file (recurrent states and the used part of the caches); load returns the
 * restored position or -1. Lets a host switch between conversations without feeding them again. */
int64_t q4e_engine_state_save(q4e_engine *e, const char *path);
int64_t q4e_engine_state_load(q4e_engine *e, const char *path);
/* Feeds `token` at the current position and returns the sampled next token.
 * logits (n_vocab floats) is filled when non-NULL. With s, logits and prob all NULL the token is
 * a prompt token: the output head is skipped and -1 is returned. */
int32_t q4e_engine_step(q4e_engine *e, int32_t token, const q4e_sampling *s, float *logits, float *prob);
/* Prompt tokens (no output), batched on the GPU where possible. */
void q4e_engine_feed(q4e_engine *e, const int32_t *toks, uint32_t n);
/* MTP speculative step (needs env Q4E_MTP=1 when the engine is created): feeds `token` and, when a draft
 * is available, the draft after it in one verify pass. Writes 1 or 2 sampled tokens to out (prob, if
 * non-NULL, gets their probabilities) and returns how many. The output is the same as with
 * q4e_engine_step: the samples depend only on the logits, the seed and the position. */
int q4e_engine_step_spec(q4e_engine *e, int32_t token, const q4e_sampling *s, int32_t *out, float *prob);
int q4e_engine_mtp(const q4e_engine *e);
/* Presence penalty for the next samples, with the tokens already present (n = 0: none). */
void q4e_engine_set_presence(q4e_engine *e, float presence, const int32_t *ids, int n);
/* Parallel sequences: n extra slots (1..n), any set of them decoded together by q4e_engine_par_step; slot 0 is the sequence the
 * other calls work on. A host moves a sequence between slots with q4e_engine_par_swap. Needs MTP off. */
int q4e_engine_par_init(q4e_engine *e, uint32_t n);
uint32_t q4e_engine_par_n(const q4e_engine *e);
uint64_t q4e_engine_vram_free(q4e_engine *e);
uint64_t q4e_engine_state_per_pos(q4e_engine *e);
uint32_t q4e_engine_par_pos(const q4e_engine *e, uint32_t k);
void q4e_engine_par_swap(q4e_engine *e, uint32_t i, uint32_t j);
void q4e_engine_par_reset(q4e_engine *e, uint32_t k);
void q4e_engine_par_presence(q4e_engine *e, uint32_t k, float presence, const int32_t *ids, int n);
int q4e_engine_par_step(q4e_engine *e, uint32_t n, const uint32_t *slots, const int32_t *tokens, const q4e_sampling *s, int32_t *out);
void q4e_engine_stats_get(const q4e_engine *e, q4e_engine_stats *s);
void q4e_engine_stats_reset(q4e_engine *e);

#ifdef __cplusplus
}
#endif

#endif
