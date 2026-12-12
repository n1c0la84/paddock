/* Flat C API of the hybrid engine, exported from q4e.dll (used by py/q4server.py via ctypes). */
#include "engine.h"
#include <string.h>

#define API __declspec(dllexport)

API void *q4e_api_new(const char *path, uint32_t ctx, int threads, const char *expert_stats, uint32_t vram_reserve_mb, int verbose) {
    q4e_engine_opts o;
    memset(&o, 0, sizeof o);
    o.ctx = ctx; o.threads = threads; o.ngram_cache = 1u << 20; o.verbose = verbose;
    o.expert_stats = expert_stats && *expert_stats ? expert_stats : NULL;
    o.vram_reserve_mb = vram_reserve_mb;
    o.warm = 1;
    return q4e_engine_new(path, &o);
}
API void q4e_api_free(void *e) { q4e_engine_free((q4e_engine *)e); }
API void q4e_api_reset(void *e) { q4e_engine_reset((q4e_engine *)e); }
API int64_t q4e_api_state_save(void *e, const char *path) { return q4e_engine_state_save((q4e_engine *)e, path); }
API int64_t q4e_api_state_load(void *e, const char *path) { return q4e_engine_state_load((q4e_engine *)e, path); }
API uint32_t q4e_api_pos(void *e) { return q4e_engine_pos((q4e_engine *)e); }
API uint32_t q4e_api_n_vocab(void *e) { return q4e_engine_model((q4e_engine *)e)->c.n_vocab; }
/* Feeds token at the current position; returns the sampled next token (and its probability). */
API int32_t q4e_api_step(void *e, int32_t token, float temperature, float top_p, uint32_t top_k, uint32_t seed, float *prob) {
    q4e_sampling s = { temperature, top_p, top_k, seed };
    return q4e_engine_step((q4e_engine *)e, token, &s, NULL, prob);
}
/* MTP speculative step (engine created with env Q4E_MTP=1): writes 1 or 2 sampled tokens to out
 * (probabilities to prob) and returns how many; with 2, the first one has already been fed. */
API int q4e_api_step_spec(void *e, int32_t token, float temperature, float top_p, uint32_t top_k, uint32_t seed, int32_t *out, float *prob) {
    q4e_sampling s = { temperature, top_p, top_k, seed };
    return q4e_engine_step_spec((q4e_engine *)e, token, &s, out, prob);
}
API int q4e_api_mtp(void *e) { return q4e_engine_mtp((q4e_engine *)e); }
/* Presence penalty for the next samples; ids: the tokens already present in the text being generated. */
API void q4e_api_set_presence(void *e, float presence, const int32_t *ids, int n) { q4e_engine_set_presence((q4e_engine *)e, presence, ids, n); }
/* Feeds n tokens; returns the token sampled after the last one. */
API int32_t q4e_api_feed(void *e, const int32_t *tokens, int n, float temperature, float top_p, uint32_t top_k, uint32_t seed) {
    q4e_sampling s = { temperature, top_p, top_k, seed };
    int32_t next = -1;
    if (n > 1) q4e_engine_feed((q4e_engine *)e, tokens, (uint32_t)(n - 1));
    if (n > 0) next = q4e_engine_step((q4e_engine *)e, tokens[n - 1], &s, NULL, NULL);
    return next;
}
/* out: tokens, total_s, expert_s, wait_gpu_s, ngram_s, experts, experts_gpu, spec_steps, spec_accepted */
API void q4e_api_stats(void *e, double *out) {
    q4e_engine_stats st;
    q4e_engine_stats_get((q4e_engine *)e, &st);
    out[0] = (double)st.tokens; out[1] = st.total_s; out[2] = st.expert_s; out[3] = st.wait_gpu_s; out[4] = st.ngram_s;
    out[5] = (double)st.experts; out[6] = (double)st.experts_gpu;
    out[7] = (double)st.spec_steps; out[8] = (double)st.spec_accepted;
}
/* Feeds a token and copies its logits (n_vocab floats): for tests that compare the distributions. */
API void q4e_api_step_logits(void *e, int32_t token, float *logits) { q4e_engine_step((q4e_engine *)e, token, NULL, logits, NULL); }
/* Feeds tokens without logits (all of them; no sampled token). */
API void q4e_api_feed_all(void *e, const int32_t *tokens, int n) { if (n > 0) q4e_engine_feed((q4e_engine *)e, tokens, (uint32_t)n); }
/* Parallel sequences (engine.h): slots 1..n decoded together; slot 0 is the one the calls above work on. */
API int q4e_api_par_init(void *e, uint32_t n) { return q4e_engine_par_init((q4e_engine *)e, n); }
API uint32_t q4e_api_par_pos(void *e, uint32_t k) { return q4e_engine_par_pos((q4e_engine *)e, k); }
API void q4e_api_par_swap(void *e, uint32_t i, uint32_t j) { q4e_engine_par_swap((q4e_engine *)e, i, j); }
API void q4e_api_par_reset(void *e, uint32_t k) { q4e_engine_par_reset((q4e_engine *)e, k); }
API void q4e_api_par_presence(void *e, uint32_t k, float presence, const int32_t *ids, int n) {
    q4e_engine_par_presence((q4e_engine *)e, k, presence, ids, n);
}
/* tokens[r] goes to slots[r] (increasing, >= 1); temperature/top_p/top_k/seed are per row; out[r] gets the sampled tokens. */
API int q4e_api_par_step(void *e, uint32_t n, const uint32_t *slots, const int32_t *tokens, const float *temperature, const float *top_p,
                         const uint32_t *top_k, const uint32_t *seed, int32_t *out) {
    q4e_sampling s[8];
    if (n > 8) return -1;
    for (uint32_t r = 0; r < n; r++) { s[r].temperature = temperature[r]; s[r].top_p = top_p[r]; s[r].top_k = top_k[r]; s[r].seed = seed[r]; }
    return q4e_engine_par_step((q4e_engine *)e, n, slots, tokens, s, out);
}
API uint64_t q4e_api_vram_free(void *e) { return q4e_engine_vram_free((q4e_engine *)e); }
API uint64_t q4e_api_state_per_pos(void *e) { return q4e_engine_state_per_pos((q4e_engine *)e); }
