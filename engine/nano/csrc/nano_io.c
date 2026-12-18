/* Nano decode: the routed experts as pages. All the RAM given to the experts is one cache of slots, each holding one
 * expert exactly as released (MXFP4, 3.34 MB), read from the official safetensors files (its 4 tensors are
 * contiguous there) with unbuffered overlapped requests. A missing expert is read on demand into the slot used least
 * recently (LRU), as an operating system pages memory. The cache starts filled with the experts that the calibration
 * text routes to most. Experts kept in VRAM are skipped (the CUDA graph computes them).
 *
 * nano_layer() does one token's routed experts of one MoE layer: it issues the reads of the missing ones, computes
 * the present ones with nano_moe while the disk works, then waits and computes the rest. No threads.
 */
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#define EXPORT __declspec(dllexport)
#define NL 128
#define NE 512
#define EXP_BYTES 3342336
#define SLOT_BYTES (EXP_BYTES + 2 * 4096)
#define MAXF 8
#define W1S 1572864
#define W2Q 1671168
#define W2S 3244032

int nano_moe(int ne, const uint8_t *fmt, const uint8_t *const *w1q, const uint8_t *const *w1s, const uint8_t *const *w2q,
             const uint8_t *const *w2s, const int *off, const int *tok, const float *wt, int nt, const float *lat, float *out,
             float clamp);

typedef struct { uint8_t gpu, file; int64_t off; } ent_t;
typedef struct { int L, e, state; uint64_t used; uint8_t *buf; int delta; OVERLAPPED ov; } slot_t;   /* 0 empty 1 reading 2 ready */

static ent_t tab[NL][NE];
static int slot_of[NL][NE];
static HANDLE files[MAXF];
static slot_t *slots;
static int nslots;
static uint64_t clock_;
static int64_t st_read, st_hit, st_inflight;

EXPORT int nano_io_init(const wchar_t *const *paths, int nf, int n) {
    for (int i = 0; i < nf && i < MAXF; i++) {
        files[i] = CreateFileW(paths[i], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                               FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, NULL);
        if (files[i] == INVALID_HANDLE_VALUE) return -1;
    }
    memset(slot_of, 0xff, sizeof slot_of);
    slots = calloc(n, sizeof(slot_t));
    if (!slots) return -2;
    for (nslots = 0; nslots < n; nslots++) {
        slot_t *s = &slots[nslots];
        s->buf = VirtualAlloc(NULL, SLOT_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!s->buf) break;                 /* fewer slots than asked: the caller reads nano_io_slots() */
        s->ov.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
        s->L = -1;
    }
    return 0;
}

EXPORT int nano_io_slots(void) { return nslots; }

EXPORT void nano_io_set(int L, int e, int gpu, int file, int64_t off) {
    tab[L][e].gpu = (uint8_t)gpu; tab[L][e].file = (uint8_t)file; tab[L][e].off = off;
}

EXPORT void nano_io_stats(int64_t *out) { out[0] = st_read; out[1] = st_hit; out[2] = st_inflight; }

static void drop(slot_t *s) {
    if (s->L >= 0) slot_of[s->L][s->e] = -1;
    s->L = -1; s->state = 0;
}

static void poll(slot_t *s) {
    if (s->state == 1 && HasOverlappedIoCompleted(&s->ov)) {
        DWORD got;
        if (GetOverlappedResult(files[tab[s->L][s->e].file], &s->ov, &got, FALSE)) s->state = 2;
        else drop(s);
    }
}

/* the least recently used slot that is not being read and that the current layer does not use */
static slot_t *victim(int L) {
    slot_t *best = NULL;
    for (int i = 0; i < nslots; i++) {
        slot_t *s = &slots[i];
        poll(s);
        if (!s->state) return s;
        if (s->state == 1 || s->L == L) continue;
        if (!best || s->used < best->used) best = s;
    }
    return best;
}

static slot_t *issue(int L, int e, slot_t *s) {
    if (!s) return NULL;
    drop(s);
    const ent_t *t = &tab[L][e];
    int64_t a0 = t->off & ~(int64_t)4095;
    DWORD n = (DWORD)((t->off + EXP_BYTES - a0 + 4095) & ~(int64_t)4095);
    s->L = L; s->e = e; s->delta = (int)(t->off - a0); s->used = ++clock_;
    ResetEvent(s->ov.hEvent);
    memset(&s->ov, 0, offsetof(OVERLAPPED, hEvent));
    s->ov.Offset = (DWORD)(a0 & 0xFFFFFFFF); s->ov.OffsetHigh = (DWORD)(a0 >> 32);
    if (!ReadFile(files[t->file], s->buf, n, NULL, &s->ov) && GetLastError() != ERROR_IO_PENDING) { s->L = -1; return NULL; }
    s->state = 1;
    slot_of[L][e] = (int)(s - slots);
    st_read++;
    return s;
}

static int wait_slot(slot_t *s) {
    if (s->state == 1) {
        DWORD got;
        if (!GetOverlappedResult(files[tab[s->L][s->e].file], &s->ov, &got, TRUE)) { drop(s); return -1; }
        s->state = 2;
    }
    return 0;
}

/* Fills the cache with these experts (the most used first), keeping depth reads in flight. Returns how many. */
EXPORT int nano_io_fill(const int *Ls, const int *es, int n, int depth) {
    int k = 0;
    for (int i = 0; i < n && i < nslots; i++) {
        slot_t *s = &slots[i];
        if (i >= depth && wait_slot(&slots[i - depth])) return -1;
        if (!issue(Ls[i], es[i], s)) return -1;
        s->used = (uint64_t)(n - i);            /* the most used is the most recent */
        k++;
    }
    for (int i = (k > depth ? k - depth : 0); i < k; i++)
        if (wait_slot(&slots[i])) return -1;
    clock_ = (uint64_t)n + 1;
    return k;
}

/* The expert's bytes when it is in the cache and ready (for the prefill), else NULL. */
EXPORT const uint8_t *nano_io_where(int L, int e) {
    int i = slot_of[L][e];
    if (i < 0) return NULL;
    poll(&slots[i]);
    return slots[i].state == 2 ? slots[i].buf + slots[i].delta : NULL;
}

/* pack: [ids(topk) | wts(topk) | lat(768) | ...] as floats; out[768] = the sum of the token's experts not in VRAM */
EXPORT int nano_layer(int L, const float *pack, int topk, float *out, float clamp) {
    const float *wts = pack + topk, *lat = pack + 2 * topk;
    const uint8_t *pr[2][4][16];
    uint8_t fm[16] = {0};
    int off[17], tok[16] = {0}, n0 = 0, n1 = 0;
    float wt[2][16];
    slot_t *wait[16];
    for (int i = 0; i <= 16; i++) off[i] = i;
    for (int j = 0; j < topk && j < 16; j++) {
        int e = (int)pack[j];
        if (tab[L][e].gpu) continue;
        int i = slot_of[L][e];
        slot_t *s = i >= 0 ? &slots[i] : NULL;
        if (s) { poll(s); if (s->state == 2) st_hit++; else st_inflight++; }
        else s = issue(L, e, victim(L));
        if (!s) return -3;
        s->used = ++clock_;
        if (s->state == 2) {
            const uint8_t *b = s->buf + s->delta;
            pr[0][0][n0] = b; pr[0][1][n0] = b + W1S; pr[0][2][n0] = b + W2Q; pr[0][3][n0] = b + W2S;
            wt[0][n0++] = wts[j];
        } else {
            wait[n1] = s; wt[1][n1++] = wts[j];
        }
    }
    if (n0) { if (nano_moe(n0, fm, pr[0][0], pr[0][1], pr[0][2], pr[0][3], off, tok, wt[0], 1, lat, out, clamp)) return -1; }
    else memset(out, 0, 768 * sizeof(float));
    if (n1) {
        float o2[768];
        for (int i = 0; i < n1; i++) {
            if (wait_slot(wait[i])) return -2;
            const uint8_t *b = wait[i]->buf + wait[i]->delta;
            pr[1][0][i] = b; pr[1][1][i] = b + W1S; pr[1][2][i] = b + W2Q; pr[1][3][i] = b + W2S;
        }
        if (nano_moe(n1, fm, pr[1][0], pr[1][1], pr[1][2], pr[1][3], off, tok, wt[1], 1, lat, o2, clamp)) return -1;
        for (int c = 0; c < 768; c++) out[c] += o2[c];
    }
    return 0;
}

/* A short prefill chunk (T tokens) through the paged cache: the missing experts are read into it (they are what this
 * conversation uses), the present ones are computed meanwhile. ids/wts [T*topk] (int32 ids, float weights),
 * lat [T*768], out [T*768]. At most 512 distinct experts per call (one layer). */
EXPORT int nano_layer_multi(int L, int T, int topk, const int *ids, const float *wts, const float *lat, float *out, float clamp) {
    static int cnt[NE], first[NE], order[NE], nxt[16384], tokv[16384];
    static float wv[16384];
    static const uint8_t *pr[2][4][NE];
    static uint8_t fm[NE];
    static int off[2][NE + 1], tk[2][16384];
    static float wt[2][16384];
    static slot_t *wslot[NE];
    static float o2[1 << 20];
    if (T * topk > 16384 || T * 768 > (1 << 20)) return -4;
    memset(cnt, 0, sizeof cnt);
    memset(first, 0xff, sizeof first);
    int ne = 0;
    for (int i = T * topk - 1; i >= 0; i--) {          /* per expert: a list of its (token, weight) */
        int e = ids[i];
        if (tab[L][e].gpu) continue;
        if (!cnt[e]++) order[ne++] = e;
        nxt[i] = first[e]; first[e] = i;
        tokv[i] = i / topk; wv[i] = wts[i];
    }
    int n[2] = {0, 0}, it[2] = {0, 0};
    off[0][0] = off[1][0] = 0;
    for (int x = 0; x < ne; x++) {
        int e = order[x], i = slot_of[L][e];
        slot_t *s = i >= 0 ? &slots[i] : NULL;
        if (s) poll(s);
        else s = issue(L, e, victim(L));
        if (!s) return -3;
        s->used = ++clock_;
        int g = s->state == 2 ? 0 : 1, k = n[g]++;
        if (g) wslot[k] = s;
        else {
            const uint8_t *b = s->buf + s->delta;
            pr[0][0][k] = b; pr[0][1][k] = b + W1S; pr[0][2][k] = b + W2Q; pr[0][3][k] = b + W2S;
        }
        for (int j = first[e]; j >= 0; j = nxt[j]) { tk[g][it[g]] = tokv[j]; wt[g][it[g]++] = wv[j]; }
        off[g][k + 1] = it[g];
    }
    memset(fm, 0, sizeof fm);
    if (n[0]) { if (nano_moe(n[0], fm, pr[0][0], pr[0][1], pr[0][2], pr[0][3], off[0], tk[0], wt[0], T, lat, out, clamp)) return -1; }
    else memset(out, 0, (size_t)T * 768 * sizeof(float));
    if (n[1]) {
        for (int k = 0; k < n[1]; k++) {
            if (wait_slot(wslot[k])) return -2;
            const uint8_t *b = wslot[k]->buf + wslot[k]->delta;
            pr[1][0][k] = b; pr[1][1][k] = b + W1S; pr[1][2][k] = b + W2Q; pr[1][3][k] = b + W2S;
        }
        if (nano_moe(n[1], fm, pr[1][0], pr[1][1], pr[1][2], pr[1][3], off[1], tk[1], wt[1], T, lat, o2, clamp)) return -1;
        for (size_t c = 0; c < (size_t)T * 768; c++) out[c] += o2[c];
    }
    return 0;
}

/* Releases the cache and the files (the engine is being unloaded). */
EXPORT void nano_io_free(void) {
    for (int i = 0; i < nslots; i++) {
        if (slots[i].state == 1) { DWORD got; GetOverlappedResult(files[tab[slots[i].L][slots[i].e].file], &slots[i].ov, &got, TRUE); }
        VirtualFree(slots[i].buf, 0, MEM_RELEASE);
        CloseHandle(slots[i].ov.hEvent);
    }
    free(slots); slots = NULL; nslots = 0;
    for (int i = 0; i < MAXF; i++) if (files[i]) { CloseHandle(files[i]); files[i] = NULL; }
    memset(slot_of, 0xff, sizeof slot_of);
}
