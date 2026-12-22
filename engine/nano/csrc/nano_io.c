/* Nano decode: the routed experts as pages. All the RAM given to the experts is one cache of slots, each holding one
 * expert exactly as released (MXFP4, 3.34 MB), read from the official safetensors files (its 4 tensors are
 * contiguous there) with unbuffered overlapped requests. A missing expert is read on demand into the slot used least
 * recently (LRU), as an operating system pages memory. The cache starts filled with the experts that the calibration
 * text routes to most. Experts kept in VRAM are skipped (the CUDA graph computes them).
 *
 * nano_layer() does one token's routed experts of one MoE layer: it issues the reads of the missing ones, computes
 * the present ones with nano_moe while the disk works, then waits and computes the rest.
 */
#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#define EXPORT __declspec(dllexport)
#else
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>
#define EXPORT
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#define NL 128
#define NE 512
static int EXP_BYTES = 3342336;                 /* the expert layout: nano_io_layout() changes it before init */
#define SLOT_BYTES (EXP_BYTES + 2 * 4096)
#define MAXF 256
static int W1S = 1572864, W2Q = 1671168, W2S = 3244032;   /* offsets in an expert's bytes (official layout) */
static uint8_t g_fmt = 0;                       /* nano_moe format bits for every expert: 2 = w2 in q2k */

/* experts_m.bin (DS4's recipe): w1 MXFP4 as released, w2 q2k, 2703360 bytes; the default is the official layout */
EXPORT void nano_io_layout(int exp_bytes, int fmt) {
    EXP_BYTES = exp_bytes; g_fmt = (uint8_t)fmt;
    W1S = (fmt & 1) ? 4096 * 3 * 84 : 1572864;              /* w1 in q2k: 4096 rows x 3 x 84 bytes, no scale tensor */
    W2Q = (fmt & 1) ? 4096 * 3 * 84 : 1671168;
    W2S = (fmt & 2) ? exp_bytes : 3244032;
}

int nano_moe(int ne, const uint8_t *fmt, const uint8_t *const *w1q, const uint8_t *const *w1s, const uint8_t *const *w2q,
             const uint8_t *const *w2s, const int *off, const int *tok, const float *wt, int nt, const float *lat, float *out,
             float clamp);

typedef struct { uint8_t gpu, file; int64_t off; } ent_t;
typedef struct slot {
    int L, e, state, pre; uint64_t used; uint8_t *buf; int delta; int prev, next;
#ifdef _WIN32
    OVERLAPPED ov, ov2, ov3, ov4;
#else
    struct slot *queued;
    int fd;
    int64_t offset;
    _Atomic int done;    /* 0 pending, 1 complete, -1 short read or error */
#endif
} slot_t;
#define OVS(s) { &(s)->ov, &(s)->ov2, &(s)->ov3, &(s)->ov4 }   /* 0 empty 1 reading 2 ready */

static ent_t tab[NL][NE];
static int slot_of[NL][NE];
#ifdef _WIN32
static HANDLE files[MAXF];
static int g_ws;
#endif
static slot_t *slots;
static int nslots;
static uint64_t clock_;
static int g_locked;     /* g_ws: only a working-set minimum that holds the cache, no locked pages */
EXPORT int nano_io_locked(void) { return g_locked; }
static int64_t st_read, st_hit, st_inflight, st_pre, st_pre_used;
static int lru_head = -1, lru_tail = -1;
static int g_next = -1, g_next2 = -1;     /* pred2 (the MoE after the next) at pack[3 topk + 768] when g_next2 >= 0 */                            /* the next MoE layer (nano_token sets it): its predicted experts are read ahead */           /* most recently used first; empty slots at the tail */

static void lru_unlink(int i) {
    slot_t *s = &slots[i];
    if (s->prev >= 0) slots[s->prev].next = s->next; else lru_head = s->next;
    if (s->next >= 0) slots[s->next].prev = s->prev; else lru_tail = s->prev;
    s->prev = s->next = -1;
}
static void lru_front(int i) {
    lru_unlink(i);
    slot_t *s = &slots[i];
    s->next = lru_head; s->prev = -1;
    if (lru_head >= 0) slots[lru_head].prev = i; else lru_tail = i;
    lru_head = i;
}
static void lru_back(int i) {
    lru_unlink(i);
    slot_t *s = &slots[i];
    s->prev = lru_tail; s->next = -1;
    if (lru_tail >= 0) slots[lru_tail].next = i; else lru_head = i;
    lru_tail = i;
}
static void use(slot_t *s) { s->used = ++clock_; lru_front((int)(s - slots)); }
static int cmp_used(const void *a, const void *b) {
    const uint64_t x = slots[*(const int *)a].used, y = slots[*(const int *)b].used;
    return x < y ? 1 : x > y ? -1 : 0;
}
static void lru_rebuild(void) {                    /* the list in the order of the used counters */
    int *o = malloc(sizeof(int) * (size_t)nslots);
    for (int i = 0; i < nslots; i++) { o[i] = i; slots[i].prev = slots[i].next = -1; }
    qsort(o, nslots, sizeof(int), cmp_used);
    lru_head = nslots ? o[0] : -1; lru_tail = nslots ? o[nslots - 1] : -1;
    for (int i = 0; i < nslots; i++) {
        slots[o[i]].prev = i ? o[i - 1] : -1;
        slots[o[i]].next = i + 1 < nslots ? o[i + 1] : -1;
    }
    free(o);
}

static int64_t tk_issue, tk_stall, n_stall, tk_wait, tk_cpu;
static int g_async;
static int g_skip_rank = 64;
static int64_t st_skip;
static int g_skip_miss;
static float *g_rb;
static const float *g_rb0;
#ifdef _WIN32
/* The routed experts on the integrated GPU (nano_igpu.c, NANO_IGPU=1): the slots are then one block it reads. */
int nano_igpu_init(const void *base, size_t bytes, unsigned w1s, unsigned w2q);
int nano_igpu_submit(int k, int n, const uint8_t *const *ptr, const float *wt, const float *lat, float clamp);
int nano_igpu_finish(float *out);
static int g_igpu;
static uint8_t *g_slab;

EXPORT int nano_io_igpu(void) { return g_igpu; }

EXPORT int nano_io_init(const wchar_t *const *paths, int nf, int n) {
    for (int i = 0; i < nf && i < MAXF; i++) {
        files[i] = CreateFileW(paths[i], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                               FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, NULL);
        if (files[i] == INVALID_HANDLE_VALUE) return -1;
    }
    memset(slot_of, 0xff, sizeof slot_of);
    slots = calloc(n, sizeof(slot_t));
    if (!slots) return -2;
    {   /* a working set that holds the whole cache, so the slots can be locked: an unbuffered read into a locked,
         * resident buffer costs the kernel no page faults when it probes and locks the pages */
        SIZE_T mn, mx;
        GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx);
        const SIZE_T need = (SIZE_T)n * SLOT_BYTES + ((SIZE_T)512 << 20);
        g_ws = getenv("NANO_WS") != NULL;
        g_locked = !(getenv("NANO_LOCK") || g_ws) ? 0 : SetProcessWorkingSetSizeEx(GetCurrentProcess(), mn + need, mx + need + ((SIZE_T)1 << 30), QUOTA_LIMITS_HARDWS_MIN_DISABLE);
    }
    {
        const char *v = getenv("NANO_IGPU");
        g_igpu = v && atoi(v) && (g_fmt & 2) && !(g_fmt & 1);     /* MXFP4 w1, q2k w2: the formats its kernels read */
        if (g_igpu) {
            g_slab = VirtualAlloc(NULL, (SIZE_T)n * SLOT_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!g_slab) g_igpu = 0;
        }
    }
    for (nslots = 0; nslots < n; nslots++) {
        slot_t *s = &slots[nslots];
        s->buf = g_slab ? g_slab + (SIZE_T)nslots * SLOT_BYTES : VirtualAlloc(NULL, SLOT_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!s->buf) break;                 /* fewer slots than asked: the caller reads nano_io_slots() */
        if (g_locked && !g_ws && !VirtualLock(s->buf, SLOT_BYTES)) g_locked = 0;
        s->ov.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
        s->ov2.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
        s->ov3.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
        s->ov4.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL);
        s->L = -1;
    }
    lru_rebuild();
    if (g_igpu && nano_igpu_init(g_slab, (size_t)nslots * SLOT_BYTES, (unsigned)W1S, (unsigned)W2Q)) {
        fprintf(stderr, "nano_io: iGPU not available, the experts stay on the CPU\n");
        g_igpu = 0;
    }
    return 0;
}

#else
#include "nano_io_linux.h"
#endif

EXPORT int nano_io_slots(void) { return nslots; }

EXPORT void nano_io_set(int L, int e, int gpu, int file, int64_t off) {
    tab[L][e].gpu = (uint8_t)gpu; tab[L][e].file = (uint8_t)file; tab[L][e].off = off;
}

EXPORT void nano_io_stats(int64_t *out) { out[0] = st_read; out[1] = st_hit; out[2] = st_inflight; out[3] = st_pre; out[4] = st_pre_used; }

/* Route prior: the decode's router biases live in mapped host memory (g_rb, [NL][NE]); an expert in the RAM cache
 * gets g_prior on top of its base bias g_rb0 (the experts in VRAM have it in g_rb0 already), so the router prefers
 * the experts it can have without the SSD. The weights of the chosen experts do not change (they come from the
 * sigmoid alone). nano_io_prior(NULL, NULL, 0) turns it off. */
static float g_prior;
static void rb_set(int L, int e, int on) { if (g_rb) g_rb[L * NE + e] = g_rb0[L * NE + e] + (on ? g_prior : 0.f); }
EXPORT void nano_io_prior(float *rb, const float *rb0, float w) {
    g_rb = rb; g_rb0 = rb0; g_prior = w;
    if (rb)
        for (int L = 0; L < NL; L++)
            for (int e = 0; e < NE; e++) rb_set(L, e, slot_of[L][e] >= 0);
}

static void drop(slot_t *s) {
    if (s->L >= 0) { slot_of[s->L][s->e] = -1; rb_set(s->L, s->e, 0); }
    s->L = -1; s->state = 0; s->pre = 0;
    lru_back((int)(s - slots));
}

static void poll(slot_t *s) {
#ifdef _WIN32
    if (s->state == 1 && HasOverlappedIoCompleted(&s->ov) && HasOverlappedIoCompleted(&s->ov2) &&
        HasOverlappedIoCompleted(&s->ov3) && HasOverlappedIoCompleted(&s->ov4)) {
        DWORD got; int ok = 1;
        OVERLAPPED *o[4] = OVS(s);
        for (int i = 0; i < 4; i++) ok &= GetOverlappedResult(files[tab[s->L][s->e].file], o[i], &got, FALSE) != 0;
        if (ok) s->state = 2;
        else drop(s);
    }
#else
    if (s->state == 1) {
        int done = atomic_load_explicit(&s->done, memory_order_acquire);
        if (done > 0) s->state = 2;
        else if (done < 0) drop(s);
    }
#endif
}

/* the least recently used slot that is not being read and that neither layer L nor L2 uses */
static slot_t *victim2(int L, int L2) {
    for (int i = lru_tail; i >= 0; i = slots[i].prev) {
        slot_t *s = &slots[i];
        poll(s);
        if (!s->state) return s;
        if (s->state == 1 || s->L == L || s->L == L2) continue;
        return s;
    }
    return NULL;
}
static slot_t *victim(int L) { return victim2(L, -1); }
/* for a read two layers ahead: also spare the next layer and any read the lookahead asked for */
static slot_t *victim3(int L, int L2, int L3) {
    for (int i = lru_tail; i >= 0; i = slots[i].prev) {
        slot_t *s = &slots[i];
        poll(s);
        if (!s->state) return s;
        if (s->state == 1 || s->L == L || s->L == L2 || s->L == L3 || s->pre) continue;
        return s;
    }
    return NULL;
}

EXPORT void nano_set_skip(int rank) { g_skip_rank = rank; }
EXPORT void nano_set_skip_miss(int on) { g_skip_miss = on; }
EXPORT int64_t nano_skip_count(void) { int64_t r = st_skip; st_skip = 0; return r; }

#ifdef _WIN32
/* Reads issued from a thread of their own: ReadFile of an unbuffered 2.7 MB request takes ~0.7 ms of kernel time to
 * probe and lock the buffer's pages, which the compute thread then no longer pays. The slot's OVERLAPPED is marked
 * pending before it is queued, so poll() and wait_slot() behave as if the read were already in flight. */
typedef struct { int slot; DWORD n; } ioreq_t;
/* One expert as two requests (first half, second half) when NANO_SPLIT: the drive serves them in parallel. Without
 * the split ov2 is left completed (Internal 0), so poll() and wait_slot() need no other case. */
static int g_split = -1;
static int start_reads(slot_t *s, HANDLE f, DWORD n) {
    OVERLAPPED *o[4] = OVS(s);
    const int k = g_split >= 4 ? 4 : g_split >= 2 ? 2 : 1;
    const DWORD part = (n / k) & ~(DWORD)4095;
    for (int i = 0; i < 4; i++) {
        if (i >= k) { o[i]->Internal = 0; o[i]->InternalHigh = 0; SetEvent(o[i]->hEvent); continue; }
        const DWORD off = part * i, len = i == k - 1 ? n - off : part;
        if (!ReadFile(f, s->buf + off, len, NULL, o[i]) && GetLastError() != ERROR_IO_PENDING) {
            for (int j = i + 1; j < 4; j++) { o[j]->Internal = 0; SetEvent(o[j]->hEvent); }
            return -1;
        }
    }
    return 0;
}
#define IOQ 8192
static ioreq_t ioq[2][IOQ];             /* queue 0: read-ahead, queue 1: reads the compute thread will wait for */
static volatile LONG ioq_head[2], ioq_tail[2];
static HANDLE io_sem[2], io_thread, io_thread2, io_more[8];
static int g_iodemand = -1;
static int g_iothread = -1;
/* The logical CPUs of the cores with efficiency class 0 when the machine has more than one class (hybrid), else 0. The
 * low-power E cores (a class-0 core outside the ring, e.g. CPUs 20-21) are included: they only issue reads. */
static DWORD_PTR e_core_mask(void) {
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &n);
    uint8_t *b = malloc(n);
    if (!b || !GetLogicalProcessorInformationEx(RelationProcessorCore, (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)b, &n)) { free(b); return 0; }
    DWORD_PTR m0 = 0; int hi = 0;
    for (DWORD o = 0; o < n; ) {
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *x = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(b + o);
        if (x->Processor.EfficiencyClass == 0) m0 |= x->Processor.GroupMask[0].Mask; else hi = 1;
        o += x->Size;
    }
    free(b);
    return hi ? m0 : 0;
}

static DWORD WINAPI io_main(LPVOID arg) {
    const int qi = (int)(INT_PTR)arg;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    {   /* off the P cores the expert threads use: the E cores of the lowest efficiency class (found at run time; CPUs
         * 2..9 on the Core Ultra 9 185H, whose P cores are 0-1 and 10-19), unless NANO_IOMASK says otherwise (0: anywhere) */
        const char *m = getenv("NANO_IOMASK");
        DWORD_PTR mask = m ? (DWORD_PTR)_strtoui64(m, NULL, 0) : e_core_mask();
        if (mask) SetThreadAffinityMask(GetCurrentThread(), mask);
    }
    for (;;) {
        WaitForSingleObject(io_sem[qi], INFINITE);
        const LONG t = InterlockedIncrement(&ioq_tail[qi]) - 1;   /* every release follows the write of its entry */
        const ioreq_t r = ioq[qi][t % IOQ];
        slot_t *s = &slots[r.slot];
        if (start_reads(s, files[tab[s->L][s->e].file], r.n)) {
            s->ov.Internal = (ULONG_PTR)0xC0000001L;      /* STATUS_UNSUCCESSFUL: GetOverlappedResult fails, the slot is dropped */
            SetEvent(s->ov.hEvent);
        }
    }
    return 0;
}

static slot_t *issue(int L, int e, slot_t *s) {
    if (!s) return NULL;
    LARGE_INTEGER qa, qb; QueryPerformanceCounter(&qa);
    drop(s);
    const ent_t *t = &tab[L][e];
    int64_t a0 = t->off & ~(int64_t)4095;
    DWORD n = (DWORD)((t->off + EXP_BYTES - a0 + 4095) & ~(int64_t)4095);
    s->L = L; s->e = e; s->delta = (int)(t->off - a0); use(s);
    if (g_split < 0) g_split = getenv("NANO_SPLIT") ? atoi(getenv("NANO_SPLIT")) : 4;
    {
        OVERLAPPED *o[4] = OVS(s);
        const int k = g_split >= 4 ? 4 : g_split >= 2 ? 2 : 1;
        const DWORD part = (n / k) & ~(DWORD)4095;
        for (int i = 0; i < 4; i++) {
            ResetEvent(o[i]->hEvent);
            memset(o[i], 0, offsetof(OVERLAPPED, hEvent));
            const int64_t a1 = a0 + (int64_t)part * (i < k ? i : 0);
            o[i]->Offset = (DWORD)(a1 & 0xFFFFFFFF); o[i]->OffsetHigh = (DWORD)(a1 >> 32);
        }
    }
    if (g_iothread < 0) g_iothread = getenv("NANO_IOTHREAD") ? atoi(getenv("NANO_IOTHREAD")) : (g_locked && !g_ws ? 0 : 1);
    if (g_iodemand < 0) g_iodemand = getenv("NANO_IODEMAND") ? atoi(getenv("NANO_IODEMAND")) : 1;
    if (g_iothread && !io_thread) {
        io_sem[0] = CreateSemaphoreW(NULL, 0, IOQ, NULL); io_sem[1] = CreateSemaphoreW(NULL, 0, IOQ, NULL);
        io_thread = CreateThread(NULL, 0, io_main, (LPVOID)0, 0, NULL);
        if (!io_thread) g_iothread = 0;
        if (g_iodemand) io_thread2 = CreateThread(NULL, 0, io_main, (LPVOID)1, 0, NULL);
        if (!io_thread2) g_iodemand = 0;
        for (int i = 1; i < g_iothread && i < 8; i++) io_more[i] = CreateThread(NULL, 0, io_main, (LPVOID)0, 0, NULL);
    }
    const int qi = g_async ? 0 : 1;
    if (g_iothread && (g_async || g_iodemand) && ioq_head[qi] - ioq_tail[qi] < IOQ) {
        s->ov.Internal = (ULONG_PTR)0x00000103L;        /* STATUS_PENDING until the I/O thread has issued it */
        s->ov2.Internal = s->ov3.Internal = s->ov4.Internal = (ULONG_PTR)0x00000103L;
        ioq[qi][ioq_head[qi] % IOQ] = (ioreq_t){(int)(s - slots), n};
        _ReadWriteBarrier();
        ioq_head[qi]++;
        ReleaseSemaphore(io_sem[qi], 1, NULL);
    } else if (start_reads(s, files[t->file], n)) { s->L = -1; return NULL; }
    s->state = 1;
    slot_of[L][e] = (int)(s - slots);
    rb_set(L, e, 1);
    st_read++;
    QueryPerformanceCounter(&qb); tk_issue += qb.QuadPart - qa.QuadPart;
    return s;
}


EXPORT double nano_issue_time(void) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); double r = (double)tk_issue / f.QuadPart; tk_issue = 0; return r; }
static int wait_slot(slot_t *s) {
    if (s->state == 1) {
        LARGE_INTEGER a, b; QueryPerformanceCounter(&a);
        poll(s);
        if (s->state == 2) return 0;
        n_stall++;
        DWORD got;
        OVERLAPPED *o[4] = OVS(s); int ok = 1;
        for (int i = 0; i < 4; i++) ok &= GetOverlappedResult(files[tab[s->L][s->e].file], o[i], &got, TRUE) != 0;
        if (!ok) { drop(s); return -1; }
        s->state = 2;
        QueryPerformanceCounter(&b); tk_stall += b.QuadPart - a.QuadPart;
    }
    return 0;
}

#else
static slot_t *issue(int L, int e, slot_t *s) {
    if (!s || s->state == 1) return NULL;
    const ent_t *t = &tab[L][e];
    if (t->file >= nfiles || t->off < 0 || t->off > INT64_MAX - EXP_BYTES) return NULL;
    int64_t start = ticks();
    drop(s);
    s->L = L; s->e = e; s->delta = (int)(t->off & 4095);
    s->fd = files[t->file]; s->offset = t->off - s->delta;
    s->state = 1;
    use(s);
    slot_of[L][e] = (int)(s - slots);
    rb_set(L, e, 1);
    st_read++;
    enqueue(s, g_async);
    tk_issue += ticks() - start;
    return s;
}

EXPORT double nano_issue_time(void) {
    double seconds = tk_issue * 1e-9;
    tk_issue = 0;
    return seconds;
}

static int wait_slot(slot_t *s) {
    poll(s);
    if (s->state == 1) {
        int64_t start = ticks();
        pthread_mutex_lock(&lock);
        while (!atomic_load(&s->done)) pthread_cond_wait(&completed, &lock);
        pthread_mutex_unlock(&lock);
        poll(s);
        n_stall++;
        tk_stall += ticks() - start;
    }
    return s->state == 2 ? 0 : -1;
}
#endif

/* Fills the cache with these experts (the most used first), keeping depth reads in flight. Returns how many. */
EXPORT int nano_io_fill(const int *Ls, const int *es, int n, int depth) {
    if (depth < 1) return -1;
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
    lru_rebuild();
    return k;
}

/* The prefill's admission: expert (L, e), whose bytes are at src (an unbuffered read of the prefill), into the cache as
 * the most recent, in place of the least recent slot that layer L does not use; already there: only made the most
 * recent. src NULL: only that refresh. Returns 1 when copied, 0 when not needed, -1 without a free slot. */
EXPORT int nano_io_admit(int L, int e, const uint8_t *src) {
    const int i = slot_of[L][e];
    if (i >= 0) { use(&slots[i]); return 0; }
    if (!src) return 0;
    slot_t *s = victim(L);
    if (!s) return -1;
    if (s->L >= 0) { slot_of[s->L][s->e] = -1; rb_set(s->L, s->e, 0); }
    s->delta = 0;
    memcpy(s->buf, src, (size_t)EXP_BYTES);
    s->L = L; s->e = e; s->state = 2; s->pre = 0;
    slot_of[L][e] = (int)(s - slots);
    rb_set(L, e, 1);
    use(s);
    return 1;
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
    uint8_t fm[16];
    int off[17], tok[16] = {0}, n0 = 0, n1 = 0;
    memset(fm, g_fmt, sizeof fm);
    float wt[2][16];
    slot_t *wait[16];
    for (int i = 0; i <= 16; i++) off[i] = i;
    for (int j = 0; j < topk && j < 16; j++) {
        int e = (int)pack[j];
        if (tab[L][e].gpu) continue;
        int rk = 0;                            /* the expert's rank by routing weight (0 = the heaviest) */
        for (int q = 0; q < topk && q < 16; q++) rk += wts[q] > wts[j] || (wts[q] == wts[j] && q < j);
        int i = slot_of[L][e];
        slot_t *s = i >= 0 ? &slots[i] : NULL;
        if (s) { poll(s); if (!s->state) return -2; if (s->state == 2) st_hit++; else st_inflight++; if (s->pre) { st_pre_used++; s->pre = 0; } }
        else if (g_skip_miss && rk >= g_skip_rank) { st_skip++; continue; }
        else s = issue(L, e, victim(L));
        if (!s) return -3;
        use(s);
        if (s->state == 2) {
            const uint8_t *b = s->buf + s->delta;
            pr[0][0][n0] = b; pr[0][1][n0] = b + W1S; pr[0][2][n0] = b + W2Q; pr[0][3][n0] = b + W2S;
            wt[0][n0++] = wts[j];
        } else if (rk >= g_skip_rank) {
            st_skip++;                         /* a low-ranked expert still on its way from the disk: not waited for */
        } else {
            wait[n1] = s; wt[1][n1++] = wts[j];
        }
    }
    g_async = 1;
    if (g_next >= 0) {                     /* read ahead what the lookahead router expects in the next layer */
        const float *pred = pack + 2 * topk + 768;
        static int npre_env = -2;
        if (npre_env == -2) { const char *v = getenv("NANO_NPRE"); npre_env = v ? atoi(v) : -1; }
        const int npre = npre_env > 0 ? npre_env : g_skip_miss && g_skip_rank < topk ? g_skip_rank : topk;   /* those skipped anyway: not read ahead */
        for (int j = 0; j < npre && j < 16; j++) {
            const int e = (int)pred[j];
            if (e < 0 || e >= NE || tab[g_next][e].gpu || slot_of[g_next][e] >= 0) continue;
            slot_t *s = issue(g_next, e, victim2(L, g_next));
            if (s) { s->pre = 1; st_pre++; }
        }
        if (g_next2 >= 0) {
            const float *pred2 = pack + 3 * topk + 768;
            for (int j = 0; j < npre && j < 16; j++) {
                const int e = (int)pred2[j];
                if (e < 0 || e >= NE || tab[g_next2][e].gpu || slot_of[g_next2][e] >= 0) continue;
                slot_t *s = issue(g_next2, e, g_next2 == g_next ? victim2(L, g_next) : victim3(L, g_next, g_next2));
                if (s) { s->pre = 1; st_pre++; }
            }
        }
    }
    g_async = 0;
#ifdef _WIN32
    if (g_igpu) {                          /* the iGPU: the experts in RAM go now, those from the disk when they arrive */
        if (n0 && nano_igpu_submit(0, n0, pr[0][0], wt[0], lat, clamp)) return -1;
        for (int i = 0; i < n1; i++) {
            if (wait_slot(wait[i])) return -2;
            pr[1][0][i] = wait[i]->buf + wait[i]->delta;
        }
        if (n1 && nano_igpu_submit(1, n1, pr[1][0], wt[1], n0 ? NULL : lat, clamp)) return -1;
        return nano_igpu_finish(out) ? -1 : 0;
    }
#endif
    if (n0) { if (nano_moe(n0, fm, pr[0][0], pr[0][1], pr[0][2], pr[0][3], off, tok, wt[0], 1, lat, out, clamp)) return -1; }
    else memset(out, 0, 768 * sizeof(float));
    /* The experts still on their way: each group that has arrived is computed while the rest are read (it used to
     * wait for all of them first). NANO_OVERLAP=1; measured no faster on new text, so off by default. */
    static int ovl = -1;
    if (ovl < 0) { const char *v = getenv("NANO_OVERLAP"); ovl = v ? atoi(v) : 0; }
    while (n1) {
        float o2[768], wg[16];
        int ng = 0, rest = 0;
        for (int i = 0; i < n1; i++) {
            slot_t *s = wait[i];
            if (ovl) poll(s);
            if (ovl && s->state != 2 && (ng || i < n1 - 1)) { wait[rest] = s; wt[1][rest++] = wt[1][i]; continue; }
            if (s->state != 2 && wait_slot(s)) return -2;
            const uint8_t *b = s->buf + s->delta;
            pr[1][0][ng] = b; pr[1][1][ng] = b + W1S; pr[1][2][ng] = b + W2Q; pr[1][3][ng] = b + W2S;
            wg[ng++] = wt[1][i];
        }
        if (!ng) { if (wait_slot(wait[0])) return -2; continue; }
        if (nano_moe(ng, fm, pr[1][0], pr[1][1], pr[1][2], pr[1][3], off, tok, wg, 1, lat, o2, clamp)) return -1;
        for (int c = 0; c < 768; c++) out[c] += o2[c];
        n1 = rest;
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
        if (s) { poll(s); if (!s->state) return -2; }
        else s = issue(L, e, victim(L));
        if (!s) return -3;
        use(s);
        int g = s->state == 2 ? 0 : 1, k = n[g]++;
        if (g) wslot[k] = s;
        else {
            const uint8_t *b = s->buf + s->delta;
            pr[0][0][k] = b; pr[0][1][k] = b + W1S; pr[0][2][k] = b + W2Q; pr[0][3][k] = b + W2S;
        }
        for (int j = first[e]; j >= 0; j = nxt[j]) { tk[g][it[g]] = tokv[j]; wt[g][it[g]++] = wv[j]; }
        off[g][k + 1] = it[g];
    }
    memset(fm, g_fmt, sizeof fm);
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

#ifdef _WIN32
/* Releases the cache and the files (the engine is being unloaded). */
EXPORT void nano_io_free(void) {
    for (int i = 0; i < nslots; i++) {
        if (slots[i].state == 1) { DWORD got; GetOverlappedResult(files[tab[slots[i].L][slots[i].e].file], &slots[i].ov, &got, TRUE);
                                   GetOverlappedResult(files[tab[slots[i].L][slots[i].e].file], &slots[i].ov2, &got, TRUE);
                                   GetOverlappedResult(files[tab[slots[i].L][slots[i].e].file], &slots[i].ov3, &got, TRUE);
                                   GetOverlappedResult(files[tab[slots[i].L][slots[i].e].file], &slots[i].ov4, &got, TRUE); }
        CloseHandle(slots[i].ov2.hEvent); CloseHandle(slots[i].ov3.hEvent); CloseHandle(slots[i].ov4.hEvent);
        VirtualFree(slots[i].buf, 0, MEM_RELEASE);
        CloseHandle(slots[i].ov.hEvent);
    }
    free(slots); slots = NULL; nslots = 0;
    for (int i = 0; i < MAXF; i++) if (files[i]) { CloseHandle(files[i]); files[i] = NULL; }
    memset(slot_of, 0xff, sizeof slot_of);
}

static int64_t ticks(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
static int64_t frequency(void) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f.QuadPart; }
#endif

/* One token of the single-graph decode: the graph posts layer n's routing in packs + n * pstride and raises
 * flags[0] to tick + n + 1; this answers in outs + n * ostride and raises flags[1] to the same value. */
#include <immintrin.h>
static int g_prefetch = 1;
EXPORT void nano_set_prefetch(int on) { g_prefetch = on; }
EXPORT void nano_token_stats(double *out) {
    const int64_t f = frequency();
    out[0] = (double)tk_wait / f; out[1] = (double)tk_cpu / f; tk_wait = tk_cpu = 0;
    out[2] = (double)tk_stall / f; out[3] = (double)n_stall; tk_stall = n_stall = 0;
}
void nano_cache_warm(int n, const uint8_t *const *p, const size_t *len, volatile unsigned *flag, unsigned want);
EXPORT int nano_token(int nl, const int *Ls, volatile unsigned *flags, unsigned tick, const float *packs, int pstride,
                      float *outs, int ostride, int topk, float clamp) {
    const int64_t f = frequency();
    int64_t t0, t;
    int ret = 0;
    for (int n = 0; n < nl; n++) {
        const unsigned want = tick + (unsigned)n + 1;
        t0 = ticks();
        static int nwarm = -1;
        if (nwarm < 0) { const char *v = getenv("NANO_WARM"); nwarm = v ? atoi(v) : 0; }
        if (n > 0 && nwarm > 0 && pstride >= 3 * topk + 768 && (int)(flags[0] - want) < 0) {
            /* while the GPU runs up to this MoE's router: the experts the lookahead router expects here, from RAM into
             * the caches (w1 only, the first read) */
            const float *pred = packs + (size_t)(n - 1) * pstride + 2 * topk + 768;
            const uint8_t *wp[16]; size_t wl[16]; int nw = 0;
            const int L = Ls[n];
            for (int j = 0; j < topk && j < 16 && nw < nwarm; j++) {
                const int e = (int)pred[j];
                if (e < 0 || e >= NE || tab[L][e].gpu) continue;
                const int i = slot_of[L][e];
                if (i < 0 || slots[i].state != 2) continue;
                wp[nw] = slots[i].buf + slots[i].delta; wl[nw++] = (size_t)W2Q;
            }
            nano_cache_warm(nw, wp, wl, flags, want);
        }
        while ((int)(flags[0] - want) < 0) {
            _mm_pause();
            t = ticks();
            if (t - t0 > 10 * f) return -100 - n;     /* the GPU never posted */
        }
        _mm_lfence();
        t = ticks();
        tk_wait += t - t0;
        g_next = (n + 1 < nl && g_prefetch && pstride >= 3 * topk + 768) ? Ls[n + 1] : -1;
        g_next2 = (n + 2 < nl && g_prefetch == 2 && pstride >= 4 * topk + 768) ? Ls[n + 2] :
                  (g_prefetch == 3 && g_next >= 0 && pstride >= 4 * topk + 768) ? g_next : -1;   /* 3: pred2 = next layer's 11th..20th */
        static int skipcpu = -1;
        if (skipcpu < 0) skipcpu = getenv("NANO_SKIPCPU") != NULL;      /* measurement only: the GPU alone */
        if (skipcpu) memset(outs + (size_t)n * ostride, 0, 768 * sizeof(float));
        else if (!ret) ret = nano_layer(Ls[n], packs + (size_t)n * pstride, topk, outs + (size_t)n * ostride, clamp);
        g_next = g_next2 = -1;
        t0 = ticks();
        tk_cpu += t0 - t;
        _mm_sfence();
        flags[1] = want;                    /* answered even after an error, or the graph would wait forever */
    }
    return ret;
}
