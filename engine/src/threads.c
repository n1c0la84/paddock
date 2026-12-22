/* Spin-waiting thread pool pinned to cores (Windows; POSIX build runs unpinned). */
#include "threads.h"
#include "util.h"
#include <immintrin.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef volatile LONG64 q4e_atomic64;
static inline int64_t at_add(q4e_atomic64 *a, int64_t v) { return InterlockedExchangeAdd64(a, v); }
static inline int64_t at_load(q4e_atomic64 *a) { return InterlockedCompareExchange64(a, 0, 0); }
static inline void at_store(q4e_atomic64 *a, int64_t v) { InterlockedExchange64(a, v); }
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
typedef volatile int64_t q4e_atomic64;
static inline int64_t at_add(q4e_atomic64 *a, int64_t v) { return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST); }
static inline int64_t at_load(q4e_atomic64 *a) { return __atomic_load_n(a, __ATOMIC_ACQUIRE); }
static inline void at_store(q4e_atomic64 *a, int64_t v) { __atomic_store_n(a, v, __ATOMIC_SEQ_CST); }
#endif

#define MAX_THREADS 64
#define CL 64

typedef struct { q4e_atomic64 v; char pad[CL - sizeof(int64_t)]; } padded64;

struct q4e_pool {
    int nth;
    int cpu[MAX_THREADS];
    padded64 gen;               /* bumped by worker 0 to start a job; -1 = quit */
    padded64 done;              /* workers that finished the current job */
    padded64 bar_count, bar_gen;
    padded64 counter[Q4E_POOL_COUNTERS];
    q4e_job_fn fn;
    void *ctx;
#ifdef _WIN32
    HANDLE th[MAX_THREADS];
#else
    pthread_t th[MAX_THREADS];
#endif
};

/* ---------------- topology ---------------- */

typedef struct { int cpu[2]; int n; int eff; int in_l3; } core_info;

#ifdef _WIN32
static int list_cores(core_info *cores, int max) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, NULL, &len);
    uint8_t *buf = q4e_malloc(len);
    if (!GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) q4e_die("GetLogicalProcessorInformationEx failed");
    KAFFINITY l3 = 0;
    int n = 0;
    for (DWORD off = 0; off < len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
        if (e->Relationship == RelationCache && e->Cache.Level == 3) l3 |= e->Cache.GroupMask.Mask;
        off += e->Size;
    }
    for (DWORD off = 0; off < len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
        if (e->Relationship == RelationProcessorCore && n < max) {
            core_info *c = &cores[n++];
            KAFFINITY m = e->Processor.GroupMask[0].Mask;
            c->n = 0;
            for (int b = 0; b < 64 && c->n < 2; b++) if (m & ((KAFFINITY)1 << b)) c->cpu[c->n++] = b;
            c->eff = e->Processor.EfficiencyClass;
            c->in_l3 = (m & l3) != 0;
        }
        off += e->Size;
    }
    free(buf);
    return n;
}
#else
static int list_cores(core_info *cores, int max) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    int k = 0;
    for (long i = 0; i < n && k < max; i++, k++) { cores[k].cpu[0] = (int)i; cores[k].n = 1; cores[k].eff = 1; cores[k].in_l3 = 1; }
    return k;
}
#endif

static int max_eff(const core_info *c, int n) {
    int m = 0;
    for (int i = 0; i < n; i++) if (c[i].eff > m) m = c[i].eff;
    return m;
}

void q4e_cpu_topology_get(q4e_cpu_topology *t) {
    core_info c[MAX_THREADS];
    const int n = list_cores(c, MAX_THREADS), pe = max_eff(c, n);
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < n; i++) {
        if (c[i].eff == pe && pe > 0) { t->n_p++; t->n_p_smt += c[i].n > 1; }
        else if (c[i].in_l3) t->n_e++;
        else t->n_lpe++;
    }
}

/* ---------------- workers ---------------- */

typedef struct { q4e_pool *p; int tid; } worker_arg;
static worker_arg g_args[MAX_THREADS];

static void pin_self(int cpu) {
#ifdef _WIN32
    if (cpu >= 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
    THREAD_POWER_THROTTLING_STATE s = { THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0 };
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &s, sizeof(s));
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#else
    (void)cpu;
#endif
}

static void run_job(q4e_pool *p, int tid) {
    p->fn(p->ctx, tid, p->nth);
    at_add(&p->done.v, 1);
}

#ifdef _WIN32
#ifdef Q4E_UMWAIT
int q4e_umwait = 1;
#endif
static DWORD WINAPI worker_main(LPVOID arg) {
#else
static void *worker_main(void *arg) {
#endif
    worker_arg *a = arg;
    q4e_pool *p = a->p;
    pin_self(p->cpu[a->tid]);
    int64_t seen = 0;
    for (;;) {
        int64_t g;
        unsigned spins = 0;
        while ((g = at_load(&p->gen.v)) == seen) {
#ifdef Q4E_UMWAIT
            /* WAITPKG: sleep in C0.1 on the line of gen until the main thread writes it (or ~50 us pass);
             * q4e_umwait = 0 at run time: the pause loop */
            if (!q4e_umwait) goto spin;
            _umonitor((void *)&p->gen.v);
            if (at_load(&p->gen.v) != seen) continue;
            _umwait(1, __rdtsc() + 150000);
            continue;
        spin:
#endif
            _mm_pause();
            /* Back off after ~1 ms of idling so a parked pool does not burn a core. */
            if (++spins > 20000) {
#ifdef _WIN32
                SwitchToThread();
#else
                sched_yield();
#endif
            }
        }
        if (g < 0) break;
        seen = g;
        run_job(p, a->tid);
    }
    return 0;
}

q4e_pool *q4e_pool_create(unsigned mask, int max_threads) {
    core_info c[MAX_THREADS];
    const int n = list_cores(c, MAX_THREADS), pe = max_eff(c, n);
    int order[MAX_THREADS], k = 0;
    /* P cores (first thread), E cores in L3, SMT siblings of P cores, LP-E cores. */
    for (int i = 0; i < n; i++) if ((mask & Q4E_CORES_P) && c[i].eff == pe && pe > 0) order[k++] = c[i].cpu[0];
    if (pe == 0) for (int i = 0; i < n; i++) order[k++] = c[i].cpu[0];
    for (int i = 0; i < n; i++) if ((mask & Q4E_CORES_E) && c[i].eff != pe && c[i].in_l3) order[k++] = c[i].cpu[0];
    for (int i = 0; i < n; i++) if ((mask & Q4E_CORES_P_SMT) && c[i].eff == pe && pe > 0 && c[i].n > 1) order[k++] = c[i].cpu[1];
    for (int i = 0; i < n; i++) if ((mask & Q4E_CORES_LPE) && c[i].eff != pe && !c[i].in_l3) order[k++] = c[i].cpu[0];
    if (max_threads > 0 && k > max_threads) k = max_threads;
    if (k < 1) q4e_die("thread pool: no cores selected");

    q4e_pool *p = q4e_calloc(1, sizeof(*p));
    p->nth = k;
    memcpy(p->cpu, order, (size_t)k * sizeof(int));
#ifdef _WIN32
    PROCESS_POWER_THROTTLING_STATE ps = { PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0 };
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &ps, sizeof(ps));
#endif
    pin_self(p->cpu[0]);
    for (int t = 1; t < k; t++) {
        g_args[t].p = p; g_args[t].tid = t;
#ifdef _WIN32
        p->th[t] = CreateThread(NULL, 0, worker_main, &g_args[t], 0, NULL);
        if (!p->th[t]) q4e_die("CreateThread failed");
#else
        if (pthread_create(&p->th[t], NULL, worker_main, &g_args[t])) q4e_die("pthread_create failed");
#endif
    }
    return p;
}

void q4e_pool_destroy(q4e_pool *p) {
    if (!p) return;
    at_store(&p->gen.v, -1);
    for (int t = 1; t < p->nth; t++) {
#ifdef _WIN32
        WaitForSingleObject(p->th[t], INFINITE);
        CloseHandle(p->th[t]);
#else
        pthread_join(p->th[t], NULL);
#endif
    }
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)-1);
#endif
    free(p);
}

int q4e_pool_size(const q4e_pool *p) { return p->nth; }
int q4e_pool_cpu(const q4e_pool *p, int tid) { return tid < p->nth ? p->cpu[tid] : -1; }

void q4e_pool_run(q4e_pool *p, q4e_job_fn fn, void *ctx) {
    p->fn = fn;
    p->ctx = ctx;
    at_store(&p->done.v, 0);
    at_add(&p->gen.v, 1);
    run_job(p, 0);
    while (at_load(&p->done.v) < p->nth) _mm_pause();
}

void q4e_pool_barrier(q4e_pool *p) {
    if (p->nth == 1) return;
    const int64_t g = at_load(&p->bar_gen.v);
    if (at_add(&p->bar_count.v, 1) == p->nth - 1) {
        at_store(&p->bar_count.v, 0);
        at_add(&p->bar_gen.v, 1);
    } else {
        while (at_load(&p->bar_gen.v) == g) _mm_pause();
    }
}

void q4e_pool_reset_counters(q4e_pool *p) {
    for (int i = 0; i < Q4E_POOL_COUNTERS; i++) at_store(&p->counter[i].v, 0);
}

int64_t q4e_pool_next(q4e_pool *p, int counter, int64_t step) { return at_add(&p->counter[counter].v, step); }

int64_t q4e_atomic_add(volatile int64_t *a, int64_t v) { return at_add((q4e_atomic64 *)a, v); }
int64_t q4e_atomic_load(volatile int64_t *a) { return at_load((q4e_atomic64 *)a); }
void q4e_atomic_store(volatile int64_t *a, int64_t v) { at_store((q4e_atomic64 *)a, v); }
void q4e_cpu_relax(void) { _mm_pause(); }
