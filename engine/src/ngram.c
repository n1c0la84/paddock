/* N-gram rows from the SSD with unbuffered reads, all rows of a token in flight at once
 * (IoRing on Windows 11, overlapped ReadFile otherwise), and a direct-mapped cache of raw rows. */
#include "ngram.h"
#include "quant.h"
#include "util.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#if defined(NTDDI_WIN10_NI) && NTDDI_VERSION >= NTDDI_WIN10_NI
#include <ioringapi.h>
#define Q4E_HAVE_IORING 1
#endif
#endif

#define MAXR 32
#define SECT 4096

struct q4e_ngram {
    const q4e_model *m;
    uint64_t row_bytes, file_off;   /* offset of row 0 in its split file */
    const uint8_t *mapped;          /* row 0 in the mapping */
    int mmap_only;
#ifdef _WIN32
    HANDLE fh;
    HANDLE ev[MAXR];
#ifdef Q4E_HAVE_IORING
    HIORING ring;                   /* NULL: overlapped ReadFile */
#endif
#endif
    uint8_t *iobuf;                 /* MAXR * 2 sectors, sector aligned */
    uint64_t ncache;
    uint64_t *ckey;                 /* row + 1, 0 = empty */
    uint8_t *cdata;
    q4e_ngram_stats st;
};

static double now_s(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    return 0;
#endif
}

#ifdef Q4E_HAVE_IORING
/* An IoRing with the file and the I/O buffer registered; NULL when the OS lacks it. */
static HIORING ioring_open(q4e_ngram *n) {
    IORING_CAPABILITIES cap;
    if (FAILED(QueryIoRingCapabilities(&cap)) || cap.MaxVersion < IORING_VERSION_3) return NULL;
    IORING_CREATE_FLAGS fl = { IORING_CREATE_REQUIRED_FLAGS_NONE, IORING_CREATE_ADVISORY_FLAGS_NONE };
    HIORING r = NULL;
    if (FAILED(CreateIoRing(IORING_VERSION_3, fl, 2 * MAXR, 4 * MAXR, &r))) return NULL;
    IORING_BUFFER_INFO bi = { n->iobuf, (UINT32)((size_t)MAXR * 2 * SECT) };
    UINT32 sub = 0;
    IORING_CQE cqe;
    if (FAILED(BuildIoRingRegisterFileHandles(r, 1, &n->fh, 0)) || FAILED(BuildIoRingRegisterBuffers(r, 1, &bi, 0)) ||
        FAILED(SubmitIoRing(r, 2, INFINITE, &sub))) { CloseIoRing(r); return NULL; }
    for (int i = 0; i < 2; i++)
        if (FAILED(PopIoRingCompletion(r, &cqe)) || FAILED(cqe.ResultCode)) { CloseIoRing(r); return NULL; }
    return r;
}
#endif

int q4e_ngram_backend(const q4e_ngram *n) {
    if (n->mmap_only) return 0;
#ifdef Q4E_HAVE_IORING
    if (n->ring) return 2;
#endif
    return 1;
}

q4e_ngram *q4e_ngram_new(const q4e_model *m, uint64_t cache_rows, int mmap_only) {
    q4e_ngram *n = q4e_calloc(1, sizeof(*n));
    n->m = m;
    n->row_bytes = m->ngram.row_bytes;
    n->mapped = m->ngram.data;
    n->mmap_only = mmap_only;
    if (n->row_bytes > SECT) q4e_die("ngram: row larger than a sector");
    const gg_tensor *t = gg_need(&m->gg, "per_layer_token_embd.weight");
    n->file_off = (uint64_t)(t->data - (const uint8_t *)m->gg.maps[t->split].base);
#ifdef _WIN32
    if (!mmap_only) {
        /* the split file path is not kept by the loader: reopen it by finding the mapping's file */
        const char *path = m->gg.maps[t->split].path;
        n->fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
        if (n->fh == INVALID_HANDLE_VALUE) q4e_die("ngram: cannot open the GGUF for unbuffered reads");
        for (int i = 0; i < MAXR; i++) n->ev[i] = CreateEventA(NULL, TRUE, FALSE, NULL);
        n->iobuf = VirtualAlloc(NULL, (size_t)MAXR * 2 * SECT, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        /* a mapped view of the table's file would serialize these reads (4x slower at 16 in flight) */
        if (gg_unmap_split_if_only((gg_file *)&m->gg, t->split, "per_layer_token_embd.weight")) {
            n->mapped = NULL;
            ((q4e_model *)m)->ngram.data = NULL;
        }
#ifdef Q4E_HAVE_IORING
        const char *io = getenv("Q4E_NGRAM_IO");
        if (!io || strcmp(io, "overlapped")) n->ring = ioring_open(n);
#endif
    }
#endif
    n->ncache = cache_rows;
    if (cache_rows) {
        n->ckey = q4e_calloc(cache_rows, sizeof(uint64_t));
        n->cdata = q4e_malloc(cache_rows * n->row_bytes);
    }
    return n;
}

void q4e_ngram_free(q4e_ngram *n) {
    if (!n) return;
#ifdef _WIN32
#ifdef Q4E_HAVE_IORING
    if (n->ring) CloseIoRing(n->ring);
#endif
    if (n->fh) {
        CloseHandle(n->fh);
        for (int i = 0; i < MAXR; i++) CloseHandle(n->ev[i]);
        VirtualFree(n->iobuf, 0, MEM_RELEASE);
    }
#endif
    free(n->ckey); free(n->cdata); free(n);
}

static inline uint64_t slot_of(const q4e_ngram *n, uint64_t row) {
    uint64_t z = row * 0x9E3779B97F4A7C15ull;
    return (z ^ (z >> 29)) % n->ncache;
}

void q4e_ngram_fetch(q4e_ngram *n, const uint64_t *rows, float *emb) {
    const q4e_config *c = &n->m->c;
    const uint32_t H = c->ple_heads, D = c->ple_head_dim;
    const uint8_t *src[MAXR];
    int miss[MAXR], nmiss = 0;
    for (uint32_t h = 0; h < H; h++) {
        n->st.lookups++;
        src[h] = NULL;
        if (n->ncache) {
            const uint64_t s = slot_of(n, rows[h]);
            if (n->ckey[s] == rows[h] + 1) { src[h] = n->cdata + s * n->row_bytes; n->st.hits++; continue; }
        }
        if (n->mmap_only) { src[h] = n->mapped + rows[h] * n->row_bytes; continue; }
        miss[nmiss++] = (int)h;
    }
#ifdef _WIN32
    if (nmiss) {
        const double t0 = now_s();
        OVERLAPPED ov[MAXR];
        uint64_t base[MAXR];
#ifdef Q4E_HAVE_IORING
        if (n->ring) {
            for (int k = 0; k < nmiss; k++) {
                const uint64_t off = n->file_off + rows[miss[k]] * n->row_bytes;
                base[k] = off & ~(uint64_t)(SECT - 1);
                const UINT32 len = (off + n->row_bytes > base[k] + SECT) ? 2 * SECT : SECT;
                const IORING_HANDLE_REF fr = IoRingHandleRefFromIndex(0);
                const IORING_BUFFER_REF br = IoRingBufferRefFromIndexAndOffset(0, (UINT32)k * 2 * SECT);
                if (FAILED(BuildIoRingReadFile(n->ring, fr, br, len, base[k], (UINT_PTR)k, IOSQE_FLAGS_NONE)))
                    q4e_die("ngram: BuildIoRingReadFile failed");
            }
            UINT32 sub = 0;
            if (FAILED(SubmitIoRing(n->ring, (UINT32)nmiss, INFINITE, &sub))) q4e_die("ngram: SubmitIoRing failed");
            for (int k = 0; k < nmiss; k++) {
                IORING_CQE cqe;
                if (PopIoRingCompletion(n->ring, &cqe) != S_OK || FAILED(cqe.ResultCode)) q4e_die("ngram: IoRing read failed");
                const int kk = (int)cqe.UserData, h = miss[kk];
                const uint64_t off = n->file_off + rows[h] * n->row_bytes;
                src[h] = n->iobuf + (size_t)kk * 2 * SECT + (off - base[kk]);
            }
            nmiss = -nmiss;   /* done */
        }
#endif
        for (int k = 0; k < nmiss; k++) {
            const uint64_t off = n->file_off + rows[miss[k]] * n->row_bytes;
            base[k] = off & ~(uint64_t)(SECT - 1);
            const DWORD len = (off + n->row_bytes > base[k] + SECT) ? 2 * SECT : SECT;
            memset(&ov[k], 0, sizeof(ov[k]));
            ov[k].Offset = (DWORD)base[k];
            ov[k].OffsetHigh = (DWORD)(base[k] >> 32);
            ov[k].hEvent = n->ev[k];
            ResetEvent(n->ev[k]);
            if (!ReadFile(n->fh, n->iobuf + (size_t)k * 2 * SECT, len, NULL, &ov[k]) && GetLastError() != ERROR_IO_PENDING)
                q4e_die("ngram: ReadFile failed");
        }
        for (int k = 0; k < nmiss; k++) {   /* overlapped path only */
            DWORD got;
            if (!GetOverlappedResult(n->fh, &ov[k], &got, TRUE)) q4e_die("ngram: read failed");
            const int h = miss[k];
            const uint64_t off = n->file_off + rows[h] * n->row_bytes;
            src[h] = n->iobuf + (size_t)k * 2 * SECT + (off - base[k]);
        }
        if (nmiss < 0) nmiss = -nmiss;
        n->st.reads += (uint64_t)nmiss;
        n->st.read_s += now_s() - t0;
    }
#endif
    /* every head first, then the cache: a row read from the file may take the slot of a row another head of this
     * same token found in the cache; filling it in the same loop overwrote that slot before the other head read
     * it (a wrong embedding), and the slot then kept the key of one row with the data of another */
    for (uint32_t h = 0; h < H; h++) q4e_dequant_row(n->m->ngram.type, src[h], emb + (size_t)h * D, D);
    if (n->ncache) {
        static int dbg = -1;
        if (dbg < 0) { const char *v = getenv("Q4E_NGRAM_DEBUG"); dbg = v && *v == '1'; }
        for (uint32_t h = 0; h < H; h++) {
            const uint8_t *cd = n->cdata;
            if (src[h] >= cd && src[h] < cd + n->ncache * n->row_bytes) continue;     /* a hit: already there */
            const uint64_t s = slot_of(n, rows[h]);
            if (dbg && n->ckey[s] && n->ckey[s] != rows[h] + 1)
                for (uint32_t h2 = 0; h2 < H; h2++)
                    if (src[h2] == cd + s * n->row_bytes)
                        fprintf(stderr, "ngram: slot %llu of a hit (row %llu) taken by row %llu in the same token\n",
                                (unsigned long long)s, (unsigned long long)rows[h2], (unsigned long long)rows[h]);
            memcpy(n->cdata + s * n->row_bytes, src[h], n->row_bytes);
            n->ckey[s] = rows[h] + 1;
        }
    }
}

void q4e_ngram_stats_get(const q4e_ngram *n, q4e_ngram_stats *s) { *s = n->st; }
