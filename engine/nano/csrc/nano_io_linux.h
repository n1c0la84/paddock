/* Included by nano_io.c. The calling thread owns the LRU, routing table and
 * slot states. Reader threads only consume requests and publish completion.
 * Each pending slot is its own queue entry, so the queue cannot overflow. */
static int files[MAXF], nfiles;
static pthread_t readers[16];
static int nreaders, stopping;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t available = PTHREAD_COND_INITIALIZER;
static pthread_cond_t completed = PTHREAD_COND_INITIALIZER;
static slot_t *head[2], *tail[2];

static int64_t ticks(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static int64_t frequency(void) { return 1000000000; }

static void enqueue(slot_t *s, int q) {
    s->queued = NULL;
    atomic_store(&s->done, 0);
    pthread_mutex_lock(&lock);
    if (tail[q]) tail[q]->queued = s;
    else head[q] = s;
    tail[q] = s;
    pthread_cond_signal(&available);
    pthread_mutex_unlock(&lock);
}

static int read_expert(slot_t *s) {
    /* Safetensor offsets need not be page aligned. A short final page at
     * EOF is valid only if all the expert bytes were actually returned. */
    size_t need = (size_t)s->delta + EXP_BYTES, n = (need + 4095) & ~(size_t)4095;
    size_t pos = 0;
    while (pos < need) {
        ssize_t got = pread(s->fd, s->buf + pos, n - pos, s->offset + (int64_t)pos);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return -1;
        pos += (size_t)got;
    }
    return 1;
}

static void *reader_main(void *unused) {
    (void)unused;
    for (;;) {
        pthread_mutex_lock(&lock);
        while (!stopping && !head[0] && !head[1]) pthread_cond_wait(&available, &lock);
        if (stopping) {
            pthread_mutex_unlock(&lock);
            return NULL;
        }
        int q = head[0] ? 0 : 1;    /* demand before speculative reads */
        slot_t *s = head[q];
        head[q] = s->queued;
        if (!head[q]) tail[q] = NULL;
        pthread_mutex_unlock(&lock);

        int result = read_expert(s);
        pthread_mutex_lock(&lock);
        atomic_store_explicit(&s->done, result, memory_order_release);
        pthread_cond_signal(&completed);
        pthread_mutex_unlock(&lock);
    }
}

EXPORT int nano_io_igpu(void) { return 0; }

EXPORT void nano_io_free(void) {
    pthread_mutex_lock(&lock);
    stopping = 1;
    pthread_cond_broadcast(&available);
    pthread_mutex_unlock(&lock);
    while (nreaders) pthread_join(readers[--nreaders], NULL);
    stopping = 0;
    head[0] = head[1] = tail[0] = tail[1] = NULL;
    while (nslots) free(slots[--nslots].buf);
    free(slots);
    slots = NULL;
    while (nfiles) close(files[--nfiles]);
    memset(slot_of, 0xff, sizeof slot_of);
    memset(tab, 0, sizeof tab);
    g_rb = NULL; g_rb0 = NULL;
    lru_head = lru_tail = -1;
    clock_ = st_read = st_hit = st_inflight = st_pre = st_pre_used = st_skip = 0;
    tk_issue = tk_stall = n_stall = tk_wait = tk_cpu = 0;
}

EXPORT int nano_io_init(const char *const *paths, int nf, int n) {
    if (slots || !paths || nf < 1 || nf > MAXF || n < 1 || n > NL * NE) return -1;
    int direct = !getenv("NANO_DIRECT") || atoi(getenv("NANO_DIRECT"));
    for (int i = 0; i < nf; i++) {
        int fd = open(paths[i], O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
        if (fd < 0 && direct && (errno == EINVAL || errno == EOPNOTSUPP))
            fd = open(paths[i], O_RDONLY | O_CLOEXEC);
        if (fd < 0) { nano_io_free(); return -1; }
        files[nfiles++] = fd;
    }
    memset(slot_of, 0xff, sizeof slot_of);
    slots = calloc(n, sizeof(*slots));
    if (!slots) { nano_io_free(); return -2; }
    for (; nslots < n; nslots++) {
        slot_t *s = slots + nslots;
        s->buf = aligned_alloc(4096, ((size_t)SLOT_BYTES + 4095) & ~(size_t)4095);
        if (!s->buf) break;
        s->L = -1;
        atomic_init(&s->done, 0);
    }
    if (!nslots) { nano_io_free(); return -2; }
    lru_rebuild();
    const char *v = getenv("NANO_IOTHREAD");
    int count = v ? atoi(v) : 4;
    if (count < 1) count = 1;
    if (count > 16) count = 16;
    while (nreaders < count) {
        if (pthread_create(&readers[nreaders], NULL, reader_main, NULL)) {
            nano_io_free();
            return -3;
        }
        nreaders++;
    }
    return 0;
}
