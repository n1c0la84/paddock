"""Parallel conversations on one engine: each generation decodes in its own sequence slot in VRAM, and a batcher
thread steps all the slots that are waiting for a token in one GPU graph (q4e_api_par_step). The trunk weights
are then read once per step for all of them, and the CPU computes the routed experts of all rows together.

Slot 0 is the engine's own sequence: prefill, the state cache on disk and the single-sequence step work there.
A generation prefills in slot 0 (holding the scheduler and the engine lock), then detach() moves its state to a
free slot (device copies) and releases both: the next conversation can prefill while this one decodes. When the
generation ends the slot keeps its sequence (cached): the next prefill of that conversation swaps it back into
slot 0 instead of reading it again or loading it from disk.

The caches of every slot live in VRAM (about 22 KB a token for this model): a slot is used only when free
device memory covers the growth of all the generations running, else the generation decodes in slot 0 as before
(serial). Sampling and outputs are the same as in slot 0: the parallel graph computes each row exactly as the
single-token one."""
import ctypes
import os
import threading
import time

DEBUG = os.environ.get("Q4PAR_DEBUG") == "1"

MARGIN = 640 << 20      # device memory left free beyond the planned growth of the running generations (slot 0's
                        # caches grow there: the engine's default VRAM reserve)
SHARE = 0.4             # while a prompt is read: decoding time after each block, as a share of that block's time
GATHER_S = 0.004        # how long a step waits for the rows that have not asked for their token yet


class Row:
    """One generation decoding in slot k. step() feeds tok and returns the next sampled token."""
    def __init__(self, par, k, hist, limit):
        self.par, self.k, self.hist, self.limit = par, k, hist, limit
        self.pending = []                 # MTP compatibility (always empty here)
        self.req = None                   # (token, sampling) waiting for the batcher
        self.out = None
        self.done = threading.Event()
        self.closed = False

    def step(self, tok, smp):
        par = self.par
        self.done.clear()
        with par.cv:
            if par.error:
                raise RuntimeError(par.error)
            self.req = (int(tok), smp)
            par.cv.notify_all()
        self.done.wait()
        if self.out is None:
            raise RuntimeError(par.error or "parallel step failed")
        self.hist.append(int(tok))
        return self.out

    def close(self):
        """The generation is over: the slot keeps its sequence for that conversation's next turn."""
        par = self.par
        with par.cv:
            if not self.closed:
                self.closed = True
                par.slots[self.k]["row"] = None
                par.slots[self.k]["used"] = time.time()
                par.cv.notify_all()


class Serial:
    """Fallback: decodes in slot 0, taking the engine lock for each token (the parallel rows go on meanwhile).
    The caller keeps the scheduler, so no other prefill moves slot 0."""
    def __init__(self, engine):
        self.e = engine
        self.hist = engine.hist

    @property
    def pending(self):
        return self.e.pending

    @pending.setter
    def pending(self, v):
        self.e.pending = v

    def step(self, tok, smp):
        with self.e.lock:
            return self.e.step(tok, smp)

    def close(self):
        pass


class Hold:
    """The scheduler turn and the engine lock a generation takes for its prefill. After the prefill it lets go of
    both (decoding in a slot), or only of the lock (decoding in slot 0 a token at a time: Serial)."""
    def __init__(self, sched_cm, lock):
        self.cm, self.lock = sched_cm, lock
        self.cm.__enter__()
        try:
            self.lock.acquire()
        except BaseException:
            self.cm.__exit__(None, None, None)
            raise
        self.has_lock = self.has_turn = True

    def release_lock(self):
        if self.has_lock:
            self.has_lock = False
            self.lock.release()

    def release(self):
        self.release_lock()
        if self.has_turn:
            self.has_turn = False
            self.cm.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def decoder(engine, hold, limit):
    """After a prefill under hold: the object to decode with (step / hist / pending / close)."""
    par = getattr(engine, "par", None)
    row = par.detach(limit) if par is not None else None
    if row is not None:
        hold.release()
        if DEBUG:
            print("q4par: slot %d, %d tokens, limit %d" % (row.k, len(row.hist), limit), flush=True)
        return row
    if DEBUG and par is not None:
        print("q4par: slot 0 (no slot free or not enough VRAM)", flush=True)
    hold.release_lock()
    return Serial(engine)


class Par:
    def __init__(self, engine, n):
        self.e = engine
        L = engine.lib
        V, U, I, F = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
        L.q4e_api_par_init.argtypes = [V, U]; L.q4e_api_par_init.restype = ctypes.c_int
        L.q4e_api_par_swap.argtypes = [V, U, U]
        L.q4e_api_par_reset.argtypes = [V, U]
        L.q4e_api_par_pos.argtypes = [V, U]; L.q4e_api_par_pos.restype = U
        L.q4e_api_par_step.argtypes = [V, U, ctypes.POINTER(U), ctypes.POINTER(I), ctypes.POINTER(F), ctypes.POINTER(F),
                                       ctypes.POINTER(U), ctypes.POINTER(U), ctypes.POINTER(I)]
        L.q4e_api_par_step.restype = ctypes.c_int
        L.q4e_api_vram_free.argtypes = [V]; L.q4e_api_vram_free.restype = ctypes.c_uint64
        L.q4e_api_state_per_pos.argtypes = [V]; L.q4e_api_state_per_pos.restype = ctypes.c_uint64
        if L.q4e_api_par_init(engine.e, n) != 0:
            raise RuntimeError("parallel slots not available")
        self.n = n
        self.per_pos = int(L.q4e_api_state_per_pos(engine.e))
        self.slots = [None] + [{"hist": [], "row": None, "used": 0.0} for _ in range(n)]
        self.cv = threading.Condition()
        self.error = None
        self.steps = self.rows_stepped = 0
        self.stopped = False
        self.stepped = None
        self.thread = threading.Thread(target=self._loop, name="q4par", daemon=True)
        self.thread.start()

    # ---- under the engine lock (the caller holds it) ----
    def active(self):
        return [k for k in range(1, self.n + 1) if self.slots[k]["row"] is not None]

    def _growth(self):
        """Bytes the running generations may still map for their caches."""
        t = 0
        for k in self.active():
            r = self.slots[k]["row"]
            t += max(0, r.limit - len(r.hist)) * self.per_pos
        return t

    def detach(self, limit):
        """Moves the engine's sequence (slot 0, just prefilled) to a free slot and returns its Row, or None when
        no slot is free or the device memory would not cover it. limit: the most positions it may reach."""
        e, L = self.e, self.e.lib
        if e.pending or e.mtp:
            return None
        with self.cv:
            free = [k for k in range(1, self.n + 1) if self.slots[k]["row"] is None]
        if not free:
            return None
        # an empty slot first, else the one used longest ago (its sequence moves to slot 0, as the engine's current one)
        free.sort(key=lambda k: (len(self.slots[k]["hist"]) > 0, self.slots[k]["used"]))
        k = free[0]
        need = (max(limit, len(e.hist)) + max(len(e.hist), len(self.slots[k]["hist"]))) * self.per_pos
        avail = int(L.q4e_api_vram_free(e.e)) - self._growth() - MARGIN
        if avail < need:
            # give back the caches of the other idle slots, then look again
            for j in free[1:]:
                if self.slots[j]["hist"]:
                    L.q4e_api_par_reset(e.e, j)
                    self.slots[j]["hist"] = []
            avail = int(L.q4e_api_vram_free(e.e)) - self._growth() - MARGIN
            if avail < need:
                return None
        L.q4e_api_par_swap(e.e, 0, k)
        old = self.slots[k]["hist"]
        row = Row(self, k, list(e.hist), limit)
        e.hist = list(old)
        if not old:
            L.q4e_api_reset(e.e)    # an empty slot may hold a stale state
        with self.cv:
            self.slots[k] = {"hist": row.hist, "row": row, "used": time.time()}
        return row

    def take(self, tokens):
        """Before a prefill: when an idle slot holds a longer prefix of tokens than slot 0 does, swap it in (the
        sequence of slot 0 goes to that slot, cached). Returns True when it swapped."""
        e = self.e
        def common(h):
            if len(h) > len(tokens):
                return -1
            return len(h) if tokens[:len(h)] == h else -1
        best, bn = 0, common(e.hist)
        with self.cv:
            for k in range(1, self.n + 1):
                s = self.slots[k]
                if s["row"] is None and s["hist"]:
                    n = common(s["hist"])
                    if n > bn:
                        best, bn = k, n
        if not best:
            return False
        e.lib.q4e_api_par_swap(e.e, 0, best)
        with self.cv:
            self.slots[best]["hist"], e.hist = list(e.hist), list(self.slots[best]["hist"])
            self.slots[best]["used"] = time.time()
        e.pending = []
        return True

    def yield_lock(self, block_s):
        """Called by a prefill holding the engine lock, between its blocks (block_s: how long the last one took):
        when rows are decoding, lets the batcher step them for SHARE of that time before the prefill goes on, so
        that the conversations already writing keep going (slower) while a long prompt is read."""
        end = time.time() + max(0.05, SHARE * block_s)
        self.e.lock.release()
        try:
            while time.time() < end:
                with self.cv:
                    if not self.active():
                        break
                    ev = self.stepped = threading.Event()
                ev.wait(min(0.25, max(0.0, end - time.time())))
        finally:
            self.e.lock.acquire()

    def busy(self):
        with self.cv:
            return bool(self.active())

    def wait_idle(self, timeout=None):
        """Waits until no generation decodes in a slot (before the engine is freed)."""
        end = None if timeout is None else time.time() + timeout
        with self.cv:
            while self.active():
                left = None if end is None else end - time.time()
                if left is not None and left <= 0:
                    return False
                self.cv.wait(left if left is not None else 1.0)
        return True

    def forget(self):
        """The engine was replaced: the slots' sequences are gone."""
        with self.cv:
            self.stopped = True
            self.cv.notify_all()

    # ---- the batcher ----
    def _loop(self):
        e, L = self.e, self.e.lib
        while True:
            with self.cv:
                while not self.stopped and not any(self.slots[k]["row"] is not None and self.slots[k]["row"].req
                                                   for k in range(1, self.n + 1)):
                    self.cv.wait()
                if self.stopped:
                    return
                # wait a little for the other running rows, so that they share this step
                end = time.time() + GATHER_S
                while True:
                    act = self.active()
                    ready = [k for k in act if self.slots[k]["row"].req]
                    left = end - time.time()
                    if len(ready) == len(act) or left <= 0:
                        break
                    self.cv.wait(left)
                rows = [self.slots[k]["row"] for k in ready]
                reqs = [r.req for r in rows]
                for r in rows:
                    r.req = None
            n = len(rows)
            U, I, F = ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
            slots = (U * n)(*[r.k for r in rows])
            toks = (I * n)(*[q[0] for q in reqs])
            T = (F * n)(*[q[1][0] for q in reqs]); P = (F * n)(*[q[1][1] for q in reqs])
            K = (U * n)(*[q[1][2] for q in reqs]); S = (U * n)(*[q[1][3] for q in reqs])
            out = (I * n)()
            try:
                with e.lock:
                    if e.e is None:
                        raise RuntimeError("the engine was reloaded")
                    rc = L.q4e_api_par_step(e.e, n, slots, toks, T, P, K, S, out)
                if rc != n:
                    raise RuntimeError("parallel step failed (%d)" % rc)
                for i, r in enumerate(rows):
                    r.out = int(out[i])
                self.steps += 1
                self.rows_stepped += n
                if DEBUG and self.steps % 50 == 0:
                    print("q4par: %d steps, %.2f rows a step, last %s" % (self.steps, self.rows_stepped / self.steps,
                                                                        [r.k for r in rows]), flush=True)
            except Exception as ex:  # noqa: BLE001
                for r in rows:
                    r.out = None
                with self.cv:
                    self.error = str(ex)
            for r in rows:
                r.done.set()
            ev = self.stepped
            if ev is not None:
                self.stepped = None
                ev.set()
