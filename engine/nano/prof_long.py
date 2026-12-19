"""Steady-state decode with the disk: N greedy tokens of new text, stats every 40 tokens."""
import os, sys, time, ctypes, torch, numpy as np, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
ram = float(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 160
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=int(os.environ.get("TH", "12")), mexp=os.environ.get("MEXP") or None); print(g.prepare(gpu_experts=int(os.environ.get("GPUX", "0")), ram_gb=ram), flush=True)
ids = G.chat_ids(tok, os.environ.get("PROMPT", "Racconta la storia di un faro su un'isola remota e del suo guardiano, con molti dettagli."))
g.lib.nano_issue_time.restype = ctypes.c_double
g.lib.nano_skip_count.restype = ctypes.c_int64
g.lib.nano_set_prefetch(int(os.environ.get("PRE", "1"))); g.lib.nano_set_skip(int(os.environ.get("SKIP", "64")))
print("slot bloccati in RAM:", g.lib.nano_io_locked(), flush=True)
lg = g.feed(ids); t = int(lg.argmax()); g.lib.nano_token_stats((ctypes.c_double * 4)())
s0 = g.io_stats(); t0 = time.perf_counter(); out = []
for n in range(1, N + 1):
    lg = g.step([t]); t = int(lg.argmax()); out.append(t)
    if n % 40 == 0:
        dt = time.perf_counter() - t0; st = (g.io_stats() - s0) / 40
        o = (ctypes.c_double * 4)(); g.lib.nano_token_stats(o)
        print(f"token {n}: {dt / 40 * 1e3:.1f} ms/token ({40 / dt:.2f} tok/s); letture {st[0]:.1f}/token, anticipate {st[3]:.1f}, usate {st[4]:.1f}; "
              f"attesa GPU {o[0] / 40 * 1e3:.1f}, CPU {o[1] / 40 * 1e3:.1f} di cui disco {o[2] / 40 * 1e3:.1f} ms ({o[3] / 40:.1f} attese)/token, ReadFile {g.lib.nano_issue_time() / 40 * 1e3:.1f} ms/token, saltati {g.lib.nano_skip_count() / 40:.2f}/token", flush=True)
        s0 = g.io_stats(); t0 = time.perf_counter()
print(repr(tok.decode(out)) if hasattr(tok, "decode") else out[:40])
