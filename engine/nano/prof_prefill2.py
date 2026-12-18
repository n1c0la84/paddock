import time, torch, nano_ref as R, nano_graph as NG, nano_fast as NF
tok = R.Tekken(NF.D + r"\tekken.json")
import sys; g = NG.Graphed(); print(g.prepare(vram_margin_gb=float(sys.argv[2])), flush=True)
T = {}
def wrap(name, f):
    def w(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize(); T[name] = T.get(name, 0) + time.perf_counter() - t; return r
    return w
for n in ("gdp", "mqa", "moe", "ffn"):
    setattr(g, n, wrap(n, getattr(g, n)))
n = int(__import__("sys").argv[1])
long = tok.encode(open("calib.txt", encoding="utf-8").read()[:5000])[:n]
g.reset(); g.t_cpu = g.t_ssd = g.t_wait = 0.0; g.n_ssd = 0; t0 = time.time(); g.feed(long); dt = time.time() - t0
print(f"VRAM max {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, riservata {torch.cuda.memory_reserved() / 2**30:.2f}"); print(f"prefill di {len(long)} token: {dt:.1f} s = {len(long) / dt:.1f} tok/s; " + ", ".join(f"{k} {v:.1f}s" for k, v in T.items()) +
      f"; dentro moe: GPU+SSD {g.t_ssd:.1f} s ({g.n_ssd} letture), attesa CPU dopo {g.t_cpu:.1f} s, attesa disco {g.t_wait:.1f} s")
