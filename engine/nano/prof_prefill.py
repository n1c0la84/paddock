import time, torch, nano_ref as R, nano_fast as NF
tok = R.Tekken(NF.D + r"\tekken.json")
g = NF.Fast(max_tokens=1024)
txt = open("calib.txt", encoding="utf-8").read().split("\n=====\n")
g.feed(tok.encode(txt[0][:300]), 1024)            # loads the trunk
T = {}
def wrap(name, f):
    def w(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize(); T[name] = T.get(name, 0) + time.perf_counter() - t; return r
    return w
for n in ("gdp", "mqa", "moe", "_moe_gpu", "_ssd_load", "_deq"):
    setattr(g, n, wrap(n, getattr(g, n)))
ids = tok.encode(txt[1][:1100]); g.reset(); g.n_ssd = 0
t0 = time.perf_counter(); g.feed(ids, 1024); dt = time.perf_counter() - t0
print(f"{len(ids)} token in {dt:.1f} s ({len(ids) / dt:.1f} tok/s), dal disco {g.n_ssd}; " + ", ".join(f"{k} {v:.1f}s" for k, v in sorted(T.items(), key=lambda x: -x[1])))
