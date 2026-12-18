import time, torch, nano_ref as R, nano_gen as G, nano_fast as NF
tok = R.Tekken(NF.D + r"\tekken.json")
g = NF.Fast()
lg = g.feed(G.chat_ids(tok, "Ciao, come stai?"))
T = {}
def wrap(name, f):
    def w(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize(); T[name] = T.get(name, 0) + time.perf_counter() - t; return r
    return w
for n in ("gdp", "mqa", "moe", "ffn", "read", "write", "norm"):
    setattr(g, n, wrap(n, getattr(g, n)))
g.t_cpu = g.t_ssd = 0
t0 = time.perf_counter()
for i in range(10):
    lg = g.step([int(lg.argmax())])
dt = time.perf_counter() - t0
print(f"{dt / 10 * 1000:.0f} ms per token; " + ", ".join(f"{k} {v / 10 * 1000:.0f}" for k, v in sorted(T.items(), key=lambda x: -x[1])) +
      f"; dentro moe: CPU {g.t_cpu / 10 * 1000:.0f}, SSD {g.t_ssd / 10 * 1000:.0f}")
