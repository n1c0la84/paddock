"""nano_layer alone (experts already in the RAM cache), per layer, for a few thread counts."""
import sys, os, time, ctypes, numpy as np
import nano_graph as NG
th = int(sys.argv[1]) if len(sys.argv) > 1 else 12
g = NG.Graphed(threads=th, mexp=os.environ.get("MEXP") or None)
g.gpu_set = {}
g._io_setup(3.0)
k = 10
Ls = sorted({L for L, _ in g.tab})
rng = np.random.default_rng(1)
packs = []
for L in Ls:
    p = np.zeros(3 * k + 768, np.float32); p[:k] = rng.choice(64, k, replace=False); p[k:2*k] = 0.3
    p[2*k:2*k+768] = rng.standard_normal(768).astype(np.float32); packs.append(p)
out = np.zeros(768, np.float32)
for rep in range(3):
    t0 = time.perf_counter()
    for L, p in zip(Ls, packs):
        g.lib.nano_layer(L, p.ctypes.data, k, out.ctypes.data, 16.0)
    dt = time.perf_counter() - t0
    print(f"{th} thread, giro {rep}: {dt / len(Ls) * 1e3:.3f} ms per strato, {dt * 1e3:.1f} ms per token", flush=True)
o = (ctypes.c_double * 6)(); g.lib.nano_cpu_phases(o)
t0 = time.perf_counter(); import time as _t
for L, p in zip(Ls, packs): g.lib.nano_layer(L, p.ctypes.data, k, out.ctypes.data, 16.0)
dt = time.perf_counter() - t0; g.lib.nano_cpu_phases(o); tot = sum(o)
print("fasi (quant, barriere, A, attivazione+quant h, B, somma):", " ".join(f"{x / tot * dt / len(Ls) * 1e3:.3f}" for x in o), "ms per strato")
