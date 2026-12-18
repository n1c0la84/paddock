import time, numpy as np, nano_fast as NF, psutil, os
g = NF.Fast()
print(f"pagine toccate in {g.warm():.0f} s; working set {psutil.Process().memory_info().rss / 2**30:.1f} GB, RAM disponibile {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
rng = np.random.RandomState(0)
lat = rng.randn(1, 768).astype(np.float32)
for rep in range(3):
    t0 = time.perf_counter(); n = 0
    for L in sorted({k[0] for k in g.tab}):
        ram = [e for e in range(512) if g.tab[(L, e)] is not None]
        es = sorted(rng.choice(ram, 10, replace=False).tolist()) if rep < 2 else ram[:10]
        by = {e: [(0, .3)] for e in es}
        g._call([(e, g.tab[(L, e)][0], g.tab[(L, e)][1:]) for e in es], by, 1, lat); n += 1
    print(f"giro {rep}: {(time.perf_counter() - t0) / n * 1000:.2f} ms per strato", flush=True)
print(f"working set {psutil.Process().memory_info().rss / 2**30:.1f} GB")
