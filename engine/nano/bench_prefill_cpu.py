import time, numpy as np, nano_fast as NF
g = NF.Fast(max_tokens=1024)
rng = np.random.RandomState(0)
for T in (128, 512, 1024):
    lat = rng.randn(T, 768).astype(np.float32)
    tt = 0; n = 0
    for L in (9, 21, 34):
        ram = [e for e in range(512) if g.tab[(L, e)] is not None]
        by = {}
        for t in range(T):
            for e in rng.choice(ram, 10, replace=False):
                by.setdefault(int(e), []).append((t, .1))
        items = [(e, g.tab[(L, e)][0], g.tab[(L, e)][1:]) for e in sorted(by)]
        g._call(items, by, T, lat)                     # pages in
        t0 = time.perf_counter(); g._call(items, by, T, lat); tt += time.perf_counter() - t0; n += 1
    print(f"T={T}: {tt / n * 1000:.0f} ms per strato -> {T / (tt / n * 28):.0f} tok/s solo expert CPU", flush=True)
