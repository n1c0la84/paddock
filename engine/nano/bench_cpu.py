import ctypes, sys, time, numpy as np, nano_ref as R
D = r"C:\Users\silve\models\nemochonk\nano"
w = R.Weights(D)
L = ctypes.CDLL(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bin\nano\nano_cpu.dll")
P = ctypes.POINTER(ctypes.c_void_p)
L.nano_cpu_init.argtypes = [ctypes.c_int, ctypes.c_int]
L.nano_moe.argtypes = [ctypes.c_int, P, P, P, P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
nth = L.nano_cpu_init(int(sys.argv[1]), 256)
# 28 layers x 10 experts, as a real token: 280 different experts, 0.9 GB, not in cache
sets = []; keep = []
for lay in [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34]:
    es = list(range(20, 30))
    raw = [[np.array(w.raw(f"layers.{lay}.experts.{e}.{n}")[0]) for n in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")] for e in es]
    keep.append(raw); sets.append([(ctypes.c_void_p * 10)(*[r[i].ctypes.data for r in raw]) for i in range(4)])
off = np.arange(11, dtype=np.int32); toks = np.zeros(10, np.int32); ww = np.full(10, .3, np.float32)
lat = np.random.randn(1, 768).astype(np.float32); out = np.zeros((1, 768), np.float32)
for rep in range(3):
    t0 = time.perf_counter()
    for s in sets:
        L.nano_moe(10, s[0], s[1], s[2], s[3], off.ctypes.data, toks.ctypes.data, ww.ctypes.data, 1, lat.ctypes.data, out.ctypes.data, 16.0)
    dt = (time.perf_counter() - t0) / len(sets)
print(f"{nth} thread: {dt * 1000:.2f} ms per strato (10 expert, 33 MB) = {33e6 / dt / 1e9:.1f} GB/s")
