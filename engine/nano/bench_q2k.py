import ctypes, sys, time, numpy as np, torch, nano_ref as R, q2
D = r"C:\Users\silve\models\nemochonk\nano"
w = R.Weights(D)
L = ctypes.CDLL(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bin\nano\nano_cpu.dll")
P = ctypes.POINTER(ctypes.c_void_p)
L.nano_cpu_init.argtypes = [ctypes.c_int, ctypes.c_int]
L.nano_moe.argtypes = [ctypes.c_int, ctypes.c_void_p, P, P, P, P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
nth = L.nano_cpu_init(int(sys.argv[1]) if len(sys.argv) > 1 else 16, 256)
keep, sets = [], []
z = np.zeros(1, np.uint8)
for lay in [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34]:
    arrs = []
    for e in range(20, 30):
        a = q2.q2k_pack(w.mxfp4(f"layers.{lay}.experts.{e}.w1")).numpy(); b = q2.q2k_pack(w.mxfp4(f"layers.{lay}.experts.{e}.w2")).numpy()
        arrs.append((a, b))
    keep.append(arrs)
    sets.append([(ctypes.c_void_p * 10)(*[x[0].ctypes.data for x in arrs]), (ctypes.c_void_p * 10)(*[z.ctypes.data] * 10),
                 (ctypes.c_void_p * 10)(*[x[1].ctypes.data for x in arrs]), (ctypes.c_void_p * 10)(*[z.ctypes.data] * 10)])
fmt = np.full(10, 3, np.uint8)
off = np.arange(11, dtype=np.int32); toks = np.zeros(10, np.int32); ww = np.full(10, .3, np.float32)
lat = np.random.randn(1, 768).astype(np.float32); out = np.zeros((1, 768), np.float32)
for rep in range(3):
    t0 = time.perf_counter()
    for s in sets:
        L.nano_moe(10, fmt.ctypes.data, s[0], s[1], s[2], s[3], off.ctypes.data, toks.ctypes.data, ww.ctypes.data, 1, lat.ctypes.data, out.ctypes.data, 16.0)
    dt = (time.perf_counter() - t0) / len(sets)
mb = 10 * 6291456 * 2.625 / 8 / 1e6
print(f"q2k, {nth} thread: {dt * 1000:.2f} ms per strato (10 expert, {mb:.0f} MB) = {mb / 1e3 / dt:.1f} GB/s")
