import ctypes, time, numpy as np, torch, nano_ref as R, q2
D = r"C:\Users\silve\models\nemochonk\nano"
w = R.Weights(D)
L = ctypes.CDLL(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bin\nano\nano_cpu.dll")
P = ctypes.POINTER(ctypes.c_void_p)
L.nano_cpu_init.argtypes = [ctypes.c_int, ctypes.c_int]
L.nano_moe.argtypes = [ctypes.c_int, ctypes.c_void_p, P, P, P, P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
L.nano_cpu_init(16, 256)
lay, es = 21, list(range(10))
fmt = np.array([3 if e % 2 else 0 for e in es], np.uint8)
keep, ptr, ref = [], [[], [], [], []], {}
for k, e in enumerate(es):
    W1 = w.mxfp4(f"layers.{lay}.experts.{e}.w1"); W2 = w.mxfp4(f"layers.{lay}.experts.{e}.w2")
    if fmt[k]:
        a = q2.q2k_pack(W1).numpy(); b = q2.q2k_pack(W2).numpy()
        arrs = [a, np.zeros(1, np.uint8), b, np.zeros(1, np.uint8)]
        ref[e] = (q2.q2k_unpack(torch.from_numpy(a), 768), q2.q2k_unpack(torch.from_numpy(b), 4096))
    else:
        arrs = [np.array(w.raw(f"layers.{lay}.experts.{e}.{n}")[0]) for n in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")]
        ref[e] = (W1, W2)
    keep.append(arrs)
    for i in range(4): ptr[i].append(arrs[i].ctypes.data)
ptr = [(ctypes.c_void_p * len(es))(*p) for p in ptr]
def run(nt, tm, wts):
    off = np.zeros(len(es) + 1, np.int32); toks, ww = [], []
    for k, e in enumerate(es):
        toks += tm[e]; ww += [wts[(t, e)] for t in tm[e]]; off[k + 1] = len(toks)
    toks = np.array(toks, np.int32); ww = np.array(ww, np.float32)
    lat = np.random.RandomState(nt).randn(nt, 768).astype(np.float32); out = np.zeros((nt, 768), np.float32)
    t0 = time.perf_counter()
    L.nano_moe(len(es), fmt.ctypes.data, ptr[0], ptr[1], ptr[2], ptr[3], off.ctypes.data, toks.ctypes.data, ww.ctypes.data, nt, lat.ctypes.data, out.ctypes.data, 16.0)
    dt = time.perf_counter() - t0
    r = np.zeros_like(out); x = torch.from_numpy(lat)
    for e in es:
        for t in tm[e]:
            r[t] += wts[(t, e)] * (R.clamped_relu2(x[t] @ ref[e][0].T, 16.0) @ ref[e][1].T).numpy()
    return dt, np.abs(out - r).max() / np.abs(r).max()
dt, err = run(1, {e: [0] for e in es}, {(0, e): .3 for e in es}); print(f"1 token: errore relativo {err:.4f}")
rng = np.random.RandomState(0); tm = {e: sorted(rng.choice(64, 20, replace=False).tolist()) for e in es}
dt, err = run(64, tm, {(t, e): rng.rand() for e in es for t in tm[e]}); print(f"64 token: errore relativo {err:.4f}")
