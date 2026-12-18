import ctypes, time, numpy as np, torch, nano_ref as R
D = r"C:\Users\silve\models\nemochonk\nano"
w = R.Weights(D)
L = ctypes.CDLL(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bin\nano\nano_cpu.dll")
P = ctypes.POINTER(ctypes.c_void_p)
L.nano_cpu_init.argtypes = [ctypes.c_int, ctypes.c_int]
L.nano_moe.argtypes = [ctypes.c_int, P, P, P, P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
print("thread:", L.nano_cpu_init(0, 256))
lay = 21
es = list(range(10))
raw = {}
for e in es:
    raw[e] = [np.array(w.raw(f"layers.{lay}.experts.{e}.{n}")[0]) for n in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")]
arr = lambda i: (ctypes.c_void_p * len(es))(*[raw[e][i].ctypes.data for e in es])
def run(nt, tok_of_expert, wts):
    off = np.zeros(len(es) + 1, np.int32); toks = []; ww = []
    for k, e in enumerate(es):
        toks += tok_of_expert[e]; ww += [wts[(t, e)] for t in tok_of_expert[e]]; off[k + 1] = len(toks)
    toks = np.array(toks, np.int32); ww = np.array(ww, np.float32)
    lat = np.random.RandomState(nt).randn(nt, 768).astype(np.float32)
    out = np.zeros((nt, 768), np.float32)
    t0 = time.time()
    r = L.nano_moe(len(es), arr(0), arr(1), arr(2), arr(3), off.ctypes.data, toks.ctypes.data, ww.ctypes.data, nt, lat.ctypes.data, out.ctypes.data, 16.0)
    dt = time.time() - t0
    ref = np.zeros_like(out); x = torch.from_numpy(lat)
    for e in es:
        W1 = w.mxfp4(f"layers.{lay}.experts.{e}.w1"); W2 = w.mxfp4(f"layers.{lay}.experts.{e}.w2")
        for t in tok_of_expert[e]:
            ref[t] += wts[(t, e)] * (R.clamped_relu2(x[t] @ W1.T, 16.0) @ W2.T).numpy()
    err = np.abs(out - ref).max() / np.abs(ref).max()
    return r, dt, err
r, dt, err = run(1, {e: [0] for e in es}, {(0, e): 0.3 for e in es})
print(f"1 token, 10 expert: rit {r}, {dt * 1000:.2f} ms, errore relativo {err:.4f}")
for _ in range(3): r, dt, err = run(1, {e: [0] for e in es}, {(0, e): 0.3 for e in es})
print(f"ripetuto: {dt * 1000:.2f} ms (dati in cache)")
rng = np.random.RandomState(0)
tm = {e: sorted(rng.choice(64, 20, replace=False).tolist()) for e in es}
r, dt, err = run(64, tm, {(t, e): rng.rand() for e in es for t in tm[e]})
print(f"64 token, 200 coppie: {dt * 1000:.2f} ms, errore relativo {err:.4f}")
