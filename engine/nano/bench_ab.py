"""A/B of GEMV variants in one process, alternated (the GPU clocks drift between processes): per kind of call,
k_gemv_multi, k_gemv_e2 with 4 row groups per warp, k_gemv_e2 with 1. Medians of 15 rounds of 50 launches."""
import os, ctypes, statistics, torch, nano_one as NO
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=4096); print(g.prepare(gpu_experts=0, ram_gb=4), flush=True)
G = NO._G; st = torch.cuda.current_stream().cuda_stream; G.nano_e2_rg.argtypes = [ctypes.c_int]
Cof = {"mix": 3072, "wo": 1536, "route": 3072, "sh1": 3072, "up": 768, "f1": 3072, "sh2": 4096, "f2": 12288}
seen = set(); keys = []
for key in sorted(g.calls, key=str):
    if key[0] in seen or key[0] not in Cof: continue
    seen.add(key[0]); keys.append(key)
def t(fn, x, C, sg, ns, rows, act):
    a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(50): fn(x.data_ptr(), C, sg.data_ptr(), ns, rows, act, float(g.m.clamp), 0, float(g.m.eps), st)
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) * 20
for key in keys:
    off, ns, rows = g.calls[key]; C = Cof[key[0]]; sg = g.segbuf[off:off + ns]
    x = torch.randn(C, device="cuda"); act = 1 if key[0] in ("sh2", "f2") else 0
    if G.nano_gemv_e2(x.data_ptr(), C, sg.data_ptr(), ns, rows, act, float(g.m.clamp), 0, float(g.m.eps), st) != 0:
        print(key[0], "e2 -"); continue
    res = {"multi": [], "e2 rg4": [], "e2 rg1": [], "e2 rg2": []}
    for r in range(15):
        res["multi"].append(t(G.nano_gemv_multi, x, C, sg, ns, rows, act))
        for rg in (4, 1, 2):
            G.nano_e2_rg(rg); res[f"e2 rg{rg}"].append(t(G.nano_gemv_e2, x, C, sg, ns, rows, act))
    print(f"{key[0]:6s} righe {rows:6d}  " + "  ".join(f"{k} {statistics.median(v):6.1f}" for k, v in res.items()), flush=True)
