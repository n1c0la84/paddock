"""Each kind of GEMV call of the fused program alone (100 launches): time and bandwidth, k_gemv_multi vs k_gemv_e2."""
import os, torch, nano_ref as R, nano_fast as NF, nano_one as NO
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=8192); print(g.prepare(gpu_experts=0, ram_gb=4), flush=True)
G = NO._G; st = torch.cuda.current_stream().cuda_stream
Cof = {"mix": 3072, "wo": 1536, "route": 3072, "sh1": 3072, "up": 768, "f1": 3072, "sh2": 4096, "f2": 12288}
seen = set()
for key in sorted(g.calls, key=str):
    if key[0] in seen or key[0] not in Cof: continue
    seen.add(key[0]); off, ns, rows = g.calls[key]; C = Cof[key[0]]
    sg = g.segbuf[off:off + ns]
    by = 0
    for i in range(ns):
        rt = int(sg[i, 4].item()); r, ty = rt & 0xffffffff, rt >> 32
        by += r * {0: C + C // 16, 1: 4 * C, 4: 2 * C, 2: C // 2 + C // 16, 3: C // 2 + C // 16, 5: C // 2 + C // 8}[ty]
    x = torch.randn(C, device="cuda"); act = 1 if key[0] in ("sh2", "f2") else 0
    res = []
    for nm, fn in (("multi", G.nano_gemv_multi), ("e2", G.nano_gemv_e2)):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        if fn(x.data_ptr(), C, sg.data_ptr(), ns, rows, act, float(g.m.clamp), 0, float(g.m.eps), st) != 0: res.append(f"{nm} -"); continue
        torch.cuda.synchronize(); a.record()
        for _ in range(100): fn(x.data_ptr(), C, sg.data_ptr(), ns, rows, act, float(g.m.clamp), 0, float(g.m.eps), st)
        b.record(); torch.cuda.synchronize(); us = a.elapsed_time(b) * 10
        res.append(f"{nm} {us:6.1f} us {by / us / 1e3:5.0f} GB/s")
    print(f"{key[0]:6s} righe {rows:6d} {by/1e6:6.2f} MB  " + "  ".join(res), flush=True)
