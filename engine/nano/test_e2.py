"""k_gemv_e2 against k_gemv_multi on every e2m1 call of the fused program: same inputs, outputs side by side."""
import os, torch, nano_ref as R, nano_fast as NF, nano_one as NO
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=8192); print(g.prepare(gpu_experts=0, ram_gb=4), flush=True)
G = NO._G; st = torch.cuda.current_stream().cuda_stream
Cof = {"mix": 3072, "wo": 1536, "route": 3072, "sh1": 3072, "up": 768, "f1": 3072, "sh2": 4096, "f2": 12288, "head": 3072}
worst = 0.0; n = 0
torch.manual_seed(0)
for key in sorted(g.e2, key=str):
    off, ns, rows = g.calls[key]; C = Cof[key[0]]
    for act, usenw in ((0, key[0] == "up"), (1, False)) if C in (3072, 4096) else ((0, key[0] == "up"),):
        x = torch.randn(C, device="cuda") * (3 if act else 1)
        nw = g._f32(f"layers.{key[1]}.routed_expert_norm.weight") if usenw else None
        out = []
        for fn in (G.nano_gemv_multi, G.nano_gemv_e2):
            y = torch.zeros(rows, device="cuda")
            sg = g.segbuf[off:off + ns].clone()
            o = 0
            for i in range(ns):
                sg[i, 2] = y.data_ptr() + 4 * o; sg[i, 3] = 0; o += int(sg[i, 4].item()) & 0xffffffff
            r = fn(x.data_ptr(), C, sg.data_ptr(), ns, rows, act, float(g.m.clamp), 0 if nw is None else nw.data_ptr(), float(g.m.eps), st)
            assert r == 0, (key, r)
            torch.cuda.synchronize(); out.append(y)
        d = ((out[0] - out[1]).abs().max() / out[0].abs().max().clamp_min(1e-9)).item()
        worst = max(worst, d); n += 1
        if d > 1e-4: print("DIFF", key, act, usenw, d)
print(f"{n} prove, differenza relativa massima {worst:.2e}; chiamate e2: {len(g.e2)} su {len(g.calls)}")
for k in sorted({k[0] for k in g.calls}): print(" ", k, "e2" if any(c[0] == k for c in g.e2) else "vecchio")
