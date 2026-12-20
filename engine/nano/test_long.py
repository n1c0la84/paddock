"""Long context through the decode graph: prefill N0 tokens of calib.txt, then the next N1 tokens teacher-forced one by
one; NLL per token and the greedy agreement. NANO_MQK=0 vs 1 compares the decode attention kernels with PyTorch."""
import math, os, sys, time, torch, numpy as np, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=int(os.environ.get("MAXPOS", "8192")))
print(g.prepare(gpu_experts=int(os.environ.get("GPUX", "0")), ram_gb=float(os.environ.get("RAM", "17"))), flush=True)
txt = open(os.environ.get("TXT", "calib.txt"), encoding="utf-8").read()
while len(txt) < 400000: txt += "\n\n" + txt
N0, N1 = int(os.environ.get("N0", "3000")), int(os.environ.get("N1", "64"))
ids = tok.encode(txt)[:N0 + N1]
t0 = time.time(); lg = g.feed(ids[:N0]); torch.cuda.synchronize(); tp = time.time() - t0
nll = 0.0; top = []; t0 = time.time()
for i in range(N0, N0 + N1):
    lp = torch.log_softmax(lg.float(), -1)
    nll -= lp[ids[i]].item(); top.append(G.argmax(lg))
    lg = g.step([ids[i]])
td = time.time() - t0
print(f"prefill {N0} token in {tp:.1f} s ({N0/tp:.0f} tok/s); decode {N1} token: NLL media {nll/N1:.4f}, "
      f"{N1/td:.1f} tok/s; primi greedy {top[:12]}", flush=True)
np.save(f"probe_out/long_top_{os.environ.get('NANO_MQK', '1')}.npy", np.array(top))
