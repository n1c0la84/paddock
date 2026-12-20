"""Bits per byte of the decode engine (nano_one.Fused, paddock's settings) on the first CH characters of the 4 heldout
windows, through the prefill path (all logits); and the same through the decode graph token by token (DEC=1), which
measures the fused kernels themselves."""
import math, os, sys, time, torch, nano_ref as R, nano_fast as NF, nano_one as NO
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=8192); print(g.prepare(gpu_experts=0, ram_gb=float(sys.argv[1]) if len(sys.argv) > 1 else 17), flush=True)
CH = int(os.environ.get("CH", "600")); dec = os.environ.get("DEC") == "1"
tn = tb = 0; per = []
for t in text[:4]:
    t = t[:CH]; ids = tok.encode(t); g.reset(); t0 = time.time()
    if dec:
        lg = g.step(ids[:1]); nll = 0.0
        for i in range(1, len(ids)):
            nll -= torch.log_softmax(lg.float(), -1)[ids[i]].item()
            lg = g.step([ids[i]])
    else:
        lp = torch.log_softmax(g.step(ids, all_logits=True).float(), -1)
        nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).sum().item()
    b = len(t.encode("utf-8")); tn += nll; tb += b; per.append(round(nll / math.log(2) / b, 4))
print(f"{'decode' if dec else 'prefill'}: {tn / math.log(2) / tb:.4f} bit/byte {per}", flush=True)
