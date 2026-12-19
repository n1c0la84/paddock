"""Bits per byte of the real engine (nano_graph: three tiers, FP8 trunk and head, experts in VRAM / RAM / SSD) on the
first 600 characters of the 4 heldout windows: the same measure as eval_q2.py."""
import math, os, sys, time, torch, nano_ref as R, nano_graph as NG, nano_fast as NF
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(mexp=os.environ.get("MEXP") or None); print(g.prepare(ram_gb=float(sys.argv[1]) if len(sys.argv) > 1 else 16.5), flush=True)
tn = tb = 0; per = []
for t in text[:4]:
    t = t[:600]; ids = tok.encode(t); g.reset(); t0 = time.time()
    lp = torch.log_softmax(g.step(ids, all_logits=True), -1)
    nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).sum().item()
    b = len(t.encode("utf-8")); tn += nll; tb += b; per.append(round(nll / math.log(2) / b, 3))
    print(f"  brano {per[-1]} ({len(ids) / (time.time() - t0):.1f} tok/s di prefill)", flush=True)
print(f"motore: {tn / math.log(2) / tb:.4f} bit/byte {per}")
if os.environ.get("NOLONG"): sys.exit(0)
long = tok.encode(open("calib.txt", encoding="utf-8").read()[:4000])[:1000]
g.reset(); g.t_cpu = g.t_ssd = 0.0; t0 = time.time(); g.feed(long); dt = time.time() - t0
print(f"prefill di {len(long)} token: {dt:.1f} s = {len(long) / dt:.0f} tok/s (attesa GPU+SSD {g.t_ssd:.1f} s, poi attesa CPU {g.t_cpu:.1f} s)")
