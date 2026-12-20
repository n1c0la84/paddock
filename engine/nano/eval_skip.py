"""Quality of the decode as paddock runs it (32 experts per layer in VRAM, RAM cache of RAM GB, fresh text): bits per
byte teacher-forced through the decode graph on the 4 heldout windows, with the miss skipping of SKIPR / SKIPMISS."""
import math, os, time, torch, nano_ref as R, nano_fast as NF, nano_one as NO
torch.set_num_threads(1)
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=8192)
print(g.prepare(gpu_experts=32, ram_gb=float(os.environ.get("RAM", "12"))), flush=True)
g.lib.nano_set_skip(int(os.environ.get("SKIPR", "64"))); g.lib.nano_set_skip_miss(int(os.environ.get("SKIPMISS", "0")))
CH = int(os.environ.get("CH", "600")); tn = tb = 0; per = []; nt = 0; t0 = time.time()
for t in text[:4]:
    t = t[:CH]; ids = tok.encode(t); g.reset()
    lg = g.step(ids[:1]); nll = 0.0
    for i in range(1, len(ids)):
        nll -= torch.log_softmax(lg.float(), -1)[ids[i]].item()
        lg = g.step([ids[i]]); nt += 1
    b = len(t.encode("utf-8")); tn += nll; tb += b; per.append(round(nll / math.log(2) / b, 4))
print(f"SKIPR={os.environ.get('SKIPR', '64')} SKIPMISS={os.environ.get('SKIPMISS', '0')}: {tn / math.log(2) / tb:.4f} bit/byte {per}, {nt / (time.time() - t0):.1f} tok/s", flush=True)
