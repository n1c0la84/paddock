import math, sys, time, torch, nano_ref as n
D = r"C:\Users\silve\models\nemochonk\nano"
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
tok = n.Tekken(D + r"\tekken.json"); m = n.Nano(D)
tot_nll = tot_bytes = 0
for w, t in enumerate(text[:4]):
    t = t[:1200]
    ids = tok.encode(t)
    t0 = time.time()
    lp = torch.log_softmax(m.forward(ids), -1)
    nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).sum().item()
    b = len(t.encode("utf-8"))
    tot_nll += nll; tot_bytes += b
    print(f"finestra {w}: {len(ids)} token, {b} byte, {nll/math.log(2)/b:.4f} bit/byte ({time.time()-t0:.0f} s)", flush=True)
print(f"Nano complessivo: {tot_nll/math.log(2)/tot_bytes:.4f} bit/byte")
