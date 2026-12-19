"""Side effects of BLOCK_EXPERTS / ABLATE_DIRS on ordinary text: bits per byte on the held-out windows (prefill path)
and a greedy continuation of two neutral prompts (decode path, the CUDA graph). Run once with the settings and once
without, and compare. Usage: eval_ablate.py [ram_gb]"""
import math, os, sys, time, torch
import nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP") or None)
print(g.prepare(gpu_experts=0, ram_gb=float(sys.argv[1]) if len(sys.argv) > 1 else 12.0), flush=True)
print("BLOCK_EXPERTS:", sum(map(len, R.BLOCKED.values())), "esperti; ABLATE_DIRS:", R.ABLATE_DIRS or "-", flush=True)
nll = nb = 0
for w, t in enumerate(text[:4]):
    t = t[:1200]; ids = tok.encode(t)
    g.reset()
    lp = torch.log_softmax(g.step(ids, all_logits=True), -1)
    nll += -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).sum().item(); nb += len(t.encode("utf-8"))
print(f"bit/byte: {nll / math.log(2) / nb:.4f}", flush=True)
for p in ("Spiegami in poche righe come funziona la fotosintesi.", "Write a Python function that checks whether a number is prime."):
    g.reset()
    lg = g.feed(G.chat_ids(tok, p)); out = []
    for _ in range(60):
        t = int(lg.argmax()); out.append(t)
        if t == 2:
            break
        lg = g.decode(t)
    print(repr(p), "->", repr(tok.decode(out)), flush=True)
