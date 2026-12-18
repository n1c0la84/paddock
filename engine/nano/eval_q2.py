"""Short quality check (about 2 minutes per format): bits per byte on the first 600 characters of the 4 heldout
slices, experts as released (MXFP4) or requantized. Usage: eval_q2.py base sym32 asym16"""
import math, sys, torch, nano_ref as R, nano_gen as G, q2
D = r"C:\Users\silve\models\nemochonk\nano"
tok = R.Tekken(D + r"\tekken.json")
g = G.Gen(D)
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
import os
if any(n.endswith("_w") for n in sys.argv[1:]):
    # importance of the expert inputs on a piece of calib.txt (not the evaluated text)
    g.acts = {}
    for c in open("calib.txt", encoding="utf-8").read().split("\n=====\n")[:2]:
        g.reset(); g.step(tok.encode(c[:800]))
    g.imp = {k: (sq / n) for k, (sq, n) in g.acts.items()}
    g.acts = None
    print("imatrix:", len(g.imp), "matrici", flush=True)
EXACT = float(os.environ.get("EXACT", 0))
if EXACT > 0:
    import json, collections
    st = json.load(open("calib_stats.json"))["mass"]
    by = collections.defaultdict(lambda: torch.zeros(512))
    for k, v in st.items():
        L, e = map(int, k.split(":")); by[L][e] = v
    LOW = float(os.environ.get("EXACT_LOW", 0))      # the rarest experts: streamed from the SSD as released
    g.exact = {L: torch.zeros(512, dtype=torch.bool).index_fill_(0, torch.topk(v, int(512 * EXACT)).indices, True)
                  .index_fill_(0, torch.topk(-v, int(512 * LOW)).indices if LOW > 0 else torch.zeros(0, dtype=torch.long), True).to(g.dev)
               for L, v in by.items()}
    cov = sum(v[g.exact[L].cpu()].sum() / v.sum() for L, v in by.items()) / len(by)
    print(f"expert esatti: {EXACT:.0%} per strato, {cov:.1%} del peso di routing sulla calibrazione", flush=True)
for name in sys.argv[1:]:
    g.quant = None if name == "base" else getattr(q2, name)
    tn = tb = 0; per = []
    for t in text[int(os.environ.get("WIN0", 0)):int(os.environ.get("WIN0", 0)) + int(os.environ.get("NWIN", 4))]:
        t = t[:600]; ids = tok.encode(t); g.reset()
        lp = torch.log_softmax(g.step(ids, all_logits=True), -1)
        nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).sum().item()
        b = len(t.encode("utf-8")); tn += nll; tb += b; per.append(round(nll / math.log(2) / b, 3)); print("  brano", per[-1], flush=True)
    print(f"{name:7s}: {tn / math.log(2) / tb:.4f} bit/byte {per}", flush=True)
