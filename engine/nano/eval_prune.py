"""Bits per byte of Nano on the 4 heldout slices (as nano/bpb.py and nano/qwen_bpb.py) with each layer's router
limited to its most important experts (routing weight mass on calib.txt). Usage: eval_prune.py 1.0 0.75 0.5"""
import json, math, sys, collections, torch, nano_ref as R, nano_gen as G
D = r"C:\\Users\\silve\\models\\nemochonk\\nano"
tok = R.Tekken(D + r"\\tekken.json")
g = G.Gen(D)
st = json.load(open("calib_stats.json"))["mass"]
by = collections.defaultdict(lambda: torch.zeros(512))
for k, v in st.items():
    L, e = map(int, k.split(":")); by[L][e] = v
text = open(r"C:\\Users\\silve\\Documents\\ChatGPT\\paddock\\engine\\bench\\eval\\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
for frac in map(float, sys.argv[1:]):
    g.keep = None if frac >= 1 else {L: torch.zeros(512, dtype=torch.bool).index_fill_(0, torch.topk(v, int(512 * frac)).indices, True).to(g.dev) for L, v in by.items()}
    tn = tb = 0; per = []
    for t in text[:4]:
        t = t[:1200]; ids = tok.encode(t); g.reset()
        lg = torch.cat([g.step(ids[i:i + 256], all_logits=True) for i in range(0, len(ids), 256)])
        lp = torch.log_softmax(lg, -1)
        nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).sum().item()
        b = len(t.encode("utf-8")); tn += nll; tb += b; per.append(round(nll / math.log(2) / b, 3))
    print(f"expert tenuti {frac:.0%}: {tn / math.log(2) / tb:.4f} bit/byte {per}", flush=True)
