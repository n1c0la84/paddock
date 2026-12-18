import torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(ssd_cache_mb=1000); print(g.prepare(), flush=True)
ids = G.chat_ids(tok, "Spiega cos'è una lista concatenata.")
seqs = [1784, 1278, 1395, 1044, 1278, 1395]
res = {}
for mode in (True, False):
    g.io = mode; g.reset(); lg = g.feed(ids); out = []
    for x in seqs:
        lg = g.step([x]); out.append(lg)
    res[mode] = out
for a, b in zip(res[True], res[False]):
    p = torch.log_softmax(a.float(), -1); q = torch.log_softmax(b.float(), -1)
    print(f"diff max {float((a - b).abs().max()):.4f}, KL {float((p.exp() * (p - q)).sum()):.6f}")
