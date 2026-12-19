"""How well the lookahead router (next MoE's router on this layer's state) predicts the next layer's experts."""
import os, sys, ctypes, numpy as np, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.One(threads=12, mexp=os.environ.get("MEXP")); print(g.prepare(gpu_experts=0, ram_gb=15.5), flush=True)
k = g.m.topk
lg = g.feed(G.chat_ids(tok, "Spiega come funziona un motore a combustione interna, con dettagli tecnici."))
gen = torch.Generator().manual_seed(3)
hits = tot = 0; hitm = totm = 0
rows = []
for t in range(40):
    lg = g.step([G.sample(lg, gen)])
    P = np.ctypeslib.as_array((ctypes.c_float * (len(g.moe_layers) * g.P)).from_address(g.h_pack)).reshape(-1, g.P)
    ids = P[:, :k].astype(int); pred = P[:, 2 * k + 768:2 * k + 768 + k].astype(int)
    rows.append((ids.copy(), pred.copy()))
for ids, pred in rows:
    for n in range(len(ids) - 1):
        a = set(ids[n + 1]); b = set(pred[n])
        hits += len(a & b); tot += len(a)
print(f"previsione del livello successivo: {hits / tot * 100:.1f}% degli esperti indovinati")
# two layers ahead with the same prediction (the pred of layer n for layer n+1, reused for n+2) is not available; skip
