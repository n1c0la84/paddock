import torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(); g.warm()
ids = G.chat_ids(tok, "Scrivi una funzione Python che inverte una lista.")
def kl(a, b):
    p = torch.log_softmax(a.float(), -1); q = torch.log_softmax(b.float(), -1)
    return float((p.exp() * (p - q)).sum())
runs = {}
for name, fn in (("eager1", lambda x: NF.Fast.step(g, [x])), ("eager2", lambda x: NF.Fast.step(g, [x])), ("graph", lambda x: g.step([x]))):
    g.reset(); lg = g.feed(ids); out = []; x = int(lg.argmax())
    for n in range(4):
        lg = fn(x); out.append(lg); x = [1784, 1278, 1395, 1044][n]
    runs[name] = out
for n in range(4):
    print(f"passo {n}: eager-eager diff {float((runs['eager1'][n] - runs['eager2'][n]).abs().max()):.3f} KL {kl(runs['eager1'][n], runs['eager2'][n]):.5f} | graph-eager diff {float((runs['graph'][n] - runs['eager1'][n]).abs().max()):.3f} KL {kl(runs['eager1'][n], runs['graph'][n]):.5f}")
