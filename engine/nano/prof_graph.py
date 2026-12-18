import time, torch, collections, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed()
lg = g.feed(G.chat_ids(tok, "Ciao")); g.step([int(lg.argmax())])
torch.cuda.synchronize(); t0 = time.perf_counter()
for r in range(20):
    for gr, L in g.graphs: gr.replay()
torch.cuda.synchronize(); print(f"solo i grafi: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms per token")
sz = collections.Counter()
for k, e in g.W.items():
    kind = e[0]; n = sum(t.numel() * t.element_size() for t in e[1:] if torch.is_tensor(t))
    part = "gdp" if ".attention." in k and k.split(".")[1].isdigit() and any(s in k for s in ("wq.", "wk.", "wv.", "wo_gate", "w_decay", "w_beta", "wo.")) else ("shared" if "shared" in k else ("output" if "output" in k else "altro"))
    sz[(kind, part)] += n
for k, v in sorted(sz.items(), key=lambda x: -x[1]): print(k, f"{v / 2**30:.2f} GB")
print(f"VRAM allocata {torch.cuda.memory_allocated() / 2**30:.2f} GB, max {torch.cuda.max_memory_allocated() / 2**30:.2f}")
