import time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(ssd_cache_mb=1000); print(g.prepare(), flush=True)
lg = g.feed(G.chat_ids(tok, "Ciao")); g.step([int(lg.argmax())])
torch.cuda.synchronize(); t0 = time.perf_counter()
for r in range(20):
    for gr, L in g.graphs: gr.replay()
torch.cuda.synchronize(); print(f"solo i grafi: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms per token ({len(g.graphs)} grafi)")
t0 = time.perf_counter()
for r in range(20):
    for n, (gr, L) in enumerate(g.graphs):
        gr.replay()
        if L is not None: g.pack_host.copy_(g.packs[n])
torch.cuda.synchronize(); print(f"grafi + copia del routing: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms per token")
