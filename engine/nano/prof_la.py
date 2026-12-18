import time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(ssd_cache_mb=500); print(g.prepare(ram_gb=16.5), flush=True)
lg = g.feed(G.chat_ids(tok, "Scrivi una funzione Python che conta le parole in un testo e spiega come funziona.")); gen = torch.Generator().manual_seed(4)
for n in range(10): lg = g.step([G.sample(lg, gen)])
for la in (0, 3, 10, 0, 3):
    g.lookahead = la; g.t_cpu = g.t_ssd = 0.0; g.n_ssd = g.n_hit = g.n_pre = 0; t0 = time.time()
    for n in range(20): lg = g.step([G.sample(lg, gen)])
    dt = time.time() - t0
    print(f"anticipo {la:2d}: {20 / dt:.2f} tok/s; CPU {g.t_cpu / 20 * 1000:.0f} ms, SSD {g.t_ssd / 20 * 1000:.0f} ms ({g.n_ssd / 20:.0f} dal disco, {g.n_pre / 20:.0f} anticipati, {g.n_hit / 20:.0f} cache)", flush=True)
