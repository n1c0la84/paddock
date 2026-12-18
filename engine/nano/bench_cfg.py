import sys, time, torch, psutil, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
ram, cache, la = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(ssd_cache_mb=cache); print(g.prepare(ram_gb=ram), flush=True); g.lookahead = la
res = []
for prompt in ("Scrivi una funzione Python che conta le parole in un testo e spiega come funziona.", "Quanto vale 7^123 modulo 1000? Ragiona passo per passo."):
    lg = g.feed(G.chat_ids(tok, prompt)); gen = torch.Generator().manual_seed(4)
    for n in range(8): lg = g.step([G.sample(lg, gen)])
    g.t_cpu = g.t_ssd = 0.0; s0 = g.io_stats(); t0 = time.time()
    for n in range(32): lg = g.step([G.sample(lg, gen)])
    dt = time.time() - t0; res.append(32 / dt)
    st = (g.io_stats() - s0) / 32
    print(f"  {32 / dt:.2f} tok/s; expert (C) {g.t_cpu / 32 * 1000:.0f} ms, resto {(dt - g.t_cpu) / 32 * 1000:.0f} ms; letture {st[0]:.0f}, dalla cache {st[1]:.0f}, già in volo {st[2]:.0f} per token; RAM disponibile {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
    g.reset()
print(f"RAM {ram} GB, cache {cache} MB, anticipo {la}: media {sum(res) / len(res):.2f} tok/s")
