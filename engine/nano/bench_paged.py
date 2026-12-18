import sys, time, torch, psutil, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
gpu, ram = int(sys.argv[1]), float(sys.argv[2])
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(); print(g.prepare(gpu_experts=gpu, ram_gb=ram), flush=True)
print(f"RAM disponibile {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
res = []
for prompt in ("Scrivi una funzione Python che conta le parole in un testo e spiega come funziona.", "Quanto vale 7^123 modulo 1000? Ragiona passo per passo."):
    t0 = time.time(); ids = G.chat_ids(tok, prompt); lg = g.feed(ids); tp = time.time() - t0
    gen = torch.Generator().manual_seed(4)
    for n in range(8): lg = g.step([G.sample(lg, gen)])
    g.t_cpu = 0.0; s0 = g.io_stats(); t0 = time.time()
    for n in range(40): lg = g.step([G.sample(lg, gen)])
    dt = time.time() - t0; res.append(40 / dt); st = (g.io_stats() - s0) / 40
    print(f"  prefill {len(ids) / tp:.0f} tok/s; decode {40 / dt:.2f} tok/s; expert {g.t_cpu / 40 * 1000:.0f} ms, resto {(dt - g.t_cpu) / 40 * 1000:.0f} ms; letture {st[0]:.1f}/token, presenti {st[1]:.0f}; RAM disponibile {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
    g.reset()
print(f"VRAM expert/strato {gpu}, RAM {ram} GB: media {sum(res) / len(res):.2f} tok/s")
