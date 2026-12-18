import time, torch, nano_ref as R, nano_gen as G, nano_fast as NF
tok = R.Tekken(NF.D + r"\tekken.json")
t0 = time.time(); g = NF.Fast(); print(f"avvio {time.time() - t0:.0f} s, thread CPU {g.nth}; pagine toccate in {g.warm():.0f} s", flush=True)
ids = G.chat_ids(tok, "Quanto vale 7^123 modulo 1000? Ragiona passo per passo.")
t0 = time.time(); lg = g.feed(ids); print(f"prompt {len(ids)} token: {time.time() - t0:.1f} s (primo uso: carica il tronco)", flush=True)
gen = torch.Generator().manual_seed(1); out = []
for rnd in range(2):
    g.n_ssd = g.n_hit = 0; g.t_cpu = g.t_ssd = 0.0
    t0 = time.time()
    for n in range(30):
        x = G.sample(lg, gen); out.append(x); lg = g.step([x])
    dt = time.time() - t0
    print(f"giro {rnd}: {30 / dt:.2f} tok/s; per token: expert CPU {g.t_cpu / 30 * 1000:.0f} ms, letture SSD {g.t_ssd / 30 * 1000:.0f} ms ({g.n_ssd / 30:.1f} expert, {g.n_hit / 30:.1f} dalla cache), resto {(dt - g.t_cpu - g.t_ssd) / 30 * 1000:.0f} ms", flush=True)
print(repr(tok.decode(out)))
import psutil; print(f"working set {psutil.Process().memory_info().rss / 2**30:.1f} GB, RAM disponibile {psutil.virtual_memory().available / 2**30:.1f} GB"); print(f"VRAM max {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
