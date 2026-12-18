import time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(); g.warm()
ids = G.chat_ids(tok, "Quanto vale 7^123 modulo 1000? Ragiona passo per passo.")
lg = g.feed(ids); seq = []
t0 = time.time(); lg1 = [g.step([int(lg.argmax())])]; print(f"cattura + primo token {time.time() - t0:.1f} s", flush=True)
for n in range(5):
    seq.append(int(lg1[-1].argmax())); lg1.append(g.step([seq[-1]]))
g.reset(); lg = g.feed(ids)
lg2 = [NF.Fast.step(g, [int(lg.argmax())])]
for x in seq:
    lg2.append(NF.Fast.step(g, [x]))
for a, b in zip(lg1, lg2):
    print(f"diff max {float((a - b).abs().max()):.4f}, stesso argmax {int(a.argmax()) == int(b.argmax())}")
g.reset(); lg = g.feed(ids); gen = torch.Generator().manual_seed(1)
for rnd in range(2):
    g.n_ssd = g.n_hit = 0; g.t_cpu = g.t_ssd = 0.0; t0 = time.time()
    for n in range(30):
        lg = g.step([G.sample(lg, gen)])
    dt = time.time() - t0
    print(f"giro {rnd}: {30 / dt:.2f} tok/s; per token: expert CPU {g.t_cpu / 30 * 1000:.0f} ms, SSD {g.t_ssd / 30 * 1000:.0f} ms ({g.n_ssd / 30:.1f} dal disco, {g.n_hit / 30:.1f} dalla cache), resto {(dt - g.t_cpu - g.t_ssd) / 30 * 1000:.0f} ms", flush=True)
