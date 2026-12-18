import time, torch, psutil, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
pr = psutil.Process()
import sys; g = NG.Graphed(ssd_cache_mb=int(sys.argv[1])); print(g.prepare(ram_gb=float(sys.argv[2])), flush=True)
print(f"VRAM libera {torch.cuda.mem_get_info()[0] / 2**30:.2f} GB; dopo warm: working set {pr.memory_info().rss / 2**30:.1f} GB, disponibile {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
lg = g.feed(G.chat_ids(tok, "Spiega in breve cos'è una tabella hash.")); gen = torch.Generator().manual_seed(2)
print(f"dopo prefill: working set {pr.memory_info().rss / 2**30:.1f} GB, disponibile {psutil.virtual_memory().available / 2**30:.1f} GB", flush=True)
for n in range(20):
    lg = g.step([G.sample(lg, gen)])
pf0 = pr.memory_info().num_page_faults; g.t_cpu = g.t_ssd = 0.0; g.n_ssd = g.n_hit = g.n_pre = 0; t0 = time.time()
for n in range(20):
    lg = g.step([G.sample(lg, gen)])
dt = time.time() - t0
print(f"{20 / dt:.2f} tok/s; page fault per token {(pr.memory_info().num_page_faults - pf0) / 20:.0f}; CPU {g.t_cpu / 20 * 1000:.0f} ms, SSD {g.t_ssd / 20 * 1000:.0f} ms ({g.n_ssd / 20:.0f} dal disco, di cui {g.n_pre / 20:.0f} già avviati in anticipo; {g.n_hit / 20:.0f} dalla cache)")
print(f"working set {pr.memory_info().rss / 2**30:.1f} GB, disponibile {psutil.virtual_memory().available / 2**30:.1f} GB")
