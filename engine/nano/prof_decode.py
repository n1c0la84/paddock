"""Decode time split: GPU graphs, CPU experts (with disk waits), the rest; then the same tokens again with the experts
already in the cache, for the ceiling without the disk."""
import sys, time, torch, numpy as np, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
ram = float(sys.argv[1]) if len(sys.argv) > 1 else 15.5
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(); print(g.prepare(gpu_experts=0, ram_gb=ram), flush=True)
ids = G.chat_ids(tok, "Scrivi una funzione Python che conta le parole in un testo e spiega come funziona.")
lg = g.feed(ids)
for _ in range(6):
    lg = g.step([int(lg.argmax())])
snap = g.snapshot(); first = int(lg.argmax())

orig_replay = None
def run(n, fine):
    g.restore(snap)
    t = int(first); seq = []
    g.t_cpu = 0.0; s0 = g.io_stats(); tg = 0.0
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        if fine:   # GPU time: synchronize after each graph
            for gr, L in g.graphs:
                pass
        lg = g.step([t]); t = int(lg.argmax()); seq.append(t)
    dt = time.perf_counter() - t0
    st = (g.io_stats() - s0) / n
    return dt / n * 1e3, g.t_cpu / n * 1e3, st, seq

for rep in range(2):
    ms, cpu, st, seq = run(30, False)
    print(f"giro {rep}: {ms:.1f} ms/token ({1e3 / ms:.2f} tok/s); nano_layer {cpu:.1f} ms; resto {ms - cpu:.1f} ms; letture {st[0]:.1f}/token", flush=True)

# GPU only: graphs replayed with a synchronize each, experts skipped
g.restore(snap); g._to_static() if not g.static_live else None
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(20):
    for gr, L in g.graphs:
        gr.replay()
    torch.cuda.synchronize()
print(f"solo grafi GPU (senza esperti, senza attese): {(time.perf_counter() - t0) / 20 * 1e3:.1f} ms/token", flush=True)
# CPU experts only, all present: one layer's call timed in isolation
pk = g.pack_host.clone()
t0 = time.perf_counter()
for _ in range(20):
    for L in range(28):
        pass
