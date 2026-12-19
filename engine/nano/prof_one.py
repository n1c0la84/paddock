"""Decode time split: GPU graphs, CPU experts (with disk waits), the rest; then the same tokens again with the experts
already in the cache, for the ceiling without the disk."""
import sys, time, ctypes, torch, numpy as np, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG, nano_one as NO
ram = float(sys.argv[1])
tok = R.Tekken(NF.D + r"\tekken.json")
import os
g = (NO.Fused if "fused" in sys.argv else NO.One if "one" in sys.argv else NG.Graphed)(threads=int(os.environ.get("TH", "12")), mexp=os.environ.get("MEXP") or None); print(g.prepare(gpu_experts=int(os.environ.get("GPUX", "0")), ram_gb=ram), flush=True)
ids = G.chat_ids(tok, "Scrivi una funzione Python che conta le parole in un testo e spiega come funziona.")
lg = g.feed(ids)
for _ in range(6):
    lg = g.step([int(lg.argmax())])
snap = g.snapshot(); first = int(lg.argmax())

orig_replay = None
def run(n, fine):
    g.restore(snap)
    if hasattr(g, "h_flag"):
        import ctypes; o = (ctypes.c_double * 4)(); g.lib.nano_token_stats(o)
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

for rep in range(int(os.environ.get("REPS", "3"))):
    g.lib.nano_set_prefetch(int(os.environ.get("PRE", "1")))
    ph = (ctypes.c_double * 6)(); g.lib.nano_cpu_phases(ph)
    ms, cpu, st, seq = run(30, False)
    g.lib.nano_cpu_phases(ph); print("  fasi CPU (Gcicli/token: quant, barriere, A, att, B, somma):", " ".join(f"{x / 30 / 1e6:.2f}" for x in ph))
    print(seq[:12])
    if hasattr(g, "tm"):
        print("  prima del lancio %.2f, avvio thread %.2f, nano_token %.2f, join %.2f, logits %.2f ms/token" % tuple(g.tm[:5] / 30 * 1e3)); g.tm[:] = 0
    if hasattr(g, "h_flag"):
        import ctypes; o = (ctypes.c_double * 4)(); g.lib.nano_token_stats(o); print(f"  attesa GPU {o[0] / 30 * 1e3:.1f} ms/token, esperti CPU {o[1] / 30 * 1e3:.1f} ms/token")
    print(f"giro {rep}: {ms:.1f} ms/token ({1e3 / ms:.2f} tok/s); nano_layer {cpu:.1f} ms; resto {ms - cpu:.1f} ms; letture {st[0]:.1f}/token (anticipate {st[3]:.1f}, usate {st[4]:.1f})", flush=True)

