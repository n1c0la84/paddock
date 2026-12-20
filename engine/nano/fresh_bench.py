"""Decode on fresh text, as in a chat: for each prompt a short prefill, then N greedy tokens; tok/s and per-token SSD
reads, misses skipped. Env: RAM (12), N (128), SKIPR (rank from which a missing expert is skipped; 64 = never),
SKIPMISS (1: such an expert is not read at all)."""
import ctypes, os, time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
torch.set_num_threads(1)
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=32768)
print(g.prepare(gpu_experts=32, ram_gb=float(os.environ.get("RAM", "12"))), flush=True)
if os.environ.get("SKIPR"): g.lib.nano_set_skip(int(os.environ["SKIPR"])); g.lib.nano_set_skip_miss(int(os.environ.get("SKIPMISS", "1")))
g.lib.nano_skip_count.restype = ctypes.c_int64
if os.environ.get("PREF"): g.lib.nano_set_prefetch(int(os.environ["PREF"]))
N = int(os.environ.get("N", "128")); st = (ctypes.c_int64 * 5)(); tot = [0, 0.0]
for q in ("Scrivi un racconto di fantascienza su una stazione orbitale abbandonata.",
          "Spiega l'algoritmo di Dijkstra e scrivine un'implementazione in Python.",
          "Quali furono le cause principali della Rivoluzione francese?"):
    g.reset(); lg = g.feed(G.chat_ids(tok, q)); t = int(lg.argmax())
    for _ in range(4): lg = g.step([t]); t = G.argmax(lg)
    o = (ctypes.c_double * 4)(); g.lib.nano_token_stats(o); g.lib.nano_io_stats(st); s0 = list(st); g.lib.nano_skip_count(); t0 = time.perf_counter()
    for _ in range(N): lg = g.step([t]); t = G.argmax(lg)
    dt = time.perf_counter() - t0; g.lib.nano_io_stats(st); d = [a - b for a, b in zip(st, s0)]; sk = g.lib.nano_skip_count(); g.lib.nano_token_stats(o)
    tot[0] += N; tot[1] += dt
    print(f"{N / dt:5.1f} tok/s  letture {d[0] / N:5.1f}/token  prefetch {d[3] / N:4.1f} (usati {d[4] / N:4.1f})  saltati {sk / N:4.1f} | ms/token: totale {dt / N * 1e3:.1f}, attesa GPU {o[0] / N * 1e3:.1f}, CPU esperti {o[1] / N * 1e3:.1f}, di cui attesa disco {o[2] / N * 1e3:.1f} ({o[3] / N:.1f} volte)", flush=True)
print(f"media {tot[0] / tot[1]:.1f} tok/s", flush=True)
