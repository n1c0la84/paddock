"""Decode speed of nano_one.Fused with paddock's settings, robust to noise: ROUNDS rounds of N tokens from the same
state (the experts already in RAM after the first), median and best ms/token, CPU experts and GPU wait per token."""
import ctypes, os, statistics, sys, time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
torch.set_num_threads(1)
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=int(os.environ.get("TH", "12")), mexp=os.environ.get("MEXP"), max_pos=int(os.environ.get("MAXPOS", "8192")))
print(g.prepare(gpu_experts=int(os.environ.get("GPUX", "0")), ram_gb=float(sys.argv[1]) if len(sys.argv) > 1 else 17), flush=True)
lg = g.feed(G.chat_ids(tok, os.environ.get("PROMPT", "Scrivi una funzione Python che conta le parole in un testo e spiega come funziona.")))
for _ in range(4): lg = g.step([int(lg.argmax())])
snap = g.snapshot(); first = int(lg.argmax())
N = int(os.environ.get("N", "48")); res = []; o = (ctypes.c_double * 4)()
AB = os.environ.get("AB")            # AB=umwait: odd rounds with the C0.1 wait, even ones with the pause loop
var = {0: [], 1: []}
for r in range(int(os.environ.get("ROUNDS", "7"))):
    if AB: g.lib.nano_set_umwait(r % 2)
    g.restore(snap); t = first; g.lib.nano_token_stats(o); g.tm = __import__("numpy").zeros(6)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(N):
        lg = g.step([t]); t = G.argmax(lg)
    dt = (time.perf_counter() - t0) / N * 1e3
    g.lib.nano_token_stats(o)
    if r: res.append((dt, o[1] / N * 1e3, o[0] / N * 1e3, g.tm[:5] / N * 1e3)); var[r % 2].append(dt)
if AB:
    print(f"A/B {AB}: spento mediana {statistics.median(var[0]):.2f} ms, acceso {statistics.median(var[1]):.2f} ms "
          f"({sorted(round(x, 1) for x in var[0])} / {sorted(round(x, 1) for x in var[1])})", flush=True)
res.sort()
m = res[len(res) // 2]
print(f"decode: mediana {m[0]:.1f} ms/token ({1e3 / m[0]:.1f} tok/s), migliore {res[0][0]:.1f} ({1e3 / res[0][0]:.1f} tok/s); "
      f"esperti CPU {m[1]:.1f} ms, attesa GPU {m[2]:.1f} ms (mediana); decode(): prima {m[3][0]:.2f}, lancio {m[3][1]:.2f}, "
      f"nano_token {m[3][2]:.2f}, join {m[3][3]:.2f}, logits {m[3][4]:.2f}", flush=True)
