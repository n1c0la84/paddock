"""Prefill time split for a long prompt (calib.txt, CHARS chars): total, CPU experts, SSD waits, rest; then decode."""
import os, sys, time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=int(os.environ.get("MAXPOS", "8192")))
print(g.prepare(gpu_experts=int(os.environ.get("GPUX", "0")), ram_gb=float(sys.argv[1])), flush=True)
txt = open("calib.txt", encoding="utf-8").read()
n = int(os.environ.get("CHARS", "7000"))
while len(txt) < n: txt += "\n\n" + txt
ids = G.chat_ids(tok, "Riassumi in tre frasi questo testo:\n\n" + txt[:n])
g.t_cpu = g.t_ssd = g.t_wait = g.t_stage = 0.0; g.n_ssd = 0
torch.cuda.synchronize(); t0 = time.time(); lg = g.feed(ids); torch.cuda.synchronize(); dt = time.time() - t0
print(f"prefill {len(ids)} token: {dt:.1f} s = {len(ids)/dt:.0f} tok/s; CPU esperti {g.t_cpu:.1f} s, attese SSD {g.t_ssd:.1f} s, letture SSD {g.n_ssd} (attesa letture {g.t_wait:.1f} s, attesa staging {g.t_stage:.1f} s); VRAM max {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)
t0 = time.time()
for _ in range(64): lg = g.step([int(lg.argmax())])
print(f"decode dopo: {64/(time.time()-t0):.1f} tok/s", flush=True)
