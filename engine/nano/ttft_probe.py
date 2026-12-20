"""Prefill time of short chat prompts (paddock's use), each after the previous one: the pinned pool, admission."""
import os, sys, time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
torch.set_num_threads(1)
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=32768)
print(g.prepare(gpu_experts=32, ram_gb=float(sys.argv[1])), flush=True)
sysmsg = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py", "q4nano.py"), encoding="utf-8").read()[:2400]
base = G.chat_ids(tok, sysmsg + "\n\n")[:-6]
g.reset(); g.feed(base); snap = g.snapshot()
for q in ("Scrivi un racconto su una stazione orbitale.", "Spiega l'algoritmo di Dijkstra.", "Cause della Rivoluzione francese?", "Ricetta del risotto ai funghi."):
    ids = G.chat_ids(tok, sysmsg + "\n\n" + q)
    assert ids[:len(base)] == base
    g.restore(snap); torch.cuda.synchronize(); t0 = time.time(); lg = g.feed(ids[len(base):]); torch.cuda.synchronize()
    t1 = time.time(); t = int(lg.argmax())
    for _ in range(100): lg = g.step([t]); t = G.argmax(lg)
    print(f"  decode {100 / (time.time() - t1):.1f} tok/s", flush=True)
    print(f"{len(ids) - len(base)} token nuovi: prefill {time.time() - t0:.2f} s, pool {len(g._pool)}", flush=True)
