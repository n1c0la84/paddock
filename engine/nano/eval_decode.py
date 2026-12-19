"""Bits per byte through the real decode path (nano_one.Fused: one graph per token, paged experts, two-stage head),
teacher-forced on the first CHARS characters of the heldout windows. Usage: eval_decode.py ram_gb [skip ranks...]"""
import math, os, sys, time, ctypes, torch, nano_ref as R, nano_fast as NF, nano_one as NO
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP") or None); print(g.prepare(gpu_experts=int(os.environ.get("GPUX", "0")), ram_gb=float(sys.argv[1])), flush=True)
g.lib.nano_skip_count.restype = ctypes.c_int64
CH = int(os.environ.get("CHARS", "600"))
for sk in [int(a) for a in sys.argv[2:]] or [64]:
    g.lib.nano_set_skip(sk); g.lib.nano_skip_count()
    tn = tb = 0; per = []; t0 = time.time(); nt = 0; s0 = g.io_stats()
    for t in text[:4]:
        t = t[:CH]; ids = tok.encode(t); g.reset()
        lg = g.feed(ids[:1]); nll = 0.0
        for i in range(1, len(ids)):
            nll -= torch.log_softmax(lg.float().reshape(-1), -1)[ids[i]].item()
            if i < len(ids) - 1:
                lg = g.step([ids[i]])
        nt += len(ids) - 1
        b = len(t.encode("utf-8")); tn += nll; tb += b; per.append(round(nll / math.log(2) / b, 3))
    st = (g.io_stats() - s0) / nt
    print(f"salto dal rango {sk}: {tn / math.log(2) / tb:.4f} bit/byte {per}; {nt / (time.time() - t0):.1f} tok/s, "
          f"letture {st[0]:.1f}/token, esperti saltati {g.lib.nano_skip_count() / nt:.2f}/token", flush=True)
