"""Kernel times of one decoded token of nano_one.Fused (run under nsys: cudaProfilerStart/Stop around 5 tokens)."""
import os, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP") or None); print(g.prepare(gpu_experts=0, ram_gb=15.5), flush=True)
lg = g.feed(G.chat_ids(tok, "Ciao, come stai?"))
for _ in range(4): lg = g.step([int(lg.argmax())])
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(5): lg = g.step([int(lg.argmax())])
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
