import torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
from torch.profiler import profile, ProfilerActivity
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(); print(g.prepare(gpu_experts=0, ram_gb=4.0), flush=True)
lg = g.feed(G.chat_ids(tok, "Ciao, come stai?"))
for _ in range(3): lg = g.step([int(lg.argmax())])
tot = 0
for n, p in g.named_buffers() if hasattr(g, "named_buffers") else []:
    pass
# VRAM held by tensors
print("allocata", torch.cuda.memory_allocated() / 2**30, "GB")
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        g._from_static() if g.static_live else None; g.static_live = False
        NF.Fast.step(g, [int(lg.argmax())])
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=70))
