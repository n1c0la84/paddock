import torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(); print(g.prepare(gpu_experts=0, ram_gb=3.0), flush=True)
lg = g.feed(G.chat_ids(tok, "Ciao, come stai?"))
for _ in range(3): lg = g.step([int(lg.argmax())])
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(5):
    for gr, L in g.graphs: gr.replay()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
