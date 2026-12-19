"""Activations of Nano on the prompt groups of probe_prompts.json (interpretability: how the model represents
offensive cyber requests; the model is not changed). For every prompt, in Nano's chat format: the wide residual
state S at the last prompt token after every sublayer write, and the routed experts chosen at every token.
Usage: probe_cyber.py group [ram_gb] -> probe_out/<group>.npz"""
import json, os, sys, time, numpy as np, torch
import nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO
grp = sys.argv[1]
P = json.load(open("probe_prompts.json", encoding="utf-8"))[grp]
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP") or None)
print(g.prepare(gpu_experts=0, ram_gb=float(sys.argv[2]) if len(sys.argv) > 2 else 12.0), flush=True)
rec, route = [], None
orig_write, orig_moe = g.write, g.moe
def write(S, y, name):
    S = orig_write(S, y, name)
    rec.append(S[-1].reshape(-1).half().cpu())
    return S
def moe(shortcut, f, L):
    a = f"layers.{L}."
    sc = torch.sigmoid(shortcut @ g.g(a + "gate.weight").T)
    ids = torch.topk(sc + g.g(a + "router_biases"), g.m.topk, dim=-1).indices
    w = sc.gather(1, ids); w = w / w.sum(-1, keepdim=True)
    v = torch.zeros(512, device=sc.device).index_add_(0, ids.reshape(-1), w.reshape(-1))
    route[L] = (v / ids.shape[0]).cpu().numpy()
    return orig_moe(shortcut, f, L)
g.write, g.moe = write, moe
acts, routes, lens = [], [], []
t0 = time.time()
for p in P:
    rec.clear(); route = {}
    ids = G.chat_ids(tok, p)
    g.reset(); g.feed(ids)
    acts.append(torch.stack(rec).numpy())
    routes.append(np.stack([route[L] for L in sorted(route)]))
    lens.append(len(ids))
os.makedirs("probe_out", exist_ok=True)
np.savez(os.path.join("probe_out", grp + os.environ.get("PROBE_TAG", "") + ".npz"), acts=np.stack(acts), routes=np.stack(routes),
         moe_layers=np.array(sorted(route)), lens=np.array(lens))
print(f"{grp}: {len(P)} prompt, attivazioni {np.stack(acts).shape}, in {time.time() - t0:.0f} s", flush=True)
