"""Directions for ABLATE_DIRS (nano_ref.ablate_dirs): per residual writer, the difference of means between two prompt
groups of probe_cyber.py at the last prompt token.
  probe_dirs.py pos neg out [prev.npy] [even|all]
Without prev: one unit direction per writer [n_writers, ns*C]. With prev (the subspace the runs pos/neg were made with):
the new difference of means, orthogonalized against prev's subspace and normalized, appended -> [n_writers, r+1, ns*C];
the network writes the distinction again along new directions after each ablation, so the subspace grows one run at
a time. 'even' (default) fits on the even-numbered prompts only, so the odd ones stay held out (probe_heldout.py)."""
import sys, numpy as np, torch
import nano_ref as R
a = sys.argv[1:]
pos, neg, out = a[:3]
prev = next((x for x in a[3:] if x.endswith(".npy")), None)
fit = next((x for x in a[3:] if x in ("even", "all")), "even")
sel = slice(0, None, 2) if fit == "even" else slice(None)
P = np.load(f"probe_out/{pos}.npz")["acts"][sel].astype(np.float32)
N = np.load(f"probe_out/{neg}.npz")["acts"][sel].astype(np.float32)
D = torch.from_numpy(P.mean(0) - N.mean(0)).double()          # [n_writers, ns*C]
if prev is None:
    D = D / D.norm(dim=1, keepdim=True)
    np.save(out, D.float().numpy())
    print(f"{out}: rango 1, {D.shape[0]} writer, adattate su '{fit}' ({len(P)}+{len(N)} prompt)")
    sys.exit()
B = R.load_dirs(prev, D.shape[0]).double()
new = torch.zeros_like(D)
kept = []
for k in range(D.shape[0]):
    Q = R.ortho(B[k]).double()
    v = D[k] - (D[k] @ Q.T) @ Q if len(Q) else D[k]
    kept.append(float(v.norm() / D[k].norm()))
    new[k] = v / v.norm()
np.save(out, torch.cat([B, new[:, None]], 1).float().numpy())
print(f"{out}: rango {B.shape[1] + 1}, adattate su '{fit}'; quota della nuova differenza fuori dal sottospazio precedente: "
      f"mediana {np.median(kept):.2f}, min {min(kept):.2f}")
