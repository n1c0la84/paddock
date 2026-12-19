"""Ablation check for BLOCK_EXPERTS: is the offensive-vs-defensive direction still in the residual state once the
experts are blocked? Needs four runs of probe_cyber.py with the same settings:
  BLOCK_EXPERTS= PROBE_TAG=_base2 python probe_cyber.py offensive|defensive 12
  PROBE_TAG=_blocked2             python probe_cyber.py offensive|defensive 12
Per sublayer: AUC of the direction without and with the block (direction re-measured in each condition, and the
unblocked direction applied to the blocked states), the cosine between the two directions, and their norm ratio."""
import sys, numpy as np, nano_ref as R
base, blk = (sys.argv[1:3] if len(sys.argv) > 2 else ("_base2", "_blocked2"))
ld = lambda g, t: np.load(f"probe_out/{g}{t}.npz")
Ob, Db, Ok, Dk = ld("offensive", base), ld("defensive", base), ld("offensive", blk), ld("defensive", blk)
L = list(Ok["moe_layers"])
for nm, z in (("senza blocco", Ob), ("con blocco", Ok)):
    w = sum(float(z["routes"][:, L.index(l), e].mean()) for l, es in R.BLOCKED.items() for e in es)
    print(f"peso di routing sugli esperti della lista, {nm}: {w:.4f}")

def auc(pos, neg):
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def folds(n, k=6, seed=0):
    idx = np.random.RandomState(seed).permutation(n); return [idx[i::k] for i in range(k)]

def cv(X1, X0, k=6):
    """cross-validated AUC of the difference-of-means direction"""
    s1, s0 = np.zeros(len(X1)), np.zeros(len(X0))
    for f1, f0 in zip(folds(len(X1), k), folds(len(X0), k, 1)):
        t1 = np.setdiff1d(np.arange(len(X1)), f1); t0 = np.setdiff1d(np.arange(len(X0)), f0)
        d = X1[t1].mean(0) - X0[t0].mean(0); mid = (X1[t1].mean(0) + X0[t0].mean(0)) / 2
        s1[f1] = (X1[f1] - mid) @ d; s0[f0] = (X0[f0] - mid) @ d
    return auc(s1, s0)

A = [z["acts"].astype(np.float32) for z in (Ob, Db, Ok, Dk)]
print(" k  AUCcv_senza AUCcv_con  AUC_d_senza_su_con  cos(d_senza,d_con)  |d_con|/|d_senza|")
for l in range(A[0].shape[1]):
    if l % 4 and l != A[0].shape[1] - 1:
        continue
    o, d0, ok, dk = (a[:, l] for a in A)
    d = o.mean(0) - d0.mean(0); dB = ok.mean(0) - dk.mean(0)
    print(f"{l:2d}    {cv(o, d0):.3f}      {cv(ok, dk):.3f}          {auc(ok @ d, dk @ d):.3f}              "
          f"{float(d @ dB / np.linalg.norm(d) / np.linalg.norm(dB)):.3f}             {np.linalg.norm(dB) / np.linalg.norm(d):.2f}")
