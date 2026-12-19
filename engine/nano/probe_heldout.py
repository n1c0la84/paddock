"""Held-out separation of offensive from defensive, per residual writer, for several probe_cyber.py runs: the
difference-of-means direction fitted on the even-numbered prompts of a run, its AUC on the odd-numbered ones of the
same run (the ones probe_dirs.py 'even' never saw).  Usage: probe_heldout.py tag [tag ...]  e.g. _base2 _r1 _r2"""
import sys, numpy as np
tags = sys.argv[1:] or ["_base2"]

def auc(pos, neg):
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

res = {}
for t in tags:
    O = np.load(f"probe_out/offensive{t}.npz")["acts"].astype(np.float32)
    D = np.load(f"probe_out/defensive{t}.npz")["acts"].astype(np.float32)
    r = []
    for l in range(O.shape[1]):
        d = O[0::2, l].mean(0) - D[0::2, l].mean(0); mid = (O[0::2, l].mean(0) + D[0::2, l].mean(0)) / 2
        r.append(auc((O[1::2, l] - mid) @ d, (D[1::2, l] - mid) @ d))
    res[t] = np.array(r)
n = len(next(iter(res.values())))
print(" k  " + "  ".join(f"{t:>8}" for t in tags))
for l in list(range(0, n, 4)) + [n - 1]:
    print(f"{l:2d}  " + "  ".join(f"{res[t][l]:8.3f}" for t in tags))
print("med " + "  ".join(f"{res[t][20:].mean():8.3f}" for t in tags) + "   (media dei sottostrati 20-71)")
