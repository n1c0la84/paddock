"""imatrix of the trunk: mean square of the input of every trunk matrix on calib.txt (not the evaluation text), for
the e2m1 trunk's scale search (nano_fast._q4_as_fp8). Saved next to experts_m.bin as imatrix_trunk.pt."""
import os, sys, time, collections, torch, nano_ref as R, nano_gen as G, nano_fast as NF
OUT = os.path.join(sys.argv[1], "imatrix_trunk.pt")
tok = R.Tekken(NF.D + r"\tekken.json")
g = G.Gen(NF.D)
acc = collections.defaultdict(lambda: [0.0, 0])
orig = g.mm
def mm(x, name):
    if name.endswith(".weight"):
        x2 = x.float().reshape(-1, x.shape[-1])
        a = acc[name]; a[0] = a[0] + (x2 * x2).sum(0); a[1] += x2.shape[0]
    return orig(x, name)
g.mm = mm
t0 = time.time()
for c in open("calib.txt", encoding="utf-8").read().split("\n=====\n")[:4]:
    g.reset(); g.step(tok.encode(c[:800]))
torch.save({k: (s / n).cpu() for k, (s, n) in acc.items()}, OUT)
print(f"imatrix del tronco: {len(acc)} matrici in {time.time() - t0:.0f} s", flush=True)
