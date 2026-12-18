"""Converts the official Nano checkpoint's routed experts into paddock's three-tier layout.

Per layer, experts ranked by routing weight mass on calib.txt (calib_stats.json):
  - the top EXACT fraction: kept as released (MXFP4 bytes + E8M0 scales, copied),
  - the bottom LOW fraction: not copied, read from the official safetensors when a token picks one,
  - the rest: repacked to q2k (2.625 bits per weight, nano/q2.py), fitted with the importance of each input column
    (mean square activation of the expert inputs on calib.txt, the imatrix).

Output in OUT: experts.bin (the copied/packed experts, back to back, 64-byte aligned) and experts.json
({"L:e": [tier, offset, w1 bytes, w1 scale bytes, w2 bytes, w2 scale bytes]}, tier 0 = MXFP4, 1 = q2k, 2 = on the SSD)
plus imatrix.pt. Usage: convert.py [EXACT LOW]
"""
import collections, json, os, sys, time
import numpy as np
import torch
import nano_ref as R, nano_gen as G, q2

D = r"C:\Users\silve\models\nemochonk\nano"
OUT = r"C:\Users\silve\models\nemochonk\nano_paddock"
EXACT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
LOW = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30
os.makedirs(OUT, exist_ok=True)
tok = R.Tekken(D + r"\tekken.json")

# 1) imatrix on calibration text (not the evaluation text)
imp_path = os.path.join(OUT, "imatrix.pt")
if os.path.exists(imp_path):
    imp = torch.load(imp_path)
else:
    g = G.Gen(D)
    g.acts = {}
    t0 = time.time()
    for c in open("calib.txt", encoding="utf-8").read().split("\n=====\n")[:4]:
        g.reset(); g.step(tok.encode(c[:800]))
    imp = {f"{L}:{k}": (sq / n).cpu() for (L, k), (sq, n) in g.acts.items()}
    torch.save(imp, imp_path)
    print(f"imatrix: {len(imp)} matrici in {time.time() - t0:.0f} s", flush=True)
    del g
    torch.cuda.empty_cache()

# 2) tiers from the routing mass
st = json.load(open(os.environ.get("STATS", "calib_stats_big.json")))["mass"]
by = collections.defaultdict(lambda: torch.zeros(512))
for k, v in st.items():
    L, e = map(int, k.split(":")); by[L][e] = v
w = R.Weights(D)
fh = {}


def rd(name):
    """Plain file read of one tensor (the memmap faults pages in at about 0.24 GB/s on this machine)."""
    fn, a, b, dt, sh = w.map[name]
    if fn not in fh:
        fh[fn] = open(os.path.join(D, fn), "rb", buffering=0)
    buf = bytearray(b - a); fh[fn].seek(a); fh[fn].readinto(buf)
    return np.frombuffer(buf, dtype=np.uint8).reshape(sh)


LUT = R._E2M1.cuda()


def mxfp4(name):
    """Decoded expert matrix on the GPU (float32), as nano_ref.Weights.mxfp4."""
    q = torch.from_numpy(rd(name + ".weight").copy()).cuda().long()
    s = torch.from_numpy(rd(name + ".weight_scale").copy()).cuda().float()
    v = torch.stack([LUT[q & 15], LUT[q >> 4]], -1).reshape(q.shape[0], -1)
    return (v.reshape(q.shape[0], -1, 32) * torch.exp2(s - 127)[:, :, None]).reshape(v.shape)


layers = sorted(by)
index = {}
t0 = time.time()
nbytes = [0, 0, 0]
with open(os.path.join(OUT, "experts.bin"), "wb") as f:
    for L in layers:
        order = torch.argsort(by[L], descending=True).tolist()
        n_exact, n_low = int(512 * EXACT), int(512 * LOW)
        tier = {e: (0 if i < n_exact else 2 if i >= 512 - n_low else 1) for i, e in enumerate(order)}
        i1, i2 = imp.get(f"{L}:0"), imp.get(f"{L}:1")
        for e in range(512):
            t = tier[e]
            if t == 2:
                index[f"{L}:{e}"] = [2, 0, 0, 0, 0, 0]
                continue
            if t == 0:
                parts = [rd(f"layers.{L}.experts.{e}.{n}") for n in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")]
            else:
                W1 = mxfp4(f"layers.{L}.experts.{e}.w1"); W2 = mxfp4(f"layers.{L}.experts.{e}.w2")
                parts = [q2.q2k_pack(W1, None if i1 is None else i1.cuda()).cpu().numpy(), np.zeros(0, np.uint8),
                         q2.q2k_pack(W2, None if i2 is None else i2.cuda()).cpu().numpy(), np.zeros(0, np.uint8)]
            off = f.tell()
            for p in parts:
                f.write(p.tobytes())
            pad = (-f.tell()) % 64
            f.write(b"\0" * pad)
            index[f"{L}:{e}"] = [t, off] + [int(p.nbytes) for p in parts]
            nbytes[t] += sum(p.nbytes for p in parts)
        print(f"strato {L}: {time.time() - t0:.0f} s, esatti {nbytes[0] / 1e9:.1f} GB, q2k {nbytes[1] / 1e9:.1f} GB", flush=True)
json.dump({"exact": EXACT, "low": LOW, "experts": index}, open(os.path.join(OUT, "experts.json"), "w"))
print(f"FINE: {sum(nbytes) / 1e9:.1f} GB in experts.bin, {time.time() - t0:.0f} s")
