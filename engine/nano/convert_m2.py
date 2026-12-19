"""(convert_m2.py: the same with w1 in q2k too: 2064384 bytes per expert, fmt 3, experts_m2.bin; see the end of the docstring)
Experts for the paged engine, DS4's mixed recipe: up (w1) as released in MXFP4, down (w2) in q2k (nano/q2.py, 84 bytes
per 256 values) fitted with the importance of each input column (imatrix of the down projection on calib.txt).

Output OUT/experts_m.bin: for every MoE layer L (ascending) and expert e (0..511), EXP_M = 2064384 bytes:
  w1.weight 1572864 | w1.weight_scale 98304 | w2 q2k 1032192 (768 rows x 16 x 84)
A multiple of 4096, so each expert is one unbuffered read. OUT/experts_m.json lists the layers in file order.
"""
import json, os, sys, time
import numpy as np, torch
import nano_ref as R, q2

D = r"C:\Users\silve\models\nemochonk\nano"
OUT = r"C:\Users\silve\models\nemochonk\nano_m"
EXP_M = 2064384
os.makedirs(OUT, exist_ok=True)
imp = torch.load(r"C:\Users\silve\models\nemochonk\nano_paddock\imatrix.pt")
layers = sorted(int(k.split(":")[0]) for k in imp if k.endswith(":1"))
w = R.Weights(D)
LUT = R._E2M1.cuda()
fh = {}

def raw(L, e):
    fn, a0 = w.map[f"layers.{L}.experts.{e}.w1.weight"][:2]
    if fn not in fh:
        fh[fn] = open(os.path.join(D, fn), "rb", buffering=0)
    buf = bytearray(3342336); fh[fn].seek(a0); fh[fn].readinto(buf)
    return np.frombuffer(buf, np.uint8)

start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
path = os.path.join(OUT, "experts_m2.bin")
os.makedirs(OUT + "2", exist_ok=True)
json.dump({"layers": layers, "exp_bytes": EXP_M, "fmt": 3, "file": path}, open(os.path.join(OUT + "2", "experts_m.json"), "w"))
t0 = time.time()
with open(path, "r+b" if start else "wb") as f:
    for li, L in enumerate(layers):
        if li < start:
            continue
        f.seek(li * 512 * EXP_M)
        i2 = imp[f"{L}:1"].cuda(); i1 = imp[f"{L}:0"].cuda()
        for e0 in range(0, 512, 16):
            arrs = [raw(L, e) for e in range(e0, e0 + 16)]
            a = torch.from_numpy(np.stack(arrs)).cuda()
            q = a[:, 1671168:1671168 + 1572864].reshape(16, 768, 2048).long()
            s = a[:, 3244032:].reshape(16, 768, 128).float()
            v = torch.stack([LUT[q & 15], LUT[q >> 4]], -1).reshape(16, 768, 128, 32) * torch.exp2(s - 127)[..., None]
            p = q2.q2k_pack(v.reshape(16, 768, 4096), i2).reshape(16, -1).cpu().numpy()
            q1 = a[:, :1572864].reshape(16, 4096, 384).long()
            s1 = a[:, 1572864:1671168].reshape(16, 4096, 24).float()
            v1 = torch.stack([LUT[q1 & 15], LUT[q1 >> 4]], -1).reshape(16, 4096, 24, 32) * torch.exp2(s1 - 127)[..., None]
            p1 = q2.q2k_pack(v1.reshape(16, 4096, 768), i1).reshape(16, -1).cpu().numpy()
            out = np.concatenate([p1, p], 1)
            assert out.shape[1] == EXP_M
            f.write(out.tobytes())
        print(f"strato {L} ({li + 1}/{len(layers)}): {time.time() - t0:.0f} s", flush=True)
print("FINE", flush=True)
