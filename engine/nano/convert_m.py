"""Experts for the paged engine, DS4's mixed recipe: up (w1) as released in MXFP4, down (w2) in q2k (nano/q2.py, 84 bytes
per 256 values) fitted with the importance of each input column (imatrix of the down projection on calib.txt).

Output OUT/experts_m.bin: for every MoE layer L (ascending) and expert e (0..511), EXP_M = 2703360 bytes:
  w1.weight 1572864 | w1.weight_scale 98304 | w2 q2k 1032192 (768 rows x 16 x 84)
A multiple of 4096, so each expert is one unbuffered read. OUT/experts_m.json lists the layers in file order.
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
import nano_ref as R, q2


def calibrate(directory, target):
    """Match convert.py's four calibration prompts without building its tiered file."""
    import nano_gen as G
    tok = R.Tekken(directory / "tekken.json")
    text = Path(__file__).with_name("calib.txt").read_text(encoding="utf-8")
    prompts = [tok.encode(c[:800]) for c in text.split("\n=====\n")[:4]]
    lengths = [len(ids) for ids in prompts]

    class Calibration(G.Gen):
        # Keep mixer states separate, then batch the independent FFN rows
        # across prompts. Each expert is read at most once per layer.
        def mixer(self, fn, x, layer):
            self.W.clear()
            parts = []
            for part in x.split(lengths):
                self.reset()
                parts.append(fn(part, layer))
            return torch.cat(parts)

        def gdp(self, x, layer):
            return self.mixer(super().gdp, x, layer)

        def mqa(self, x, layer):
            return self.mixer(super().mqa, x, layer)

        def moe(self, shortcut, f, layer):
            result = super().moe(shortcut, f, layer)
            print(f"Calibrated layer {layer}", flush=True)
            return result

    # Gen prefetches up to 64 experts at a time (about 214 MB).
    g = Calibration(directory, expert_cache_mb=256)
    g.acts = {}
    g.step([token for ids in prompts for token in ids])
    imp = {f"{layer}:{k}": (sq / n).cpu() for (layer, k), (sq, n) in g.acts.items()}
    tmp = target.with_suffix(".pt.part")
    torch.save(imp, tmp)
    tmp.replace(target)
    return imp


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("start", type=int, nargs="?", help="resume at this zero-based layer index")
parser.add_argument("--dir", type=Path, default=Path(r"C:\Users\silve\models\nemochonk\nano") if os.name == "nt" else None,
                    required=os.name != "nt", help="official checkpoint directory")
parser.add_argument("--out", type=Path, help="output directory (default: nano_m next to the checkpoint)")
parser.add_argument("--imatrix", type=Path, help="existing importance matrix, otherwise calibrate if missing")
parser.add_argument("--calibrate-only", action="store_true")
args = parser.parse_args()
D = args.dir.resolve()
OUT = args.out or D.parent / "nano_m"
EXP_M = 2703360
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "experts_m.bin.part"
final = OUT / "experts_m.bin"
meta = OUT / "experts_m.json"
if not args.calibrate_only and (final.exists() or meta.exists()):
    parser.error("output already exists, choose another --out")
if not (D / "params.json").is_file() or not list(D.glob("consolidated-*.safetensors")):
    parser.error("expected params.json and the official consolidated safetensors")
torch.set_num_threads(1)
legacy = D.parent / "nano_paddock" / "imatrix.pt"
imatrix = args.imatrix or (legacy if legacy.exists() else OUT / "imatrix.pt")
if args.imatrix or imatrix.exists():
    imp = torch.load(imatrix, map_location="cpu", weights_only=True)
else:
    imp = calibrate(D, imatrix)
    torch.cuda.empty_cache()
if args.calibrate_only:
    raise SystemExit(0)
layers = sorted(int(k.split(":")[0]) for k in imp if k.endswith(":1"))
w = R.Weights(D)
expected = sorted({int(k.split(".")[1]) for k in w.map if k.endswith(".experts.0.w1.weight")})
if len(layers) != 28 or not set(layers).issubset(expected):
    parser.error("expected calibration entries for all 28 Nano MoE layers")
start = args.start or 0
if not 0 <= start < len(layers) or (start and (not path.exists() or path.stat().st_size < start * 512 * EXP_M)):
    parser.error("invalid resume index or missing completed layers")
if args.start is None and path.exists():
    parser.error("partial file exists, resume with a completed layer count or choose another output")
if any(not torch.isfinite(imp[f"{L}:1"]).all() or imp[f"{L}:1"].numel() != 4096 for L in layers):
    parser.error("invalid importance matrix")
LUT = R._E2M1.cuda()
fh = {}

def read_batch(layer, first):
    # Read a batch into one array while CUDA packs the previous batch.
    batch = np.empty((16, 3342336), np.uint8)
    for i, row in enumerate(batch):
        prefix = f"layers.{layer}.experts.{first + i}."
        fn, a0 = w.map[prefix + "w1.weight"][:2]
        for name, offset, size in (("w1.weight", 0, 1572864), ("w1.weight_scale", 1572864, 98304),
                                   ("w2.weight", 1671168, 1572864), ("w2.weight_scale", 3244032, 98304)):
            if w.map[prefix + name][:3] != (fn, a0 + offset, a0 + offset + size):
                raise ValueError(f"unexpected tensor layout for {prefix}{name}")
        if fn not in fh:
            fh[fn] = open(D / fn, "rb", buffering=0)
        fh[fn].seek(a0)
        if fh[fn].readinto(row) != row.nbytes:
            raise EOFError(f"short expert read at {fn}:{a0}")
    return batch


def pack_batch(batch, importance):
    a = torch.from_numpy(batch[:, 1671168:].copy()).cuda()
    q = a[:, :1572864].reshape(16, 768, 2048).long()
    s = a[:, 1572864:].reshape(16, 768, 128).float()
    v = torch.stack([LUT[q & 15], LUT[q >> 4]], -1).reshape(16, 768, 128, 32) * torch.exp2(s - 127)[..., None]
    packed = q2.q2k_pack(v.reshape(16, 768, 4096), importance).reshape(16, -1).cpu().numpy()
    return np.concatenate([batch[:, :1671168], packed], axis=1)


t0 = time.monotonic()
mode = "r+b" if path.exists() else "xb"
with open(path, mode) as f, ThreadPoolExecutor(1) as reader:
    f.seek(start * 512 * EXP_M)
    for li, layer in enumerate(layers[start:], start):
        i2 = imp[f"{layer}:1"].cuda()
        pending = reader.submit(read_batch, layer, 0)
        for e0 in range(0, 512, 16):
            batch = pending.result()
            if e0 + 16 < 512:
                pending = reader.submit(read_batch, layer, e0 + 16)
            out = pack_batch(batch, i2)
            if out.shape != (16, EXP_M):
                raise ValueError("unexpected packed expert shape")
            f.write(memoryview(out))
        f.flush()
        print(f"Layer {layer} ({li + 1}/{len(layers)}) in {time.monotonic() - t0:.1f} s", flush=True)
    f.truncate()
if path.stat().st_size != len(layers) * 512 * EXP_M:
    raise RuntimeError("incomplete expert file")
path.replace(final)
tmp = meta.with_suffix(".json.part")
tmp.write_text(json.dumps({"layers": layers, "exp_bytes": EXP_M}))
tmp.replace(meta)
print(f"Completed {final}", flush=True)
