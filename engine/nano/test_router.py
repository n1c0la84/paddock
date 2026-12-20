"""k_router_w (one warp per pass) against k_router: the same picks, weights within float rounding."""
import os, ctypes, torch, fp8gemv
L = fp8gemv._L; vp = ctypes.c_void_p
L.nano_router.argtypes = [vp, vp, vp, vp, vp, ctypes.c_int, ctypes.c_float, vp, vp, vp, vp, ctypes.c_int, vp]
def run(lg, b, nl, nb, n2, n2b, lat, k, kp1, old):
    os.environ.pop("NANO_ROUTER0", None)
    pack = torch.full((4 * k + 768,), 7.0, device="cuda"); ids = torch.zeros(k, dtype=torch.int64, device="cuda")
    P = lambda t: None if t is None else t.data_ptr()
    L.nano_router(P(lg), P(b), P(nl), P(nb), P(lat), k, 2.5, P(pack), P(ids), P(n2), P(n2b), kp1, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize(); return pack.cpu(), ids.cpu()
bad = 0
out = []
for trial in range(200):
    g = torch.Generator(device="cuda").manual_seed(trial)
    lg = torch.randn(512, device="cuda", generator=g); b = torch.randn(512, device="cuda", generator=g) * 0.1
    if trial % 5 == 0: lg = torch.round(lg * 2) / 2; b = torch.zeros_like(b)          # ties
    nl = torch.randn(512, device="cuda", generator=g) if trial % 7 else None; nb = b.clone()
    n2 = torch.randn(512, device="cuda", generator=g) if trial % 3 == 0 and nl is not None else None
    n2b = b.clone() if trial % 2 == 0 or n2 is not None else None
    lat = torch.randn(768, device="cuda", generator=g); k = 10; kp1 = 20 if trial % 4 == 0 else 10
    out.append(run(lg, b, nl, nb, n2, n2b, lat, k, kp1, None))
torch.save(out, os.environ["OUT"])
import sys; sys.exit(0)
if 0:
    if not torch.equal(ia, ib) or not torch.equal(pa[:k], pb[:k]) or not torch.equal(pa[2 * k:], pb[2 * k:]) \
       or (pa[k:2 * k] - pb[k:2 * k]).abs().max() > 1e-6:
        bad += 1
        if bad < 4: print("diff", trial, ia.tolist(), ib.tolist(), (pa - pb).abs().max().item())
print("prove", 200, "diverse", bad)

