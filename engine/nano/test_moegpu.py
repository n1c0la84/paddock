import time, numpy as np, torch, nano_ref as R, fp8gemv
w = R.Weights(r"C:\Users\silve\models\nemochonk\nano")
L, es = 21, [3, 17, 40, 41, 99, 120, 200, 301, 400, 511]
on = es[:6]
slot = torch.full((512,), -1, dtype=torch.int32)
for i, e in enumerate(on): slot[e] = i
raw = lambda n: torch.from_numpy(np.array(w.raw(n)[0]))
w1q = torch.stack([raw(f"layers.{L}.experts.{e}.w1.weight") for e in on]).cuda()
w1s = torch.stack([raw(f"layers.{L}.experts.{e}.w1.weight_scale") for e in on]).cuda()
w2q = torch.stack([raw(f"layers.{L}.experts.{e}.w2.weight") for e in on]).cuda()
w2s = torch.stack([raw(f"layers.{L}.experts.{e}.w2.weight_scale") for e in on]).cuda()
ids = torch.tensor(es, device="cuda"); wts = torch.rand(10, device="cuda"); lat = torch.randn(1, 768, device="cuda")
h = torch.empty(10, 4096, device="cuda"); out = torch.empty(1, 768, device="cuda")
fp8gemv.moe_gpu(ids, wts, slot.cuda(), w1q, w1s, w2q, w2s, lat, h, out, 16.0)
ref = torch.zeros(1, 768)
for k, e in enumerate(es):
    if e in on:
        W1 = w.mxfp4(f"layers.{L}.experts.{e}.w1"); W2 = w.mxfp4(f"layers.{L}.experts.{e}.w2")
        ref += float(wts[k]) * (R.clamped_relu2(lat.cpu() @ W1.T, 16.0) @ W2.T)
print(f"errore relativo {float((out.cpu() - ref).abs().max() / ref.abs().max()):.1e}")
sl = slot.cuda(); torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(200): fp8gemv.moe_gpu(ids, wts, sl, w1q, w1s, w2q, w2s, lat, h, out, 16.0)
torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 200
print(f"{dt * 1e6:.0f} us per 6 expert ({6 * 3.34e6 / dt / 1e9:.0f} GB/s)")
