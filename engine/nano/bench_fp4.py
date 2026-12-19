"""Time of the GEMV kernel on trunk-sized matrices: FP8 (type 0) against packed e2m1 (type 2)."""
import time, torch, fp8gemv, nano_one as NO
G = fp8gemv._L
dev = "cuda"
st = torch.cuda.current_stream().cuda_stream
for R, C in ((18528, 3072), (12288, 3072), (3072, 12288), (3072, 1536)):
    x = torch.randn(C, device=dev); y = torch.empty(R, device=dev)
    s = torch.rand(R, C // 32, device=dev).bfloat16()
    q4 = torch.randint(0, 255, (R, C // 2), dtype=torch.uint8, device=dev)
    for typ, q, by in ((0, torch.randint(0, 120, (R, C), dtype=torch.uint8, device=dev), 1 + 2 / 32),
                       (2, q4, 0.5 + 2 / 32),
                       (3, q4, 0.5 + 2 / 32)):
        seg = torch.tensor([[q.data_ptr(), s.data_ptr(), y.data_ptr(), 0, R | (typ << 32)]], dtype=torch.int64, device=dev)
        f = lambda: G.nano_gemv_multi(x.data_ptr(), C, seg.data_ptr(), 1, R, 0, 1.0, None, 1e-6, st)
        for _ in range(5): f()
        torch.cuda.synchronize(); n = 100; t0 = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / n
        if typ == 2: y2 = y.clone()
        if typ == 3: print("  errore relativo tipo 3 / tipo 2:", float((y - y2).norm() / y2.norm()))
        print(f"{R}x{C} tipo {typ}: {dt * 1e6:.0f} us, {R * C * by / dt / 1e9:.0f} GB/s", flush=True)
