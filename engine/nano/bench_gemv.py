"""GB/s of the FP8 GEMV kernels on trunk-sized matrices (random weights)."""
import ctypes, time, torch, fp8gemv, nano_one as NO
G = fp8gemv._L
dev = "cuda"
for R, C in ((18528, 3072), (3072, 1536), (12288, 3072), (3072, 12288), (262144, 3072)):
    q = torch.randint(0, 120, (R, C), dtype=torch.uint8, device=dev)
    s = torch.rand(R, C // 32, device=dev).bfloat16(); x = torch.randn(C, device=dev); y = torch.empty(R, device=dev)
    st = torch.cuda.current_stream().cuda_stream
    seg = torch.tensor([[q.data_ptr(), s.data_ptr(), y.data_ptr(), 0, R]], dtype=torch.int64, device=dev)
    for name, f in (("fp8_gemv", lambda: G.nano_fp8_gemv(x.data_ptr(), q.data_ptr(), s.data_ptr(), y.data_ptr(), R, C, st)),
                    ("gemv_multi", lambda: G.nano_gemv_multi(x.data_ptr(), C, seg.data_ptr(), 1, R, 0, 1.0, None, 1e-6, st))):
        for _ in range(5): f()
        torch.cuda.synchronize(); n = 50; t0 = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / n
        print(f"{R}x{C} {name}: {dt * 1e6:.0f} us, {(R * C * (1 + 2 / 32)) / dt / 1e9:.0f} GB/s", flush=True)
