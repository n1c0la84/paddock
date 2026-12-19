import time, torch, fp8gemv, nano_one as NO
G = fp8gemv._L; R, C = 262144, 3072; dev = "cuda"
q8 = torch.randint(0, 120, (R, C), dtype=torch.uint8, device=dev); s8 = (torch.rand(R, C // 32, device=dev) * 1e-2).bfloat16()
q4 = torch.randint(0, 255, (R, C // 2), dtype=torch.uint8, device=dev); s4 = (torch.rand(R, C // 32, device=dev) * 1e-2).bfloat16()
x = torch.randn(C, device=dev); y = torch.empty(R, device=dev); st_ = torch.zeros(4, dtype=torch.int32, device=dev); cand = torch.zeros(4096, dtype=torch.int32, device=dev)
st = torch.cuda.current_stream().cuda_stream
fs = {"fp8": lambda: G.nano_fp8_gemv(x.data_ptr(), q8.data_ptr(), s8.data_ptr(), y.data_ptr(), R, C, st),
      "head2": lambda: G.nano_head2(x.data_ptr(), q4.data_ptr(), s4.data_ptr(), q8.data_ptr(), s8.data_ptr(), y.data_ptr(), R, C, 8.0, st_.data_ptr(), cand.data_ptr(), 4096, st)}
for k, f in fs.items():
    for _ in range(3): f()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(20): f()
    torch.cuda.synchronize(); print(k, f"{(time.perf_counter() - t0) / 20 * 1e3:.2f} ms", flush=True)
