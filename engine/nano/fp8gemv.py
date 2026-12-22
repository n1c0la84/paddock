"""y = x @ W.T for one row x, W in FP8 e4m3 with one float32 scale per 32 consecutive values of a row (the trunk's
format in nano_gen/nano_fast), without materializing W in bf16: bin/nano/nano_gpu.dll, on the current stream."""
import ctypes, os, torch
_L = ctypes.CDLL(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "nano", "nano_gpu.dll" if os.name == "nt" else "nano_gpu.so")))
_L.nano_fp8_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]


def gemv(x, q8, s):
    R, C = q8.shape
    x = x.reshape(-1).float().contiguous()
    y = torch.empty(1, R, device=x.device, dtype=torch.float32)
    if _L.nano_fp8_gemv(x.data_ptr(), q8.data_ptr(), s.data_ptr(), y.data_ptr(), R, C, torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("nano_fp8_gemv")
    return y


if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    for R, C in ((4096, 3072), (3072, 6144), (12288, 3072)):
        W = torch.randn(R, C, device="cuda")
        xb = W.reshape(R, -1, 32); s = (xb.abs().amax(2) / 448).contiguous()
        q8 = (xb / s[:, :, None]).reshape(R, C).to(torch.float8_e4m3fn).contiguous()
        x = torch.randn(1, C, device="cuda")
        ref = x @ (q8.float().reshape(R, -1, 32) * s[:, :, None]).reshape(R, C).T
        y = gemv(x, q8, s)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(200): gemv(x, q8, s)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 200
        t0 = time.perf_counter()
        for _ in range(200): (x.to(torch.bfloat16) @ (q8.to(torch.bfloat16).reshape(R, -1, 32) * s.to(torch.bfloat16)[:, :, None]).reshape(R, C).T)
        torch.cuda.synchronize(); d2 = (time.perf_counter() - t0) / 200
        print(f"{R}x{C}: err {float((y - ref).abs().max() / ref.abs().max()):.1e}, {dt * 1e6:.0f} us = {R * C * 1.125 / dt / 1e9:.0f} GB/s; metodo attuale {d2 * 1e6:.0f} us")


_L.nano_moe_gpu.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_float, ctypes.c_void_p]


def moe_gpu(ids, wts, slot, w1q, w1s, w2q, w2s, lat, h, out, clamp):
    """The token's routed experts that live in VRAM (slot >= 0): out [1, 768] (float32), h a [topk, 4096] scratch."""
    if _L.nano_moe_gpu(ids.data_ptr(), wts.data_ptr(), slot.data_ptr(), ids.numel(), w1q.data_ptr(), w1s.data_ptr(),
                       w2q.data_ptr(), w2s.data_ptr(), lat.data_ptr(), h.data_ptr(), out.data_ptr(), float(clamp),
                       torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("nano_moe_gpu")
    return out


_L.nano_gdp_scan.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]


def gdp_scan(S, q, k, v, g, beta):
    """GDP recurrence over T tokens (see csrc/nano_gpu.cu): S [H,64,128] updated in place; returns out [T,H,64]."""
    T, H, N = k.shape[0], k.shape[1], k.shape[2]
    assert q.shape[-1] == 128 and v.shape[-1] == 64 and S.is_contiguous()
    q, k, v, g, beta = [x.float().contiguous() for x in (q, k, v, g, beta)]
    out = torch.empty(T, H, 64, device=S.device)
    if _L.nano_gdp_scan(S.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(), out.data_ptr(),
                        T, H, N, torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("nano_gdp_scan")
    return out
