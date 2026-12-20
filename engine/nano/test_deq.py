"""nano_exp_deq against the PyTorch decoding (_deq, q2.q2k_unpack): an expert of experts_m.bin (fmt 2) and one of the
official files (MXFP4 w2, fmt 0)."""
import os, ctypes, numpy as np, torch, fp8gemv, q2, nano_gen as G, nano_ref as R
L = fp8gemv._L; L.nano_exp_deq.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lut = R._E2M1; lut2 = torch.stack([lut[torch.arange(256) & 15], lut[torch.arange(256) >> 4]], -1).to(torch.bfloat16).cuda()
def deq(q, s):
    x = lut2[q.long()].reshape(*q.shape[:-1], -1, 32)
    return (x * torch.exp2(s.float() - 127).to(torch.bfloat16)[..., None]).reshape(*q.shape[:-1], -1)
EB = 2703360
f = open(os.path.join(os.environ["MEXP"], "experts_m.bin"), "rb"); f.seek(EB * 1234); raw = np.frombuffer(f.read(EB * 3), np.uint8)
dev = torch.from_numpy(raw.copy()).cuda().view(3, EB)
w1 = torch.empty(3, 4096, 768, dtype=torch.bfloat16, device="cuda"); w2 = torch.empty(3, 768, 4096, dtype=torch.bfloat16, device="cuda")
assert L.nano_exp_deq(dev.data_ptr(), 3, EB, 2, w1.data_ptr(), w2.data_ptr(), None) == 0; torch.cuda.synchronize()
r1 = deq(dev[:, :1572864].reshape(3, 4096, 384), dev[:, 1572864:1671168].reshape(3, 4096, 24))
r2 = q2.q2k_unpack(dev[:, 1671168:].reshape(3 * 768, 1344), 4096).reshape(3, 768, 4096).to(torch.bfloat16)
print("fmt 2: w1 uguale", torch.equal(w1, r1), " w2 diff max", (w2.float() - r2.float()).abs().max().item(), "scala", r2.float().abs().max().item())
NB = 3342336
rnd = torch.randint(0, 256, (2, NB), dtype=torch.uint8, device="cuda")
rnd[:, 1572864:1671168] = torch.randint(110, 135, (2, 98304), dtype=torch.uint8, device="cuda")
rnd[:, 3244032:] = torch.randint(110, 135, (2, NB - 3244032), dtype=torch.uint8, device="cuda")
w1 = torch.empty(2, 4096, 768, dtype=torch.bfloat16, device="cuda"); w2 = torch.empty(2, 768, 4096, dtype=torch.bfloat16, device="cuda")
assert L.nano_exp_deq(rnd.data_ptr(), 2, NB, 0, w1.data_ptr(), w2.data_ptr(), None) == 0; torch.cuda.synchronize()
r1 = deq(rnd[:, :1572864].reshape(2, 4096, 384), rnd[:, 1572864:1671168].reshape(2, 4096, 24))
r2 = deq(rnd[:, 1671168:3244032].reshape(2, 768, 2048), rnd[:, 3244032:].reshape(2, 768, 128))
print("fmt 0: w1 uguale", torch.equal(w1, r1), " w2 uguale", torch.equal(w2, r2))
