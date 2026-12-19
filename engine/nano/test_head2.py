"""Two-stage head against the exact FP8 head on real readouts: error of the 4-bit screen, candidates, argmax."""
import os, ctypes, torch, numpy as np, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO, fp8gemv
tok = R.Tekken(NF.D + r"\\tekken.json")
import time; T0 = time.time()
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP") or None); g.prepare(gpu_experts=0, ram_gb=8)
ids = G.chat_ids(tok, "Spiegami come funziona la fotosintesi, in breve.")
print("pronto", round(time.time() - T0), "s", flush=True)
lg = g.feed(ids); t = int(lg.argmax()); print("prefill", round(time.time() - T0), "s", flush=True)
e = g._entry("output.weight"); q4, s4 = g.h4
errs, nc, same = [], [], 0
for n in range(10):
    lg = g.step([t]); t2 = int(lg.argmax())
    x = g.fb["ro"].clone()
    ex = torch.empty(e[1].shape[0], device="cuda"); fp8gemv._L.nano_fp8_gemv(x.data_ptr(), e[1].data_ptr(), e[2].data_ptr(), ex.data_ptr(), e[1].shape[0], 3072, torch.cuda.current_stream().cuda_stream)
    W4 = None
    # approximate logits: dequantize the 4-bit head in chunks
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.], device="cuda")
    ap = torch.empty_like(ex)
    for r0 in range(0, ex.numel(), 4096):
        qq = q4[r0:r0 + 4096].long(); w = torch.stack([(qq & 15) - 8., (qq >> 4) - 8.], -1).reshape(qq.shape[0], 96, 32) * s4[r0:r0 + 4096].float()[:, :, None]
        ap[r0:r0 + 4096] = w.reshape(qq.shape[0], 3072) @ x
    d = (ap - ex).abs(); errs.append((d.max().item(), d.mean().item()))
    nc.append(int(g.h_state[1].item()))
    same += int(ex.argmax()) == t2
    full = lg.to("cuda") if lg.device.type != "cuda" else lg
    t = t2
print("errore 4 bit: max %.3f, medio %.4f" % (max(e[0] for e in errs), np.mean([e[1] for e in errs])))
print("candidati esatti per token: min %d, medio %.0f, max %d" % (min(nc), np.mean(nc), max(nc)))
print(f"argmax uguale alla testa esatta: {same}/10")
