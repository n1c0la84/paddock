"""2-bit expert formats, simulated on decoded weights (quantize + dequantize, on the GPU)."""
import torch


def sym32(W, block=32, scale_dtype=torch.float8_e4m3fn):
    """4 levels s*{-3,-1,1,3} per block of 32, s searched per block, stored in fp8: 2.25 bits per weight."""
    sh = W.shape
    x = W.float().reshape(-1, block)
    amax = x.abs().amax(1, keepdim=True).clamp_min(1e-30)
    best = best_err = None
    for c in torch.linspace(0.5, 1.0, 6).tolist():
        s = amax * c / 3
        if scale_dtype is not None:                       # the stored scale: fp8 relative to a per-row power of two
            s = s.to(torch.bfloat16).float()
        v = (2 * torch.clamp(torch.round((x / s + 3) / 2), 0, 3) - 3) * s
        err = (v - x).square().sum(1, keepdim=True)
        if best is None:
            best, best_err = v, err
        else:
            m = err < best_err
            best = torch.where(m, v, best); best_err = torch.where(m, err, best_err)
    return best.reshape(sh).to(W.dtype)


def asym16(W, block=16):
    """4 uniform levels m + d*{0..3} per block of 16 (Q2_K-like, about 2.6 bits per weight)."""
    sh = W.shape
    x = W.float().reshape(-1, block)
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    best = best_err = None
    for a in torch.linspace(0, 0.3, 7).tolist():
        for b in torch.linspace(0, 0.3, 7).tolist():
            m = lo + (hi - lo) * a; d = ((hi - (hi - lo) * b) - m).clamp_min(1e-30) / 3
            v = m + torch.clamp(torch.round((x - m) / d), 0, 3) * d
            err = (v - x).square().sum(1, keepdim=True)
            if best is None:
                best, best_err = v, err
            else:
                k = err < best_err
                best = torch.where(k, v, best); best_err = torch.where(k, err, best_err)
    return best.reshape(sh).to(W.dtype)


def sym32f(W, block=32, iters=2):
    """Same 4-level format as sym32, scale by Lloyd steps (least squares for the current assignment): faster."""
    sh = W.shape
    x = W.float().reshape(-1, block)
    s = x.abs().amax(1, keepdim=True).clamp_min(1e-30) / 4
    for _ in range(iters + 1):
        l = 2 * torch.clamp(torch.round((x / s + 3) / 2), 0, 3) - 3
        s = ((x * l).sum(1, keepdim=True) / l.square().sum(1, keepdim=True)).clamp_min(1e-30)
    s = s.to(torch.bfloat16).float()
    l = 2 * torch.clamp(torch.round((x / s + 3) / 2), 0, 3) - 3
    return (l * s).reshape(sh).to(W.dtype)


def sym3(W, block=32, iters=2):
    """8 levels s*{-7,-5,...,7} per block of 32 (3.25 bits per weight), for comparison."""
    sh = W.shape
    x = W.float().reshape(-1, block)
    s = x.abs().amax(1, keepdim=True).clamp_min(1e-30) / 7
    for _ in range(iters + 1):
        l = 2 * torch.clamp(torch.round((x / s + 7) / 2), 0, 7) - 7
        s = ((x * l).sum(1, keepdim=True) / l.square().sum(1, keepdim=True)).clamp_min(1e-30)
    l = 2 * torch.clamp(torch.round((x / s + 7) / 2), 0, 7) - 7
    return (l * s).reshape(sh).to(W.dtype)


def asym16f(W, block=16, iters=2):
    """asym16 (m + d*{0..3} per block of 16) with (m, d) refitted by least squares: fast."""
    sh = W.shape
    x = W.float().reshape(-1, block)
    m = x.amin(1, keepdim=True); d = ((x.amax(1, keepdim=True) - m) / 3).clamp_min(1e-30)
    for _ in range(iters):
        l = torch.clamp(torch.round((x - m) / d), 0, 3)
        n = block; sl = l.sum(1, keepdim=True); sll = l.square().sum(1, keepdim=True)
        sx = x.sum(1, keepdim=True); slx = (l * x).sum(1, keepdim=True)
        det = (n * sll - sl * sl)
        ok = det.abs() > 1e-9
        d = torch.where(ok, (n * slx - sl * sx) / det.where(ok, torch.ones_like(det)), d).clamp_min(1e-30)
        m = torch.where(ok, (sx - d * sl) / n, m)
    l = torch.clamp(torch.round((x - m) / d), 0, 3)
    return (m + l * d).reshape(sh).to(W.dtype)


def asym32f(W):
    return asym16f(W, block=32)


def asym_w(W, imp, block=32, iters=3):
    """m + d*{0..3} per block, (m, d) by least squares weighted with the importance of each input column
    (mean square activation on calibration text). Broadcast over rows, nothing as large as W besides x."""
    sh = W.shape
    cols = sh[-1]
    x = W.float().reshape(-1, cols // block, block)                        # [rows, nb, block]
    w = imp.float().reshape(1, cols // block, block)
    w = w / w.mean(2, keepdim=True).clamp_min(1e-30) + 1e-3
    sw = w.sum(2, keepdim=True)
    m = x.amin(2, keepdim=True); d = ((x.amax(2, keepdim=True) - m) / 3).clamp_min(1e-30)
    for _ in range(iters):
        l = torch.clamp(torch.round((x - m) / d), 0, 3)
        wl = w * l
        sl = wl.sum(2, keepdim=True); sll = (wl * l).sum(2, keepdim=True)
        sx = (w * x).sum(2, keepdim=True); slx = (wl * x).sum(2, keepdim=True)
        det = sw * sll - sl * sl
        ok = det.abs() > 1e-12
        d = torch.where(ok, (sw * slx - sl * sx) / det.where(ok, torch.ones_like(det)), d).clamp_min(1e-30)
        m = torch.where(ok, (sx - d * sl) / sw, m)
    l = torch.clamp(torch.round((x - m) / d), 0, 3)
    return (m + l * d).reshape(sh).to(W.dtype)


def q2k(W, imp=None, iters=2):
    """Realistic 2.625 bits per weight (Q2_K-like layout, our own code): per 16 values a 4-bit scale and a 4-bit min,
    per 256 values two fp16 super-scales; value = dsc * sc * q - dmn * mn, q in 0..3."""
    sh = W.shape
    cols = sh[-1]
    x = W.float().reshape(-1, cols // 256, 16, 16)                       # [rows, superblocks, sub, 16]
    w = torch.ones(1, 1, 1, 1, device=W.device) if imp is None else \
        (imp.float() / imp.float().mean().clamp_min(1e-30) + 1e-3).reshape(1, cols // 256, 16, 16)
    sw = (w * torch.ones_like(x[..., :1, :1, :])).sum(-1, keepdim=True) if imp is None else w.sum(-1, keepdim=True)
    m = x.amin(-1, keepdim=True).clamp_max(0); d = ((x.amax(-1, keepdim=True) - m) / 3).clamp_min(1e-30)
    for _ in range(iters):                                                 # free (d, m) per 16, as asym16f
        l = torch.clamp(torch.round((x - m) / d), 0, 3)
        wl = w * l; sl = wl.sum(-1, keepdim=True); sll = (wl * l).sum(-1, keepdim=True)
        sx = (w * x).sum(-1, keepdim=True); slx = (wl * x).sum(-1, keepdim=True)
        det = sw * sll - sl * sl; ok = det.abs() > 1e-12
        d = torch.where(ok, (sw * slx - sl * sx) / det.where(ok, torch.ones_like(det)), d).clamp_min(1e-30)
        m = torch.where(ok, (sx - d * sl) / sw, m).clamp_max(0)
    mn = -m                                                                # >= 0
    dsc = (d.amax(-2, keepdim=True) / 15).clamp_min(1e-30).bfloat16().float()
    dmn = (mn.amax(-2, keepdim=True) / 15).clamp_min(1e-30).bfloat16().float()
    sc = torch.clamp(torch.round(d / dsc), 1, 15); mq = torch.clamp(torch.round(mn / dmn), 0, 15)
    dq, mnq = dsc * sc, dmn * mq
    l = torch.clamp(torch.round((x + mnq) / dq), 0, 3)
    return (dq * l - mnq).reshape(sh).to(W.dtype)


def q2k_w(W, imp):
    return q2k(W, imp)


# ---------------------------------------------------------------- packed q2k (the format the engine stores)
# Per row, per 256 values (16 sub-blocks of 16 consecutive values), 84 bytes:
#   bf16 dsc, bf16 dmn, 16 bytes sc | mn << 4, 64 bytes of 2-bit q: value v (0..255) in byte v % 64, bits 2 * (v // 64).
# value = dsc * sc[v // 16] * q[v] - dmn * mn[v // 16].
Q2K_BYTES = 84


def q2k_params(W, imp=None, iters=2):
    """Same fit as q2k(); returns (dsc, dmn, sc, mn, l) for packing."""
    sh = W.shape
    cols = sh[-1]
    x = W.float().reshape(-1, cols // 256, 16, 16)
    w = torch.ones(1, 1, 1, 1, device=W.device) if imp is None else \
        (imp.float() / imp.float().mean().clamp_min(1e-30) + 1e-3).reshape(1, cols // 256, 16, 16)
    sw = (w * torch.ones_like(x[..., :1, :1, :])).sum(-1, keepdim=True) if imp is None else w.sum(-1, keepdim=True)
    m = x.amin(-1, keepdim=True).clamp_max(0); d = ((x.amax(-1, keepdim=True) - m) / 3).clamp_min(1e-30)
    for _ in range(iters):
        l = torch.clamp(torch.round((x - m) / d), 0, 3)
        wl = w * l; sl = wl.sum(-1, keepdim=True); sll = (wl * l).sum(-1, keepdim=True)
        sx = (w * x).sum(-1, keepdim=True); slx = (wl * x).sum(-1, keepdim=True)
        det = sw * sll - sl * sl; ok = det.abs() > 1e-12
        d = torch.where(ok, (sw * slx - sl * sx) / det.where(ok, torch.ones_like(det)), d).clamp_min(1e-30)
        m = torch.where(ok, (sx - d * sl) / sw, m).clamp_max(0)
    mn = -m
    dsc = (d.amax(-2, keepdim=True) / 15).clamp_min(1e-30).bfloat16().float()
    dmn = (mn.amax(-2, keepdim=True) / 15).clamp_min(1e-30).bfloat16().float()
    sc = torch.clamp(torch.round(d / dsc), 1, 15); mq = torch.clamp(torch.round(mn / dmn), 0, 15)
    l = torch.clamp(torch.round((x + dmn * mq) / (dsc * sc)), 0, 3)
    return dsc, dmn, sc, mq, l


def q2k_pack(W, imp=None):
    """[..., rows, cols] -> uint8 [..., rows, cols / 256 * 84]."""
    sh = W.shape
    rows = W.reshape(-1, sh[-1]).shape[0]; nsb = sh[-1] // 256
    dsc, dmn, sc, mq, l = q2k_params(W, imp)
    out = torch.empty(rows, nsb, Q2K_BYTES, dtype=torch.uint8, device=W.device)
    out[:, :, 0:2] = dsc.reshape(rows, nsb, 1).bfloat16().view(torch.int16).view(torch.uint8).reshape(rows, nsb, 2)
    out[:, :, 2:4] = dmn.reshape(rows, nsb, 1).bfloat16().view(torch.int16).view(torch.uint8).reshape(rows, nsb, 2)
    out[:, :, 4:20] = (sc.reshape(rows, nsb, 16).to(torch.uint8) | (mq.reshape(rows, nsb, 16).to(torch.uint8) << 4))
    q = l.reshape(rows, nsb, 4, 64).to(torch.uint8)                              # [.., v // 64, v % 64]
    out[:, :, 20:84] = q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)
    return out.reshape(*sh[:-1], nsb * Q2K_BYTES)


def q2k_unpack(P, cols):
    sh = P.shape
    nsb = cols // 256
    p = P.reshape(-1, nsb, Q2K_BYTES)
    dsc = p[:, :, 0:2].contiguous().view(torch.bfloat16).float()                 # [rows, nsb, 1]
    dmn = p[:, :, 2:4].contiguous().view(torch.bfloat16).float()
    sc = (p[:, :, 4:20] & 15).float(); mq = (p[:, :, 4:20] >> 4).float()         # [rows, nsb, 16]
    qb = p[:, :, 20:84]
    l = torch.stack([(qb >> (2 * k)) & 3 for k in range(4)], 2).reshape(-1, nsb, 16, 16).float()
    v = dsc[..., None] * sc[..., None] * l - dmn[..., None] * mq[..., None]
    return v.reshape(*sh[:-1], cols)
