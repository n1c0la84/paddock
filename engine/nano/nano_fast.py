"""Fast Mistral 5 Nano: the trunk on the GPU (nano_gen.Gen's math), the routed experts on the CPU
(bin/nano/nano_cpu.dll) from paddock's three-tier layout (nano/convert.py):
  tier 0, MXFP4 as released, and tier 1, q2k, in experts.bin (memory-mapped: Windows keeps what fits in RAM),
  tier 2, the rarest, read from the official safetensors when a token picks one.
While the CPU computes the routed experts the GPU computes the shared expert.
"""
import collections, concurrent.futures, ctypes, json, os, threading, time
import numpy as np
import torch
import math
import torch.nn.functional as F
import nano_ref as R, nano_gen as G, fp8gemv

D = r"C:\Users\silve\models\nemochonk\nano"
PD = r"C:\Users\silve\models\nemochonk\nano_paddock"
DLL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "nano", "nano_cpu.dll")
P = ctypes.POINTER(ctypes.c_void_p)


E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6]


def fp4_pack(q):
    """FP8 values that are e2m1 levels -> codes (level index | sign << 3), the even column in the low nibble."""
    f = q.float()
    lv = torch.tensor(E2M1, device=f.device)
    c = (f.abs()[..., None] - lv).abs().argmin(-1).to(torch.uint8) | ((f < 0).to(torch.uint8) << 3)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()


def _t4x(name):
    """TRUNK4X: comma-separated name parts kept in FP8."""
    return any(p and p in name for p in os.environ.get("TRUNK4X", "").split(","))


def _fp4_entry(q, sc, name=""):
    """("fp4", codes, scales, seg, y): seg is the one-matrix descriptor of the GEMV kernel (type 3) writing into y,
    made here so that a single-row product needs no allocation while a CUDA graph is captured."""
    p = fp4_pack(q)
    y = torch.empty(p.shape[0], device=p.device)
    # type 3 (x as int8 per 32) except where x is the relu^2 activation (w2: heavy tails), which keeps x in float
    typ = 5 if sc.shape[1] * 16 == p.shape[1] * 2 else 2 if os.environ.get("NANO_FP4X8") == "0" else 3
    seg = torch.tensor([[p.data_ptr(), sc.data_ptr(), y.data_ptr(), 0, p.shape[0] | (typ << 32)]], dtype=torch.int64, device=p.device)
    return ("fp4", p, sc, seg, y)


def fp4_unpack(p, s, dtype=torch.float32):
    if p.is_cuda:                          # one kernel, no index tensors (the prefill does this for every matrix)
        out = torch.empty(p.shape[0], p.shape[1] * 2, dtype=torch.bfloat16, device=p.device)
        L = fp8gemv._L
        L.nano_fp4_dequant.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        if L.nano_fp4_dequant(p.data_ptr(), s.data_ptr(), out.data_ptr(), p.shape[0], p.shape[1] * 2,
                              p.shape[1] * 2 // s.shape[1], torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("nano_fp4_dequant")
        return out if dtype == torch.bfloat16 else out.to(dtype)
    lut = torch.tensor(E2M1 + [-v for v in E2M1], device=p.device, dtype=dtype)
    c = torch.stack([p & 15, p >> 4], -1).reshape(p.shape[0], -1).long()
    bs = c.shape[1] // s.shape[1]
    return (lut[c].reshape(p.shape[0], -1, bs) * s.to(dtype)[:, :, None]).reshape(p.shape[0], -1)


def _b16(name):
    """T4B16: comma-separated name parts quantized with a scale per 16 values (kernel type 5) instead of per 32."""
    return any(p and p in name for p in os.environ.get("T4B16", "w2.weight").split(","))


def _q4_as_fp8(x, imp=None, bs=32):
    """4-bit trunk test: per 32 values an integer grid -8..7 (or e2m1 with GRID=fp4) times a bf16 scale chosen by a
    small search against the squared error, stored as FP8 values that are exactly those levels."""
    if bs != x.shape[2]:
        x = x.reshape(x.shape[0], -1, bs)
    grid = os.environ.get("GRID", "int")
    lv = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=x.device) if grid == "fp4" else None
    am = x.abs().amax(2, keepdim=True).clamp_min(1e-30)
    best, berr = None, None
    top = 6.0 if lv is not None else 7.0
    if imp is not None:                   # imatrix weights, regularized: relative importance + 1
        imp = imp.to(x.device).float()
        wt = (imp / imp.mean().clamp_min(1e-20) + 1.0).reshape(1, -1, bs)
    else:
        wt = None
    fs = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 1.05, 1.1)
    for f in fs:
        sb = (am * f / top).to(torch.bfloat16).float()
        y = x / sb
        if lv is None:
            q = y.round().clamp(-8, 7)
        else:
            a = y.abs().clamp(max=6)
            q = lv[(a[..., None] - lv).abs().argmin(-1)] * y.sign()
        d2 = (q * sb - x) ** 2
        err = (d2 if wt is None else d2 * wt).sum(2, keepdim=True)
        if best is None:
            best, berr, bs = q, err, sb
        else:
            m = err < berr
            best = torch.where(m, q, best); bs = torch.where(m, sb, bs); berr = torch.minimum(err, berr)
    return best.reshape(x.shape[0], -1).to(torch.float8_e4m3fn), bs[..., 0].to(torch.bfloat16)


class Exp(list):
    """The 4 arrays of an expert read from the SSD; .buf is its pooled buffer."""


class _OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", ctypes.c_ulong),
                ("OffsetHigh", ctypes.c_ulong), ("hEvent", ctypes.c_void_p)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileW.restype = ctypes.c_void_p
_k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
_k32.VirtualAlloc.restype = ctypes.c_void_p
_k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
_k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
_BUF = 3342336 + 2 * 4096        # one MXFP4 expert, aligned to pages at both ends


class Fast(G.Gen):
    def __init__(self, d=D, pd=PD, threads=16, max_tokens=256, ssd_cache_mb=1500):
        super().__init__(d, "cuda", expert_cache_mb=0)
        self.trunk_fp8 = True
        self.head_fp8 = False
        self.gpu_set = {}
        # the trunk through plain file reads: a memmap would keep its pages in the working set and push out the experts
        self.w.raw = self._raw
        self.w.mm = {}
        fn, a0, _, _, sh = self.w.map["tok_embeddings.weight"]
        self._emb = (open(os.path.join(d, fn), "rb", buffering=0), a0, sh[1] * 2)
        L = self.lib = ctypes.CDLL(os.path.abspath(DLL))
        L.nano_cpu_init.argtypes = [ctypes.c_int, ctypes.c_int]
        L.nano_moe.argtypes = [ctypes.c_int, ctypes.c_void_p, P, P, P, P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
        self.nth = L.nano_cpu_init(threads, max_tokens)
        self.max_tokens = max_tokens
        self.paged = pd is None                  # all experts through the paged cache of csrc/nano_io.c
        if self.paged:
            moe = [i for i, kind, jj, fk in self.m.blocks if fk == "E"]
            ix = {f"{L}:{e}": [2, 0, 0, 0, 0, 0] for L in moe for e in range(512)}
            pd = PD
        else:
            ix = json.load(open(os.path.join(pd, "experts.json")))["experts"]
        self.ebin = np.zeros(64, np.uint8) if self.paged else np.memmap(os.path.join(pd, "experts.bin"), dtype=np.uint8, mode="r")
        base = self.ebin.ctypes.data
        self.zero = np.zeros(64, np.uint8)
        self.tab = {}            # (L, e) -> (fmt, w1, w1s, w2, w2s) addresses, or None for tier 2
        for k, (t, off, a, b, c, d2) in ix.items():
            Lr, e = map(int, k.split(":"))
            if t == 2:
                self.tab[(Lr, e)] = None
            else:
                z = self.zero.ctypes.data
                self.tab[(Lr, e)] = (0 if t == 0 else 3, base + off, base + off + a if b else z,
                                     base + off + a + b, base + off + a + b + c if d2 else z)
        self.views = {}
        for k, (t, off, a, b, c, d2) in ix.items():
            if t != 2:
                Lr, e = map(int, k.split(":"))
                o = [off, off + a, off + a + b, off + a + b + c, off + a + b + c + d2]
                self.views[(Lr, e)] = [self.ebin[o[i]:o[i + 1]] for i in range(4)]
        self.ssd = concurrent.futures.ThreadPoolExecutor(16)
        self.cpu_pool = concurrent.futures.ThreadPoolExecutor(1)
        self.gslot = {}
        self.n_ssd = self.n_tok_items = self.n_hit = 0
        self.cache = collections.OrderedDict()   # LRU of the SSD-tier experts read recently
        self._pool, self._plock = [], threading.Lock()
        self.cache_n = int(ssd_cache_mb / 3.2)
        self.t_cpu = self.t_ssd = self.t_wait = 0.0
        self.multi_max = 64                      # chunks up to this many tokens go through the paged cache

    def _imp(self, name):
        """The trunk imatrix (imatrix_trunk.py) of this matrix's input, if one was made next to the expert files."""
        if not hasattr(self, "_imat"):
            fn = os.path.join(getattr(self, "mexp", None) or "", "imatrix_trunk.pt")
            self._imat = torch.load(fn) if getattr(self, "mexp", None) and os.path.exists(fn) and os.environ.get("IMAT") == "1" else {}
        return self._imat.get(name)

    # trunk: the bf16 matrices without a checkpoint qscale also as FP8 with our own per-32 scales (VRAM)
    def _entry(self, name):
        e = self.W.get(name)
        if e is not None:
            return e
        base = name[:-len(".weight")] if name.endswith(".weight") else None
        if base and not self.w.has(base + ".qscale_weight") and (name != "output.weight" or self.head_fp8):
            t = self.w.f32(name)
            if t.dim() == 2 and t.numel() > 1 << 20 and t.shape[1] % 32 == 0 and "gate.weight" not in name:
                x = t.reshape(t.shape[0], -1, 32)
                t4 = os.environ.get("TRUNK4", "")
                if t4 and name != "output.weight" and (t4 == "all" or name.split(".")[-2] in t4.split(",")) and not _t4x(name):
                    imp = self._imp(name)
                    parts = [_q4_as_fp8(x[r:r + 1024].to(self.dev), imp, 16 if _b16(name) else 32) for r in range(0, x.shape[0], 1024)]
                    q = torch.cat([p[0] for p in parts]).reshape(t.shape)
                    sc = torch.cat([p[1] for p in parts])
                    if os.environ.get("FP4SIM"):
                        e = ("fp8", q, sc)
                    else:                      # packed e2m1 codes, two per byte, read by the GEMV kernel's type 2
                        e = _fp4_entry(q, sc, name)
                    self.W[name] = e
                    return e
                s = (x.abs().amax(2) / 448).clamp_min(1e-30)
                # the scale in bf16 (2 bytes per 32 values instead of 4: 6% less to read per token), rounded up so
                # that no value passes 448, and the FP8 values made against that rounded scale
                sb = s.to(torch.bfloat16)
                sb = torch.where(sb.float() < s, torch.nextafter(sb, torch.full_like(sb, float("inf"))), sb)
                s = sb
                q8 = (x / s.float()[:, :, None]).clamp(-448, 448).reshape(t.shape).to(torch.float8_e4m3fn)
                e = ("fp8", q8.to(self.dev), s.to(self.dev))
                self.W[name] = e
                return e
        e = super()._entry(name)
        t4 = os.environ.get("TRUNK4", "")
        if (e[0] == "fp8" and t4 and os.environ.get("TRUNK4Q", "1") != "0" and name != "output.weight"
                and (t4 == "all" or name.split(".")[-2] in t4.split(",")) and e[1].shape[1] % 32 == 0 and not _t4x(name)):
            # the checkpoint's own FP8 matrices too: dequantized with their scales, then the same e2m1 search
            x = e[1].reshape(e[1].shape[0], -1, 32)
            imp = self._imp(name)
            parts = [_q4_as_fp8(x[r:r + 1024].float() * e[2][r:r + 1024].float()[:, :, None], imp, 16 if _b16(name) else 32) for r in range(0, x.shape[0], 1024)]
            q = torch.cat([p[0] for p in parts]); sc = torch.cat([p[1] for p in parts])
            e = ("fp8", q, sc) if os.environ.get("FP4SIM") else _fp4_entry(q, sc, name)
            self.W[name] = e
        return e

    def _raw(self, name):
        fn, a, b, dt, sh = self.w.map[name]
        fh = getattr(self._tl, fn, None)
        if fh is None:
            fh = open(os.path.join(self.dir, fn), "rb", buffering=0)
            setattr(self._tl, fn, fh)
        buf = bytearray(b - a); fh.seek(a); fh.readinto(buf)
        return np.frombuffer(buf, dtype=np.uint8), dt, sh

    def _ssd_load(self, k):
        """One SSD-tier expert: its 4 tensors are contiguous in the safetensors file, read with one unbuffered request
        (FILE_FLAG_NO_BUFFERING: ~2.9 GB/s here against ~1.9 through Windows' cache, and no RAM taken by that cache)
        into a page-aligned buffer of a pool. Returns an Exp (4 numpy views) whose .buf goes back to the pool."""
        L, e = k
        m = [self.w.map[f"layers.{L}.experts.{e}.{n}"] for n in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")]
        fn = m[0][0]
        a0 = m[0][1] & ~4095
        n = (m[3][2] - a0 + 4095) & ~4095
        hs = getattr(self._tl, "uh", None)
        if hs is None:
            hs = self._tl.uh = {}
        if fn not in hs:
            hs[fn] = _k32.CreateFileW(os.path.join(self.dir, fn), 0x80000000, 1, None, 3, 0x20000000, None)
        buf = self._buf_get(n)
        got = ctypes.c_ulong()
        ov = _OVERLAPPED(); ov.Offset = a0 & 0xFFFFFFFF; ov.OffsetHigh = a0 >> 32
        if not _k32.ReadFile(hs[fn], buf, n, ctypes.byref(got), ctypes.byref(ov)) or got.value < m[3][2] - a0:
            raise OSError(f"unbuffered read of {k}: {ctypes.get_last_error()}")
        x = Exp(np.frombuffer((ctypes.c_uint8 * (t[2] - t[1])).from_address(buf + t[1] - a0), np.uint8) for t in m)
        x.buf = buf
        return x

    def _buf_get(self, n):
        with self._plock:
            if self._pool:
                return self._pool.pop()
        b = _k32.VirtualAlloc(None, _BUF, 0x3000, 4)
        if not b:
            raise MemoryError("VirtualAlloc")
        torch.cuda.cudart().cudaHostRegister(b, _BUF, 0)      # pinned: asynchronous copies to the GPU
        return b

    def _buf_put(self, x):
        with self._plock:
            self._pool.append(x.buf)

    def _cache_trim(self):
        while len(self.cache) > self.cache_n:
            self._buf_put(self.cache.popitem(last=False)[1])

    def moe(self, shortcut, f, L):
        a = f"layers.{L}."
        T = shortcut.shape[0]
        scores = torch.sigmoid(shortcut @ self.g(a + "gate.weight").T)
        ids = torch.topk(scores + self.g(a + "router_biases"), self.m.topk, dim=-1).indices
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * self.m.rscale
        lat = self.mm_(shortcut, a + "routed_expert_down_proj.weight")
        pack = torch.cat([ids.float(), wts, lat], 1).cpu().numpy()            # the one sync of the layer
        shared = self.ffn(f, a + "shared_experts.w1.weight", a + "shared_experts.w2.weight")   # GPU, meanwhile
        k = self.m.topk
        ids_c = pack[:, :k].astype(np.int64); wts_c = pack[:, k:2 * k]; lat_c = np.ascontiguousarray(pack[:, 2 * k:], dtype=np.float32)
        by = {}
        for t in range(T):
            for j in range(k):
                by.setdefault(int(ids_c[t, j]), []).append((t, float(wts_c[t, j])))
        if self.mass is not None:
            for e, lst in by.items():
                self.mass[(L, e)] += sum(wv for _, wv in lst)
        es = sorted(by)
        if getattr(self, "io", False) and T <= self.multi_max:          # short chunk: through the paged cache (C)
            t0 = time.perf_counter()
            idc = np.ascontiguousarray(ids_c, dtype=np.int32)
            wc = np.ascontiguousarray(wts_c, dtype=np.float32)
            out = np.empty((T, 768), np.float32)
            r = self.lib.nano_layer_multi(L, T, k, idc.ctypes.data, wc.ctypes.data, lat_c.ctypes.data, out.ctypes.data, float(self.m.clamp))
            if r:
                raise RuntimeError(f"nano_layer_multi {r}")
            self.t_cpu += time.perf_counter() - t0
            acc = torch.from_numpy(out).to(self.dev)
            if L in getattr(self, "gx", {}) and self.gx:
                acc = acc + self._gpu_rows(L, es, by, lat, ids, wts)
            routed = self.mm_(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight")
            return routed + shared
        if T > 16:
            return self._moe_hybrid(L, es, by, lat, lat_c, a, shared, ids, wts)
        t0 = time.perf_counter()
        ram, futs = [], {}
        for e in es:
            k2 = (L, e)
            ent = self.tab[k2]
            if ent is not None:
                ram.append((e, ent[0], ent[1:]))
            elif k2 in self.cache:
                self.cache.move_to_end(k2); self.n_hit += 1
                ram.append((e, 0, [x.ctypes.data for x in self.cache[k2]]))
            else:
                futs[e] = self.ssd.submit(self._ssd_load, k2)
        self.n_ssd += len(futs)
        out = self._call(ram, by, T, lat_c)                     # the CPU computes while the SSD reads
        t1 = time.perf_counter()
        if futs:
            cold = []
            for e, fu in futs.items():
                arr = fu.result()
                self.cache[(L, e)] = arr
                cold.append((e, 0, [x.ctypes.data for x in arr]))
            t2 = time.perf_counter()
            out += self._call(cold, by, T, lat_c)
            self._cache_trim()
            self.t_ssd += t2 - t1
            self.t_cpu += time.perf_counter() - t2
        self.t_cpu += t1 - t0
        acc = torch.from_numpy(out).to(self.dev)
        routed = self.mm_(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight")
        return routed + shared

    def _call(self, items, by, T, lat_c):
        """nano_moe over items [(e, fmt, [w1, w1s, w2, w2s] addresses)]: the routed sum of those experts per token."""
        out = np.zeros((T, 768), np.float32)
        if not items:
            return out
        n = len(items)
        fmt = np.array([f for _, f, _ in items], np.uint8)
        arrs = [(ctypes.c_void_p * n)(*[p[i] for _, _, p in items]) for i in range(4)]
        off = np.zeros(n + 1, np.int32); toks, ww = [], []
        for i, (e, _, _) in enumerate(items):
            for t, wv in by[e]:
                toks.append(t); ww.append(wv)
            off[i + 1] = len(toks)
        toks = np.array(toks, np.int32); ww = np.array(ww, np.float32)
        r = self.lib.nano_moe(n, fmt.ctypes.data, arrs[0], arrs[1], arrs[2], arrs[3], off.ctypes.data,
                              toks.ctypes.data, ww.ctypes.data, T, lat_c.ctypes.data, out.ctypes.data, float(self.m.clamp))
        if r:
            raise RuntimeError("nano_moe: too many tokens or items")
        return out

    def keep_resident(self, min_gb, max_gb, hard=False):
        """Asks Windows to keep at least min_gb of this process in RAM (its working set): without it the experts' pages
        are trimmed after the prefill and the decode takes ~36k soft page faults per token. Per process, ends with it."""
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32]
        flags = (0x1 if hard else 0x2) | 0x8          # HARDWS_MIN_ENABLE or _DISABLE, HARDWS_MAX_DISABLE
        ok = k32.SetProcessWorkingSetSizeEx(k32.GetCurrentProcess(), int(min_gb * 2**30), int(max_gb * 2**30), flags)
        return bool(ok) or ctypes.get_last_error()

    def warm(self):
        """Touches every page of the RAM-tier experts once (not those in VRAM), so the decode takes no page faults."""
        t0 = time.time()
        for (L, e), v in self.views.items():
            if e not in self.gpu_set.get(L, ()):
                for x in v:
                    if len(x):
                        int(x[::4096].sum())
        return time.time() - t0

    def _bytes(self, L, e):
        """The expert's arrays (fmt, [w1, w1s, w2, w2s]) as numpy views (RAM tiers) or freshly read (SSD tier)."""
        ent = self.tab[(L, e)]
        if ent is None:
            return 0, self._ssd_load((L, e))
        return ent[0], ent[5]

    def _gpu_rows(self, L, es, by, lat, ids, wts):
        """The VRAM experts' share of a chunk's routed sum (the C path skips them)."""
        acc = torch.zeros(lat.shape[0], 768, device=self.dev)
        latb = lat.to(torch.bfloat16)
        gx = self.gx[L]
        for e in es:
            if e in self.gpu_set.get(L, ()):
                sl = self.gslot[L][e]
                tok = torch.tensor([t for t, _ in by[e]], device=self.dev); wv = torch.tensor([w for _, w in by[e]], device=self.dev)
                W1 = self._deq(gx[0][sl].reshape(4096, 384), gx[1][sl].reshape(4096, 24)); W2 = self._deq(gx[2][sl].reshape(768, 2048), gx[3][sl].reshape(768, 128))
                hh = R.clamped_relu2((latb[tok] @ W1.T).float(), self.m.clamp)
                acc.index_add_(0, tok, (hh.to(torch.bfloat16) @ W2.T).float() * wv[:, None])
        return acc

    def _moe_hybrid(self, L, es, by, lat, lat_c, a, shared, ids, wts):
        """Prefill: the RAM-tier experts on the CPU (a thread; nano_moe releases the GIL) while the GPU computes the
        ones in VRAM and the ones read from the SSD as they arrive (at most 48 reads in flight). The SSD buffers are
        pinned, so each expert goes up with one asynchronous copy; a buffer returns to the pool when its copy is done."""
        T = lat.shape[0]
        on_gpu = self.gpu_set.get(L, ())
        if self.paged:
            ram, cold = [], []
            for e in es:
                if e in on_gpu:
                    continue
                p = self.lib.nano_io_where(L, e) if getattr(self, "io", False) else None
                if p:
                    w2q = 1032192 if self.exp_fmt & 1 else 1671168
                    ram.append((e, self.exp_fmt, [p, p + (w2q if self.exp_fmt & 1 else 1572864), p + w2q, p + (self.exp_bytes if self.exp_fmt & 2 else 3244032)]))
                else:
                    cold.append(e)
        else:
            ram = [(e, self.tab[(L, e)][0], self.tab[(L, e)][1:]) for e in es if e not in on_gpu and self.tab[(L, e)] is not None]
            cold = [e for e in es if e not in on_gpu and self.tab[(L, e)] is None]
        vram = [e for e in es if e in on_gpu]
        t0 = time.perf_counter()
        cpu = self.cpu_pool.submit(self._call, ram, by, T, lat_c)
        futs, nxt, inflight = {}, 0, []

        def refill():
            nonlocal nxt
            while inflight and inflight[0][1].query():
                self._buf_put(inflight.pop(0)[0])
            while nxt < len(cold) and len(futs) < 48:
                futs[cold[nxt]] = self.ssd.submit(self._ssd_load, (L, cold[nxt])); nxt += 1
        refill()
        self.n_ssd += len(cold)
        # token rows per expert, once on the GPU
        k = ids.shape[1]
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        cnt = torch.bincount(flat, minlength=512).cpu().tolist()
        off = [0]
        for c in cnt:
            off.append(off[-1] + c)
        wflat = wts.reshape(-1)
        acc = torch.zeros(T, 768, device=self.dev)
        latb = lat.to(torch.bfloat16)

        def run(e, W1, W2):
            rows = order[off[e]:off[e + 1]]
            tok = rows // k
            hh = R.clamped_relu2((latb[tok] @ W1.T).float(), self.m.clamp)
            acc.index_add_(0, tok, (hh.to(torch.bfloat16) @ W2.T).float() * wflat[rows][:, None])
        for e in vram:
            gx = self.gx[L]; sl = self.gslot[L][e]
            run(e, self._deq(gx[0][sl].reshape(4096, 384), gx[1][sl].reshape(4096, 24)), self._deq(gx[2][sl].reshape(768, 2048), gx[3][sl].reshape(768, 128)))
        NB = 3342336
        G = 16
        offt = torch.tensor(off, device=self.dev)
        for g0 in range(0, len(cold), G):
            grp = cold[g0:g0 + G]
            dev = torch.empty(len(grp), NB, dtype=torch.uint8, device=self.dev)
            for i, e in enumerate(grp):
                tw = time.perf_counter()
                arr = futs.pop(e).result()
                self.t_wait += time.perf_counter() - tw
                host = torch.frombuffer((ctypes.c_uint8 * NB).from_address(arr[0].ctypes.data), dtype=torch.uint8)
                dev[i].copy_(host, non_blocking=True)
                ev = torch.cuda.Event(); ev.record()
                inflight.append((arr, ev))
            refill()
            n = len(grp)
            W1 = self._deq(dev[:, :1572864].reshape(n, 4096, 384), dev[:, 1572864:1671168].reshape(n, 4096, 24))
            W2 = self._deq(dev[:, 1671168:3244032].reshape(n, 768, 2048), dev[:, 3244032:].reshape(n, 768, 128))
            ge = torch.tensor(grp, device=self.dev)
            c = offt[ge + 1] - offt[ge]
            mc = max(cnt[e] for e in grp)
            p = torch.arange(mc, device=self.dev)
            valid = p[None, :] < c[:, None]
            rows = order[(offt[ge][:, None] + p[None, :]).clamp(max=flat.numel() - 1)]
            tok = rows // k
            hh = R.clamped_relu2(torch.bmm(latb[tok], W1.transpose(1, 2)).float(), self.m.clamp)
            y = torch.bmm(hh.to(torch.bfloat16), W2.transpose(1, 2)).float() * (wflat[rows] * valid)[..., None]
            acc.index_add_(0, tok.reshape(-1), y.reshape(-1, 768))
        torch.cuda.current_stream().synchronize()
        for arr, ev in inflight:
            self._buf_put(arr)
        t1 = time.perf_counter()
        out = cpu.result()
        self.t_ssd += t1 - t0
        self.t_cpu += time.perf_counter() - t1
        acc += torch.from_numpy(out).to(self.dev)
        routed = self.mm_(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight")
        return routed + shared

    def _moe_gpu(self, L, es, by, lat, a, shared):
        """Prefill: every expert of the chunk on the GPU, its bytes uploaded and decoded there, all its tokens at once."""
        import q2
        T = lat.shape[0]
        acc = torch.zeros(T, 768, device=self.dev)
        t0 = time.perf_counter()
        miss = [(L, e) for e in es if self.tab[(L, e)] is None]
        futs = {k: self.ssd.submit(self._ssd_load, k) for k in miss}
        self.n_ssd += len(miss)
        for e in es:
            ent = self.tab[(L, e)]
            if e in self.gpu_set.get(L, ()):
                gx = self.gx[L]; sl = int(gx[4][e])
                W1 = self._deq(gx[0][sl].reshape(4096, 384), gx[1][sl].reshape(4096, 24)); W2 = self._deq(gx[2][sl].reshape(768, 2048), gx[3][sl].reshape(768, 128))
            elif ent is None:
                arr = futs[(L, e)].result()
                q1, s1, q2b, s2 = [torch.from_numpy(x).to(self.dev) for x in arr]
                self._buf_put(arr)
                W1 = self._deq(q1.reshape(4096, 384), s1.reshape(4096, 24)); W2 = self._deq(q2b.reshape(768, 2048), s2.reshape(768, 128))
            else:
                v = self.views[(L, e)]
                if ent[0] == 0:
                    q1, s1, q2b, s2 = [torch.from_numpy(x).to(self.dev, non_blocking=True) for x in v]
                    W1 = self._deq(q1.reshape(4096, 384), s1.reshape(4096, 24)); W2 = self._deq(q2b.reshape(768, 2048), s2.reshape(768, 128))
                else:
                    W1 = q2.q2k_unpack(torch.from_numpy(v[0]).to(self.dev).reshape(4096, -1), 768).to(torch.bfloat16)
                    W2 = q2.q2k_unpack(torch.from_numpy(v[2]).to(self.dev).reshape(768, -1), 4096).to(torch.bfloat16)
            tok = torch.tensor([t for t, _ in by[e]], device=self.dev)
            wv = torch.tensor([w for _, w in by[e]], device=self.dev)
            hh = R.clamped_relu2((lat[tok].to(torch.bfloat16) @ W1.T).float(), self.m.clamp)
            acc.index_add_(0, tok, (hh.to(torch.bfloat16) @ W2.T).float() * wv[:, None])
        self.t_ssd += time.perf_counter() - t0
        routed = self.mm_(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight")
        return routed + shared

    def gdp(self, x, L):
        """nano_gen.Gen.gdp with the per-token loop replaced by the nano_gdp_scan kernel."""
        m = self.m
        T, H, K, V, N, C = x.shape[0], m.gH, m.gK, m.gV, m.gN, m.gC
        a = f"layers.{L}.attention."
        st = self.gdp_state.get(L)
        if st is None:
            st = (torch.zeros(H, V, K, device=self.dev), {})
        S, tails = st
        raw = {"q": self.mm(x, a + "wq.weight"), "k": self.mm(x, a + "wk.weight"), "v": self.mm(x, a + "wv.weight")}
        gate = self.mm(x, a + "wo_gate.weight")
        dlog = self.mm(x, a + "w_decay.weight")
        beta = torch.sigmoid(self.mm(x, a + "w_beta.weight")).reshape(T, H, N)
        conv = {}
        for n, z in raw.items():
            prev = tails.get(n)
            if prev is None:
                prev = torch.zeros(C - 1, z.shape[1], device=self.dev)
            full = torch.cat([prev, z], 0)                                    # [C-1+T, ch]
            w = self.g(a + f"{n}_conv1d.weight")                              # [ch, C]
            conv[n] = F.silu(F.conv1d(full.T[None], w[:, None, :], groups=w.shape[0])[0].T)
            tails[n] = full[-(C - 1):]
        q = F.normalize(conv["q"].reshape(T, H, K), dim=-1, eps=1e-6)
        k = F.normalize(conv["k"].reshape(T, H, N, K), dim=-1, eps=1e-6)
        v = conv["v"].reshape(T, H, N, V)
        g = -torch.exp(self.g(a + "decay.A_log")) * F.softplus(dlog + self.g(a + "decay.dt_bias"))
        S = S.contiguous().clone()
        out = fp8gemv.gdp_scan(S, q, k, v, g, beta)                   # the recurrence in one kernel (csrc/nano_gpu.cu)
        self.gdp_state[L] = (S, tails)
        o = out * F.silu(gate.reshape(T, H, V))
        o = R.rmsnorm(o, self.g(a + "o_norm.weight").reshape(H, V), self.m.eps).reshape(T, H * V)
        return self.mm(o, a + "wo.weight")

    def mm_(self, x, name):
        return self.mm(x, name)

    @torch.no_grad()
    def step(self, ids, all_logits=False):
        lg = self._step(ids, all_logits)
        return lg

    @torch.no_grad()
    def _step(self, ids, all_logits):
        fh, a0, rb = self._emb
        rows = np.empty((len(ids), rb // 2), np.uint16)
        for i, t in enumerate(ids):
            fh.seek(a0 + int(t) * rb); fh.readinto(memoryview(rows[i]).cast("B"))
        x = torch.from_numpy(rows.astype(np.int32) << 16).view(torch.float32).to(self.dev)
        S = x[:, None, :].repeat(1, self.m.ns, 1)
        for i, kind, jj, fk in self.m.blocks:
            j = i if fk == "E" else jj
            if fk == "E":
                shortcut = self.norm(self.read(S, f"layers.{j}.shortcut_moe_reader"), f"layers.{j}.shortcut_moe_pre_norm.weight")
            h = self.norm(self.read(S, f"layers.{i}.attention_connection.reader"), f"layers.{i}.attention_norm.weight")
            y = self.gdp(h, i) if kind == "M" else self.mqa(h, i)
            S = self.write(S, y, f"layers.{i}.attention_connection.writer")
            if j is not None:
                f = self.norm(self.read(S, f"layers.{j}.ffn_connection.reader"), f"layers.{j}.ffn_norm.weight")
                u = self.moe(shortcut, f, j) if fk == "E" else \
                    self.ffn(f, f"layers.{j}.ffn.ffn.w1.weight", f"layers.{j}.ffn.ffn.w2.weight")
                S = self.write(S, u, f"layers.{j}.ffn_connection.writer")
        self.pos += len(ids)
        h = self.norm(self.read(S if all_logits else S[-1:], "wide_residual_readout"), "norm.weight")
        lg = self.mm(h, "output.weight").float().cpu()                           # output head on the GPU, bf16
        return lg if all_logits else lg[0]

    def feed(self, ids, chunk=None):
        chunk = chunk or int(os.environ.get("NANO_PCHUNK", "400"))
        lg = None
        for i in range(0, len(ids), chunk):
            lg = self.step(ids[i:i + chunk])
        return lg
