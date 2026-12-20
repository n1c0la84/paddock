"""Decode with one CUDA graph per token.

Graphed replays 29 graphs per token and, between two of them, Python copies the routing to the host, calls the CPU
experts and copies their sum back: 28 synchronizations and Python round trips per token. Here the whole token is a
single graph. At each MoE layer a small kernel writes the routing into mapped host memory and raises a flag; the next
kernel spins on a flag the CPU raises when the routed experts' sum is in mapped memory, copies it and lets the trunk
go on. On the host one C call (nano_token) answers the 28 layers without touching the driver.
"""
import ctypes, math, os, threading, time
import numpy as np, torch
import nano_graph as NG, nano_fast as NF
import fp8gemv

_G = fp8gemv._L
_G.nano_mapped_alloc.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
_G.nano_post.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
_G.nano_wait.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]


def mapped(nbytes):
    h, d = ctypes.c_void_p(), ctypes.c_void_p()
    if _G.nano_mapped_alloc(nbytes, ctypes.byref(h), ctypes.byref(d)):
        raise RuntimeError("cudaHostAlloc mapped")
    return h.value, d.value


class One(NG.Graphed):
    def _capture(self):
        if getattr(self, "_lq", None) is not None:      # the replay thread of an older graph
            self._lq.put(False); self._lq = None
        for i, kind, jj, fk in self.m.blocks:
            if kind != "M":
                a = f"layers.{i}.attention."
                for n in ("indexer.q_input_norm.weight", "indexer.q_input_norm.bias", "indexer.wq_b.weight", "indexer.weights_proj.weight"):
                    self.g(a + n)
        self._alloc()
        self._moe_order()
        self._to_static()
        snap = ({i: t.clone() for i, t in self.sS.items()}, {i: {n: t.clone() for n, t in d.items()} for i, d in self.sT.items()})
        k = self.m.topk
        self.P = getattr(self, "pack_len", 3 * k + 768)
        moes = [i for i, kind, jj, fk in self.m.blocks if fk == "E"]
        nl = len(moes)
        self.h_pack, d_pack = mapped(nl * self.P * 4)
        self.h_out, d_out = mapped(nl * 768 * 4)
        self.h_flag, d_flag = mapped(64)
        self.flags = (ctypes.c_uint * 16).from_address(self.h_flag)
        self.tick = 64
        self.flags[4] = self.tick                       # the graph reads the token's tick at flags[4]
        d_tick = d_flag + 16
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                     # warm-up run, not captured
            gen = self._program()
            while next(gen) is not None:
                pass
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        self.moe_layers = []
        gen = self._program()
        with torch.cuda.graph(gr):
            st = torch.cuda.current_stream().cuda_stream
            n = 0
            while True:
                r = next(gen)
                if r is None:
                    break
                if isinstance(r, tuple) and r[0] == "wait":     # a post was already emitted; the GPU did other work since
                    r = r[1]
                else:
                    pk = self.pack_dev.contiguous()
                    if _G.nano_post(pk.data_ptr(), d_pack + n * self.P * 4, self.P, d_flag, d_tick, n + 1, st):
                        raise RuntimeError("nano_post")
                    if isinstance(r, tuple):                     # ("post", j): the program goes on before waiting
                        continue
                if _G.nano_wait(d_flag, d_tick, n + 1, d_out + n * 768 * 4, self.acc_in.data_ptr(), 768, st):
                    raise RuntimeError("nano_wait")
                self.moe_layers.append(r)
                n += 1
        self.graphs = [(gr, None)]
        self.logits_static = self.logits_dev
        self._gen_keep = gen
        self.Ls = (ctypes.c_int * nl)(*self.moe_layers)
        L = self.lib
        L.nano_token.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        for i, t in snap[0].items():
            self.sS[i].copy_(t)
            for nn, u in snap[1][i].items():
                self.sT[i][nn].copy_(u)

    @torch.no_grad()
    def decode(self, tok):
        if self.graphs is None:
            self._capture()
        if not self.static_live:
            self._to_static()
        tm = self.tm = getattr(self, "tm", np.zeros(6)); t0 = time.perf_counter()
        fh, a0, rb = self._emb
        row = np.empty(rb // 2, np.uint16)
        fh.seek(a0 + int(tok) * rb); fh.readinto(memoryview(row).cast("B"))
        self.x_in.copy_(torch.from_numpy(row.astype(np.int32) << 16).view(torch.float32)[None])
        self.pos_t.fill_(self.pos)
        self.tick += 64
        self.flags[4] = self.tick
        if getattr(self, "_lq", None) is None:          # the launch blocks on WDDM: a persistent thread replays the graph
            import queue
            self._lq, self._ld = queue.SimpleQueue(), queue.SimpleQueue()
            def loop(gr=self.graphs[0][0], lq=self._lq, ld=self._ld):
                while lq.get():
                    try:
                        gr.replay(); ld.put(None)
                    except BaseException as ex:
                        ld.put(ex)
            threading.Thread(target=loop, daemon=True).start()
        t1 = time.perf_counter(); tm[0] += t1 - t0
        self._lq.put(True)
        t2 = time.perf_counter(); tm[1] += t2 - t1
        r = self.lib.nano_token(len(self.moe_layers), self.Ls, self.h_flag, self.tick, self.h_pack, self.P,
                                self.h_out, 768, self.m.topk, float(self.m.clamp))
        t3 = time.perf_counter(); tm[2] += t3 - t2
        ex = self._ld.get()
        t4 = time.perf_counter(); tm[3] += t4 - t3
        if ex is not None:
            raise ex
        if r:
            raise RuntimeError(f"nano_token {r}")
        self.pos += 1
        out = self.logits_static[0].cpu()
        tm[4] += time.perf_counter() - t4
        return out


# ---------------------------------------------------------------- fused program (csrc/nano_gpu.cu, fused kernels)
_vp, _i, _f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
_G.nano_read_norm.argtypes = [_vp, _vp, _i, _vp, _f, _vp, _i, _vp]
_G.nano_write.argtypes = [_vp, _vp, _vp, _vp, _i, _i, _vp]
_G.nano_fill_streams.argtypes = [_vp, _vp, _i, _i, _vp]
_G.nano_gemv_multi.argtypes = [_vp, _i, _vp, _i, _i, _i, _f, _vp, _f, _vp]
_G.nano_gemv_e2.argtypes = [_vp, _i, _vp, _i, _i, _i, _f, _vp, _f, _vp]
_G.nano_mq_decode.argtypes = [_vp] * 16
_G.nano_gdp_conv.argtypes = [_vp, _vp, _vp, _vp, _i, _vp]
_G.nano_gdp_norm.argtypes = [_vp, _vp, _i, _i, _vp, _vp, _vp, _vp, _vp, _vp, _i, _i, _vp]
_G.nano_gdp_out.argtypes = [_vp, _vp, _vp, _f, _vp, _i, _i, _vp]
_G.nano_head2.argtypes = [_vp, _vp, _vp, _vp, _vp, _vp, _i, _i, _f, _vp, _vp, _i, _vp]
_G.nano_router.argtypes = [_vp, _vp, _vp, _vp, _vp, _i, _f, _vp, _vp, _vp, _vp, _i, _vp]


def head4(q8, s8, rows=2048):
    """int4 copy of an FP8 head for the screening pass: value = (nibble - 8) * scale, one bf16 scale per 32 (rounded
    up from amax / 7), low nibble = even column."""
    R, C = q8.shape
    q4 = torch.empty(R, C // 2, dtype=torch.uint8, device=q8.device)
    s4 = torch.empty(R, C // 32, dtype=torch.bfloat16, device=q8.device)
    for r0 in range(0, R, rows):
        w = (q8[r0:r0 + rows].float().reshape(-1, C // 32, 32) * s8[r0:r0 + rows].float()[:, :, None])
        sc = (w.abs().amax(2) / 7).clamp_min(1e-30)
        sb = sc.to(torch.bfloat16)
        sb = torch.where(sb.float() < sc, torch.nextafter(sb, torch.full_like(sb, float("inf"))), sb)
        code = (torch.round(w / sb.float()[:, :, None]).clamp(-8, 7) + 8).to(torch.uint8).reshape(-1, C)
        q4[r0:r0 + rows] = code[:, 0::2] | (code[:, 1::2] << 4)
        s4[r0:r0 + rows] = sb
    return q4, s4


def _ck(r, what):
    if r:
        raise RuntimeError(what)


class Fused(One):
    """One graph per token, and the trunk in the fused kernels (MQA layers still in PyTorch)."""

    def _f32(self, name):
        c = self.__dict__.setdefault("_f32c", {})
        t = c.get(name)
        if t is None:
            t = c[name] = self.g(name).float().contiguous()
        return t

    def _segdesc(self, name, y, add=None):
        e = self._entry(name)
        if e[0] == "fp8":
            if e[2].dtype != torch.bfloat16 or not e[1].is_contiguous() or not e[2].is_contiguous():
                e = (e[0], e[1].contiguous(), e[2].to(torch.bfloat16).contiguous()); self.W[name] = e
            w, s, rows, typ = e[1].data_ptr(), e[2].data_ptr(), e[1].shape[0], 0
        elif e[0] == "fp4":
            w, s, rows, typ = e[1].data_ptr(), e[2].data_ptr(), e[1].shape[0], int(e[3][0, 4].item()) >> 32
        elif name.endswith(".gate.weight") and "wo_gate" not in name and os.environ.get("NANO_GATE16", "1") != "0":
            # the router gate is bf16 in the checkpoint: kept so, half the bytes of float32 and the same values
            k = ("bf16", name)
            if k not in self.W:
                self.W[k] = self._f32(name).to(torch.bfloat16).contiguous()
            t = self.W[k]
            w, s, rows, typ = t.data_ptr(), 0, t.shape[0], 4
        else:
            t = self._f32(name)
            w, s, rows, typ = t.data_ptr(), 0, t.shape[0], 1
        assert y.numel() >= rows
        return [w, s, y.data_ptr(), 0 if add is None else add.data_ptr(), rows | (typ << 32)], rows

    def _alloc(self):
        super()._alloc()
        self._tails = {}
        for i, kind, jj, fk in self.m.blocks:
            if kind != "M":
                continue
            a = f"layers.{i}.attention."
            T = torch.zeros(3, 16896, device=self.dev)      # the q|k|v conv tails as one buffer; sT holds views into it
            self.sT[i] = {"q": T[:, :3072], "k": T[:, 3072:12288], "v": T[:, 12288:]}
            self._tails[i] = T
            self._tails[("w", i)] = torch.cat([self._f32(a + f"{n}_conv1d.weight") for n in ("q", "k", "v")]).contiguous()
        self._moe_order()
        self._setup()

    def _setup(self):
        m, dev, C = self.m, self.dev, 3072
        Z = lambda n: torch.zeros(n, device=dev)
        b = self.fb = {}
        b["S"] = Z(m.ns * C)
        for n in ("h", "sc", "f", "y", "u", "sh", "ro"):
            b[n] = Z(C)
        b["hsh"] = Z(4096); b["h1"] = Z(12288)
        b["z"] = Z(3072 + 9216 + 4608 + 1536 + 24 + 72); b["cq"] = Z(16896)
        b["g"] = Z(24); b["beta"] = Z(72); b["out"] = Z(1536); b["o"] = Z(1536)
        b["logit"] = Z(512); b["nlogit"] = Z(512); b["lat"] = Z(768)
        self.pred_wide = os.environ.get("NANO_PRED2X", "0") != "0"   # pred2 slots: the next layer's 11th..20th instead
        self.pack_len = 4 * m.topk + 768          # ids | wts | lat | pred (next MoE) | pred2 (the one after)
        b["pack"] = Z(self.pack_len); b["n2logit"] = Z(512)
        b["ids64"] = torch.zeros(m.topk, dtype=torch.int64, device=dev); b["og"] = Z(768)
        if not hasattr(self, "gx"):
            self.gx = {}
        V = self.p["vocab_size"]
        b["logits"] = Z(V)
        # MQA decode work (nano_mq_decode): indexer scores, kept positions, chunk partials, output
        b["mq_score"] = Z(self.max_pos); b["mq_idx"] = torch.zeros(2048, dtype=torch.int32, device=dev)
        b["mq_cnt"] = torch.zeros(1, dtype=torch.int32, device=dev); b["mq_part"] = Z(32 * (32 + 4096)); b["mq_o"] = Z(4096)
        segs, self.calls = [], {}

        self.e2 = set()                       # calls whose segments are all e2m1: the streaming kernel (k_gemv_e2)
        use_e2 = os.environ.get("NANO_E2", "1") != "0"

        # measured in one process (bench_ab.py): k_gemv_e2 only ties k_gemv_multi on mix and loses elsewhere (route
        # 57 vs 34 us, sh1 60 vs 50, wo 27 vs 21, the act calls sh2 / f2 by 2-7x): only mix on it
        e2x = set(os.environ.get("NANO_E2X", "sh2,f2,route,sh1,wo,f1,up").split(","))

        def call(key, items):
            off = len(segs); rows = 0; tys = []
            for name, y, add in items:
                d, r = self._segdesc(name, y, add); segs.append(d); rows += r; tys.append(d[4] >> 32)
            self.calls[key] = (off, len(items), rows)
            if key[0] in e2x:
                pass
            elif use_e2 and all(t in (3, 5) for t in tys):
                self.e2.add(key)
            elif use_e2 and all(t in (1, 3, 4, 5) for t in tys) and key[0] in ("mix", "route"):   # float32 rows: no act, no norm
                self.e2.add(key)
        z = b["z"]
        for i, kind, jj, fk in m.blocks:
            a = f"layers.{i}.attention."
            if kind == "M":
                call(("mix", i), [(a + "wq.weight", z[0:], None), (a + "wk.weight", z[3072:], None), (a + "wv.weight", z[12288:], None),
                                  (a + "wo_gate.weight", z[16896:], None), (a + "w_decay.weight", z[18432:], None),
                                  (a + "w_beta.weight", z[18456:], None)])
                call(("wo", i), [(a + "wo.weight", b["y"], None)])
            j = i if fk == "E" else jj
            if j is None:
                continue
            p = f"layers.{j}."
            if fk == "E":
                nxt = self.next_moe.get(j)
                items = [(p + "gate.weight", b["logit"], None), (p + "routed_expert_down_proj.weight", b["lat"], None)]
                if nxt is not None:      # the next layer's routing guess (read-ahead only): an e2m1 copy of its gate
                    items.append((self._pred_gate(nxt), b["nlogit"], None))
                    n2 = self.next_moe.get(nxt)
                    if n2 is not None and not self.pred_wide and os.environ.get("NANO_PRED2", "0") != "0":   # only read-ahead mode 2 reads it
                        items.append((f"layers.{n2}.gate.weight", b["n2logit"], None))
                call(("route", j), items)
                call(("sh1", j), [(p + "shared_experts.w1.weight", b["hsh"], None)])
                call(("sh2", j), [(p + "shared_experts.w2.weight", b["sh"], None)])
                call(("up", j), [(p + "routed_expert_up_proj.weight", b["u"], b["sh"])])
            else:
                call(("f1", j), [(p + "ffn.ffn.w1.weight", b["h1"], None)])
                call(("f2", j), [(p + "ffn.ffn.w2.weight", b["u"], None)])
        self.head2 = os.environ.get("NANO_HEAD2", "1") != "0" or getattr(self, "_hmap", None) is not None
        if not self.head2:
            call(("head",), [("output.weight", b["logits"], None)])
        if self.head2:
            self._head_split()
        self.segbuf = torch.tensor(segs, dtype=torch.int64, device=dev)
        # residual stream mixing weights
        self.rw, self.ww = {}, {}
        for pfx in {k for k in self.w.map if k.endswith(".read_logit")}:
            self.rw[pfx[:-len(".read_logit")]] = torch.sigmoid(self._f32(pfx)).contiguous()
        for pfx in {k for k in self.w.map if k.endswith(".write_logit")}:
            base = pfx[:-len(".write_logit")]
            wr = (2 * torch.sigmoid(self._f32(pfx))).contiguous()
            ret = (1 - m.max_forget * torch.sigmoid(-self._f32(base + ".discount.retention_logit"))).contiguous()
            self.ww[base] = (wr, ret)

    def _head_split(self):
        """Two-stage head: a 4-bit screen of every row, exact FP8 rows near the top (then in host memory)."""
        if getattr(self, "h4", None) is None:
            e = self._entry("output.weight")
            self.h4 = head4(e[1], e[2])
            self.h_state = torch.zeros(4, dtype=torch.int32, device=self.dev)
            self.h_maxc = 4096
            self.h_cand = torch.zeros(self.h_maxc, dtype=torch.int32, device=self.dev)
            self.h_margin = float(os.environ.get("NANO_HEAD_MARGIN", "8"))
        self._head_to_host()

    def _io_setup(self, ram_gb):
        got = super()._io_setup(ram_gb)
        self._prior_setup()
        return got

    def _prior_setup(self, w=None):
        """Route prior (NANO_PRIOR, a bias added to the router's selection score, 0.08 by default; 0 = off. Heldout with the rank-7 skip: 1.0762 -> 1.0732 bits per byte, reads per token on new text ~25 -> ~14): the decode's router biases
        go to mapped host memory, where csrc/nano_io.c adds w to the experts in the RAM cache as they come and go; the
        experts in VRAM have it always. Only which experts are chosen changes, not their weights. Before the graphs
        are captured: they read the biases through these pointers."""
        w = float(os.environ.get("NANO_PRIOR", "0.08")) if w is None else w
        L_ = self.lib
        L_.nano_io_prior.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
        if getattr(self, "_rb", None) is None:
            NLx, NE = 128, 512
            h, d = mapped(NLx * NE * 4)
            self._rb = (np.ctypeslib.as_array((ctypes.c_float * (NLx * NE)).from_address(h)).reshape(NLx, NE), d)
            self._rb0 = np.zeros((NLx, NE), np.float32)
            for L in sorted({L for L, _ in self.tab}):
                self._rb0[L] = self.g(f"layers.{L}.router_biases").float().cpu().numpy()
            self._rb0_base = self._rb0.copy()
        self._rb0[:] = self._rb0_base
        for L, es in self.gpu_set.items():
            self._rb0[L, list(es)] += w
        self._rb[0][:] = self._rb0
        self.prior_w = w
        L_.nano_io_prior(self._rb[0].ctypes.data, self._rb0.ctypes.data, w)

    def _rbias(self, L):
        """Device pointer of layer L's router biases for the decode graph: the mapped ones of the route prior."""
        rb = getattr(self, "_rb", None)
        if rb is None:
            return self._f32(f"layers.{L}.router_biases").data_ptr()
        return rb[1] + L * 512 * 4

    def prepare(self, gpu_experts=0, ram_gb=17.0):
        if os.environ.get("NANO_HEAD2", "1") != "0" and os.environ.get("NANO_HEADMAP", "1") != "0":
            self.head_fp8 = True
            self._entry("output.weight")
            self._head_split()             # before the experts take the VRAM
        r = super().prepare(gpu_experts, ram_gb)
        # decode: a routed expert of weight rank >= NANO_SKIPR (7; 64 = never) that is neither in VRAM nor in the RAM
        # cache is left out instead of read from the SSD (the routed sum goes through an RMSNorm, so the others keep
        # its scale). Fresh text: ~35 -> ~25 SSD reads per token; heldout bits per byte 1.0709 -> 1.0762 (rank 8: 1.0697)
        self.lib.nano_set_skip(int(os.environ.get("NANO_SKIPR", "7")))
        self.lib.nano_set_skip_miss(1)
        return r

    def _head_to_host(self):
        """The exact FP8 head (805 MB) into mapped host memory: the decode reads from it only the candidate rows of the
        4-bit screen (a few hundred KB over PCIe), and the VRAM goes to experts. NANO_HEADMAP=0: it stays in VRAM."""
        if os.environ.get("NANO_HEADMAP", "1") == "0" or getattr(self, "_hmap", None) is not None:
            return
        e = self._entry("output.weight")
        q8 = e[1]
        n = q8.numel()
        h, d = mapped(n)
        host = torch.frombuffer((ctypes.c_uint8 * n).from_address(h), dtype=torch.uint8).view(q8.shape)
        host.copy_(q8.view(torch.uint8).cpu())
        self._hmap = (host, d, e[2])
        self.W["output.weight"] = ("fp8host", host, e[2])                # the VRAM copy is dropped with this entry
        del e, q8
        torch.cuda.empty_cache()

    def _head_ptr(self):
        return self._hmap[1] if getattr(self, "_hmap", None) is not None else self._entry("output.weight")[1].data_ptr()

    def mm(self, x, name):
        if name != "output.weight" or getattr(self, "_hmap", None) is None:
            return super().mm(x, name)
        host, d, s8 = self._hmap
        R, C = host.shape
        if x.shape[0] == 1:                    # as the decode: 4-bit screen, exact rows near the top from host memory
            xc = x.float().reshape(-1).contiguous()
            y = torch.empty(R, device=self.dev)
            _ck(_G.nano_head2(xc.data_ptr(), self.h4[0].data_ptr(), self.h4[1].data_ptr(), d, s8.data_ptr(), y.data_ptr(), R, C,
                              self.h_margin, self.h_state.data_ptr(), self.h_cand.data_ptr(), self.h_maxc,
                              torch.cuda.current_stream().cuda_stream), "head2")
            return y.view(1, -1)
        out = torch.empty(x.shape[0], R, device=self.dev)      # every position (evaluation): the head in slices
        xb = x.to(torch.bfloat16)
        for r0 in range(0, R, 32768):
            q = host[r0:r0 + 32768].to(self.dev, non_blocking=True).view(torch.float8_e4m3fn)
            W = (q.to(torch.bfloat16).reshape(q.shape[0], -1, 32) * s8[r0:r0 + 32768].to(torch.bfloat16)[:, :, None]).reshape(q.shape)
            out[:, r0:r0 + 32768] = (xb @ W.T).float()
        return out

    def mqa1(self, x, L):
        """One decoded position of an MQA layer: the projections, then nano_mq_decode (caches written at pos_t,
        indexer selection and attention over positions 0..pos only), then wo. NANO_MQK=0: the PyTorch path."""
        if os.environ.get("NANO_MQK", "1") == "0":
            return super().mqa1(x, L)
        a = f"layers.{L}.attention."
        b = self.fb
        q = self.mm(x, a + "wq.weight").reshape(-1).contiguous()
        k = self.mm(x, a + "wk.weight").reshape(-1).contiguous()
        v = self.mm(x, a + "wv.weight").reshape(-1).contiguous()
        ik = self.layernorm(self.mm(x, a + "indexer.wk.weight"), a + "indexer.k_norm").reshape(-1).contiguous()
        iq = self.mm(self.layernorm(x, a + "indexer.q_input_norm"), a + "indexer.wq_b.weight").reshape(-1).contiguous()
        iw = ((x @ self.g(a + "indexer.weights_proj.weight").T) * (self.ixD ** -0.5 * self.ixH ** -0.5)).reshape(-1).contiguous()
        _ck(_G.nano_mq_decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), ik.data_ptr(), iq.data_ptr(), iw.data_ptr(),
                              self.sK[L].data_ptr(), self.sV[L].data_ptr(), self.sI[L].data_ptr(), self.pos_t.data_ptr(),
                              b["mq_score"].data_ptr(), b["mq_idx"].data_ptr(), b["mq_cnt"].data_ptr(), b["mq_part"].data_ptr(),
                              b["mq_o"].data_ptr(), self._st()), "mq_decode")
        return self.mm(b["mq_o"].view(1, -1), a + "wo.weight")

    def _pred_gate(self, L):
        """The name of a 4-bit copy of layer L's router gate (NANO_PREDQ=0: the float32 gate itself). It only chooses
        which experts are read ahead from the disk, so its 0.9 MB replace 6.3 MB read per MoE layer before the post."""
        name = f"layers.{L}.gate.weight"
        if os.environ.get("NANO_PREDQ", "1") == "0":
            return name
        pn = f"layers.{L}.gate_pred.weight"
        if pn not in self.W:
            t = self.w.f32(name).to(self.dev)
            q, sc = NF._q4_as_fp8(t.reshape(t.shape[0], -1, 32), None, 32)
            self.W[pn] = NF._fp4_entry(q.reshape(t.shape), sc, pn)
        return pn

    def _gemv(self, key, x, C, act=0, nw=None):
        off, n, rows = self.calls[key]
        if key in self.e2:
            r = _G.nano_gemv_e2(x.data_ptr(), C, self.segbuf.data_ptr() + off * 40, n, rows, act, float(self.m.clamp),
                                0 if nw is None else nw.data_ptr(), float(self.m.eps), self._st())
            if r == 0:
                return
            _ck(r != -1, f"gemv_e2 {key}")
        _ck(_G.nano_gemv_multi(x.data_ptr(), C, self.segbuf.data_ptr() + off * 40, n, rows, act, float(self.m.clamp),
                               0 if nw is None else nw.data_ptr(), float(self.m.eps), self._st()), f"gemv {key}")

    def _st(self):
        return torch.cuda.current_stream().cuda_stream

    def _rd(self, prefix, normw, out):
        S = self.fb["S"]
        _ck(_G.nano_read_norm(S.data_ptr(), self.rw[prefix].data_ptr(), self.m.ns, self._f32(normw).data_ptr(), float(self.m.eps),
                              out.data_ptr(), 3072, self._st()), "read_norm")
        Q = self.abl("read", prefix, out)
        if Q is not None:
            out.sub_((out @ Q.T) @ Q)
        return out

    def _wr(self, prefix, U):
        wr, ret = self.ww[prefix]
        S = self.fb["S"]
        Q = self.abl("write", prefix, U)        # directional ablation (R.ABLATE_*), captured into the graph
        if Q is not None:
            U.sub_((U @ Q.T) @ Q)
        _ck(_G.nano_write(S.data_ptr(), U.data_ptr(), wr.data_ptr(), ret.data_ptr(), self.m.ns, 3072, self._st()), "write")
        Q = self.abl("state", prefix, S)
        if Q is not None:
            S.sub_((Q @ S) @ Q)

    def _gdp(self, i):
        m, b, a = self.m, self.fb, f"layers.{i}.attention."
        self._gemv(("mix", i), b["h"], 3072)
        T = self._tails[i]
        st = self._st(); z, cq = b["z"], b["cq"]
        _ck(_G.nano_gdp_conv(z.data_ptr(), T.data_ptr(), self._tails[("w", i)].data_ptr(), cq.data_ptr(), 16896, st), "conv")
        _ck(_G.nano_gdp_norm(cq.data_ptr(), cq[3072:].data_ptr(), 24, 72, z[18432:].data_ptr(), z[18456:].data_ptr(),
                             self._f32(a + "decay.A_log").data_ptr(), self._f32(a + "decay.dt_bias").data_ptr(),
                             b["g"].data_ptr(), b["beta"].data_ptr(), 24, 72, st), "norm")
        _ck(_G.nano_gdp_scan(self.sS[i].data_ptr(), cq.data_ptr(), cq[3072:].data_ptr(), cq[12288:].data_ptr(), b["g"].data_ptr(),
                             b["beta"].data_ptr(), b["out"].data_ptr(), 1, 24, 3, st), "scan")
        _ck(_G.nano_gdp_out(b["out"].data_ptr(), z[16896:].data_ptr(), self._f32(a + "o_norm.weight").data_ptr(), float(m.eps),
                            b["o"].data_ptr(), 24, 64, st), "out")
        self._gemv(("wo", i), b["o"], 1536)
        return b["y"]

    def feed(self, ids, chunk=None):
        """A prefill that needs more VRAM than is free: the experts kept in VRAM go back to the CPU path for its
        duration (released, then read again and the graph captured again, ~1 s), so the activations fit."""
        per = getattr(self, "gx_per", 0)
        if (per and getattr(self, "io_ent", None) and getattr(self, "gx_now", per) < per
                and self.pos + len(ids) < 1024 and self.pos < getattr(self, "_gx_try", 1 << 30)):
            # fewer experts in VRAM since a long context: a short one (a new conversation) has room for them again
            self._gx_try = self.pos
            self._gx_off()
            self._gx_on(per)
            if self.gx_now == per:
                self._gx_try = 1 << 30
        if per and self.gx and getattr(self, "io_ent", None):
            c = min(len(ids), chunk or int(os.environ.get("NANO_PCHUNK", "400")))
            free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if free < 3.6e6 * c + 3e8:
                self._gx_off()
                try:
                    return super().feed(ids, chunk)
                finally:
                    self._gx_on(per)
        return super().feed(ids, chunk)

    def _gx_off(self):
        for L, es in self.gpu_set.items():
            for e in es:
                fi, a0 = self.io_ent[(L, e)]
                self.lib.nano_io_set(L, e, 0, fi, a0)
        self.gx, self.gpu_set, self.gslot, self.gh = {}, {}, {}, None
        self._drop_graphs()
        torch.cuda.empty_cache()

    def _gx_on(self, per):
        torch.cuda.empty_cache()                # the prefill's activations, before the experts come back
        # only as many as leave ~0.5 GB free: a longer context holds more VRAM (attention caches), and a GPU that
        # runs out falls back to system memory, several times slower than computing those experts on the CPU
        nmoe = len([1 for _, _, _, fk in self.m.blocks if fk == "E"])
        fit = int((torch.cuda.mem_get_info()[0] - 0.5 * 2**30) / (nmoe * 3342336))
        per = max(0, min(per, fit))
        self.gx_now = per
        if per == 0:
            self._drop_graphs()
            return
        self.load_gpu_experts(per)
        for L, es in self.gpu_set.items():
            for e in es:
                fi, a0 = self.io_ent[(L, e)]
                self.lib.nano_io_set(L, e, 1, fi, a0)
        self._drop_graphs()                     # captured again at the next step, with the new expert tensors

    def _drop_graphs(self):
        if self.static_live:
            self._from_static()
            self.static_live = False
        if getattr(self, "_lq", None) is not None:  # the replay thread holds the old graph: let it go
            self._lq.put(False); self._lq = None
        self.graphs = None
        self._gen_keep = None                   # tensors of the old graph's memory pool, so that the pool can be freed
        if hasattr(self, "logits_static"):
            self.logits_static = None
        self.logits_dev = None
        self.pack_dev = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _route_post(self, j):
        m, b, k = self.m, self.fb, self.m.topk
        p = f"layers.{j}."
        nxt = self.next_moe.get(j)
        n2 = self.next_moe.get(nxt) if nxt is not None else None
        self._gemv(("route", j), b["sc"], 3072)
        _ck(_G.nano_router(b["logit"].data_ptr(), self._rbias(j),
                           b["nlogit"].data_ptr() if nxt is not None else 0,
                           self._rbias(nxt) if nxt is not None else 0,
                           b["lat"].data_ptr(), k, float(m.rscale), b["pack"].data_ptr(),
                           b["ids64"].data_ptr() if j in self.gx else 0,
                           b["n2logit"].data_ptr() if n2 is not None and not self.pred_wide else 0,
                           self._rbias(n2) if n2 is not None and not self.pred_wide else b["pack"].data_ptr(),
                           2 * k if self.pred_wide else k, self._st()), "router")
        self.pack_dev = b["pack"].view(1, -1)
        yield ("post", j)

    def _program(self):
        m, b = self.m, self.fb
        k = m.topk
        _ck(_G.nano_fill_streams(b["S"].data_ptr(), self.x_in.data_ptr(), m.ns, 3072, self._st()), "fill")
        early = os.environ.get("NANO_EARLY", "1") != "0"
        for i, kind, jj, fk in m.blocks:
            j = i if fk == "E" else jj
            p = f"layers.{j}." if j is not None else None
            if fk == "E":
                self._rd(f"layers.{j}.shortcut_moe_reader", f"layers.{j}.shortcut_moe_pre_norm.weight", b["sc"])
                if early:       # the routed experts read only the shortcut: the CPU runs them during this block's mixer
                    yield from self._route_post(j)
            self._rd(f"layers.{i}.attention_connection.reader", f"layers.{i}.attention_norm.weight", b["h"])
            y = self._gdp(i) if kind == "M" else self.mqa1(b["h"].view(1, -1), i).reshape(-1).contiguous()
            self._wr(f"layers.{i}.attention_connection.writer", y)
            if j is None:
                continue
            self._rd(f"layers.{j}.ffn_connection.reader", f"layers.{j}.ffn_norm.weight", b["f"])
            if fk == "E":
                if not early:
                    yield from self._route_post(j)
                self._gemv(("sh1", j), b["f"], 3072)            # the shared expert while the CPU runs the routed ones
                self._gemv(("sh2", j), b["hsh"], 4096, act=1)
                gx = self.gx.get(j)
                if gx is not None:                              # the routed experts that live in VRAM, meanwhile
                    _ck(_G.nano_moe_gpu(b["ids64"].data_ptr(), b["pack"][k:].data_ptr(), gx[4].data_ptr(), k,
                                        gx[0].data_ptr(), gx[1].data_ptr(), gx[2].data_ptr(), gx[3].data_ptr(),
                                        b["pack"][2 * k:].data_ptr(), self.gh.data_ptr(), b["og"].data_ptr(),
                                        float(m.clamp), self._st()), "moe_gpu")
                yield ("wait", j)
                if gx is not None:
                    self.acc_in.view(-1).add_(b["og"])
                self._gemv(("up", j), self.acc_in.view(-1), 768, nw=self._f32(p + "routed_expert_norm.weight"))
            else:
                self._gemv(("f1", j), b["f"], 3072)
                self._gemv(("f2", j), b["h1"], 12288, act=1)
            self._wr(f"layers.{j}.ffn_connection.writer", b["u"])
        self._rd("wide_residual_readout", "norm.weight", b["ro"])
        if self.head2:
            e = self._entry("output.weight")
            _ck(_G.nano_head2(b["ro"].data_ptr(), self.h4[0].data_ptr(), self.h4[1].data_ptr(), self._head_ptr(), e[2].data_ptr(),
                              b["logits"].data_ptr(), e[1].shape[0], 3072, self.h_margin, self.h_state.data_ptr(),
                              self.h_cand.data_ptr(), self.h_maxc, self._st()), "head2")
        else:
            self._gemv(("head",), b["ro"], 3072)
        self.logits_dev = b["logits"].view(1, -1)
        yield None
