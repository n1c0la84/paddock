"""Nano decode with CUDA graphs: the single-token trunk between two MoE layers is one graph, replayed with one launch.
The GDP states and the MQA caches live in static buffers updated in place; the routed experts stay on the CPU
(nano_fast.Fast) between two graphs. Prefill (more than one token) keeps the eager path of nano_fast."""
import math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import nano_ref as R, nano_fast as NF, fp8gemv

HERE = os.path.dirname(os.path.abspath(__file__))


class Graphed(NF.Fast):
    def __init__(self, *a, max_pos=4096, **k):
        k.setdefault("max_tokens", 1024)
        k.setdefault("pd", None)                       # paged experts (csrc/nano_io.c), no converted files
        self.mexp = k.pop("mexp", None)                # folder of experts_m.bin (convert_m.py), else the official files
        super().__init__(*a, **k)
        self.max_pos = max_pos
        self.graphs = None
        self.static_live = False        # True while the states are in the static buffers (decode)
        self.pending = {}               # (L, e) -> future of a lookahead read
        self.n_pre = 0
        self.trace = None               # list: (layer, expert ids) of every decoded token
        self.lookahead = 0              # how many of the next MoE's predicted experts to read ahead

    def mm(self, x, name):
        """One row against an FP8 matrix: the GEMV kernel reading FP8 directly (no bf16 copy of the matrix)."""
        if x.shape[0] == 1:
            e = self._entry(name)
            if e[0] == "fp8":
                if e[2].dtype != torch.bfloat16 or not e[1].is_contiguous() or not e[2].is_contiguous():
                    e = (e[0], e[1].contiguous(), e[2].to(torch.bfloat16).contiguous())
                    self.W[name] = e
                return fp8gemv.gemv(x, e[1], e[2])
            if e[0] == "fp4":
                xc = x.float().contiguous()
                fp8gemv._L.nano_gemv_multi(xc.data_ptr(), xc.shape[1], e[3].data_ptr(), 1, e[1].shape[0], 0, 1.0, None, 1e-6,
                                           torch.cuda.current_stream().cuda_stream)
                return e[4].view(1, -1)
        return super().mm(x, name)

    def _mass(self, stats="calib_stats_big.json"):
        import json, collections
        mass = collections.defaultdict(lambda: np.zeros(512))
        for k2, v in json.load(open(os.path.join(HERE, stats)))["mass"].items():
            L, e = map(int, k2.split(":")); mass[L][e] = v
        return mass

    def _expert_bytes(self, L, e):
        """The 4 tensors of one expert, contiguous in the safetensors file: one plain read."""
        fn, a0 = self.w.map[f"layers.{L}.experts.{e}.w1.weight"][:2]
        fh = getattr(self._tl, fn, None)
        if fh is None:
            fh = open(os.path.join(self.dir, fn), "rb", buffering=0); setattr(self._tl, fn, fh)
        buf = bytearray(3342336); fh.seek(a0); fh.readinto(buf)
        return np.frombuffer(buf, np.uint8)

    def load_gpu_experts(self, per):
        """The per most used experts of every MoE layer (routing mass on the calibration text) in VRAM, computed by
        the CUDA graph; 0 keeps the VRAM free."""
        self.gx = {}
        if per <= 0:
            return 0
        mass = self._mass()
        o = np.cumsum([0, 1572864, 98304, 1572864, 98304])
        for L in sorted({L for L, _ in self.tab}):
            es = [int(e) for e in np.argsort(-mass[L])[:per]]
            parts = [[], [], [], []]
            for e in es:
                arr = self._expert_bytes(L, e)
                for i in range(4):
                    parts[i].append(arr[o[i]:o[i + 1]])
            slot = torch.full((512,), -1, dtype=torch.int32)
            for i, e in enumerate(es):
                slot[e] = i
            self.gx[L] = [torch.from_numpy(np.stack(p)).to(self.dev) for p in parts] + [slot.to(self.dev)]
            self.gpu_set[L] = set(es)
            self.gslot[L] = {e: i for i, e in enumerate(es)}
        self.gh = torch.empty(self.m.topk, 4096, device=self.dev)
        return per

    def fit_ram(self, budget_gb, stats=("calib_stats_big.json",)):
        """Sends the least used RAM-tier experts (routing mass on the calibration texts) to the SSD tier until the
        RAM tier fits in budget_gb: the SSD tier reads the released MXFP4 bytes, so quality can only improve."""
        import json, collections
        mass = collections.Counter()
        for fn in stats:
            if os.path.exists(fn):
                d = json.load(open(fn))["mass"]; tot = sum(d.values())
                for k2, v in d.items():
                    L, e = map(int, k2.split(":")); mass[(L, e)] += v / tot
        ram = [(mass[k2], k2) for k2, v in self.views.items() if k2[1] not in self.gpu_set.get(k2[0], ())]
        size = {k2: sum(len(x) for x in self.views[k2]) for _, k2 in ram}
        total = sum(size.values())
        dropped = 0
        for m_, k2 in sorted(ram):
            if total <= budget_gb * 2**30:
                break
            total -= size[k2]; dropped += 1
            self.tab[k2] = None
            del self.views[k2]
        return dropped, total / 2**30

    def _io_setup(self, ram_gb):
        """The paged expert cache of csrc/nano_io.c: ram_gb of slots, filled with the experts the calibration text
        routes to most; the experts in VRAM are skipped."""
        import ctypes
        L_ = self.lib
        L_.nano_io_layout.argtypes = [ctypes.c_int, ctypes.c_int]
        path_type = ctypes.c_wchar_p if os.name == "nt" else ctypes.c_char_p
        L_.nano_io_init.argtypes = [ctypes.POINTER(path_type), ctypes.c_int, ctypes.c_int]
        L_.nano_io_set.argtypes = [ctypes.c_int] * 4 + [ctypes.c_int64]
        L_.nano_io_fill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L_.nano_io_where.argtypes = [ctypes.c_int, ctypes.c_int]
        L_.nano_io_where.restype = ctypes.c_void_p
        L_.nano_io_stats.argtypes = [ctypes.c_void_p]
        L_.nano_layer.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float]
        L_.nano_layer_multi.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4 + [ctypes.c_float]
        mx = getattr(self, "mexp", None)       # experts_m.bin (convert_m.py): w1 MXFP4, w2 q2k
        if mx:
            import json
            meta = json.load(open(os.path.join(mx, "experts_m.json")))
            self.exp_bytes, self.exp_fmt = meta["exp_bytes"], meta.get("fmt", 2)
            fns = [os.path.join(mx, meta.get("file", "experts_m.bin"))]
        else:
            self.exp_bytes, self.exp_fmt = 3342336, 0
            fns = [os.path.join(self.dir, f) for f in sorted({v[0] for v in self.w.map.values()})]
        L_.nano_io_layout(self.exp_bytes, self.exp_fmt)
        self.io_fns = fns
        arr = (path_type * len(fns))(*(fns if os.name == "nt" else map(os.fsencode, fns)))
        self.io_ent = {}
        n = int(ram_gb * 2**30 / (self.exp_bytes + 8192))
        if L_.nano_io_init(arr, len(fns), n):
            raise OSError("nano_io_init")
        self.io_slots = L_.nano_io_slots()
        for (L, e) in self.tab:
            if mx:
                fi, a0 = 0, (meta["layers"].index(L) * 512 + e) * self.exp_bytes
            else:
                fn, a0 = self.w.map[f"layers.{L}.experts.{e}.w1.weight"][:2]
                fi = fns.index(os.path.join(self.dir, fn))
            L_.nano_io_set(L, e, 1 if e in self.gpu_set.get(L, ()) else 0, fi, a0)
            self.io_ent[(L, e)] = (fi, a0)
        mass = self._mass()
        tot = {L: v.sum() for L, v in mass.items()}
        rank = sorted(((mass[L][e] / tot[L], L, e) for (L, e) in self.tab if e not in self.gpu_set.get(L, ())), reverse=True)
        Ls = np.array([L for _, L, _ in rank], np.int32); es = np.array([e for _, _, e in rank], np.int32)
        got = L_.nano_io_fill(Ls.ctypes.data, es.ctypes.data, min(len(rank), self.io_slots), 32)
        if got < 0:
            raise OSError("nano_io_fill")
        self.io_out = np.zeros(768, np.float32)
        self.io = True
        return got

    def io_stats(self):
        import ctypes
        x = np.zeros(5, np.int64); self.lib.nano_io_stats(x.ctypes.data)
        return x                                       # reads issued, ready hits, hits on reads in flight

    # ------------------------------------------------------------ static state <-> eager state
    def _kv_alloc(self):
        """The attention caches, once: in bf16 (the release runs them in FP8), written by the prefill and the decode
        alike, kept across graph captures."""
        if getattr(self, "sK", None) and next(iter(self.sK.values())).shape[0] == self.max_pos:
            return
        self.sK, self.sV, self.sI = {}, {}, {}
        hd = self.p["head_dim"]
        for i, kind, jj, fk in self.m.blocks:
            if kind != "M":
                self.sK[i] = torch.zeros(self.max_pos, hd, dtype=torch.bfloat16, device=self.dev)
                self.sV[i] = torch.zeros(self.max_pos, hd, dtype=torch.bfloat16, device=self.dev)
                self.sI[i] = torch.zeros(self.max_pos, self.ixD, dtype=torch.bfloat16, device=self.dev)

    def _alloc(self):
        m, dev = self.m, self.dev
        self.sS, self.sT = {}, {}
        self._kv_alloc()
        for i, kind, jj, fk in m.blocks:
            a = f"layers.{i}.attention."
            if kind == "M":
                self.sS[i] = torch.zeros(m.gH, m.gV, m.gK, device=dev)
                self.sT[i] = {n: torch.zeros(m.gC - 1, self.g(a + f"{n}_conv1d.weight").shape[0], device=dev) for n in ("q", "k", "v")}
        self.x_in = torch.zeros(1, self._emb[2] // 2, device=dev)
        self.pos_t = torch.zeros((), dtype=torch.long, device=dev)
        self.acc_in = torch.zeros(1, 768, device=dev)
        self.pack_host = torch.zeros(1, 3 * m.topk + 768, pin_memory=True)

    def _to_static(self):
        for i in self.sS:
            st = self.gdp_state.get(i)
            if st is None:
                self.sS[i].zero_(); [t.zero_() for t in self.sT[i].values()]
            else:
                self.sS[i].copy_(st[0])
                for n, t in self.sT[i].items():
                    if n in st[1]:
                        t.copy_(st[1][n])
                    else:
                        t.zero_()
        self.static_live = True

    def _from_static(self):
        for i in self.sS:
            self.gdp_state[i] = (self.sS[i].clone(), {n: t.clone() for n, t in self.sT[i].items()})
        self.static_live = False

    def reset(self):
        super().reset()
        self.static_live = False

    def prepare(self, gpu_experts=0, ram_gb=17.0):
        """Trunk on the GPU (a short prefill), gpu_experts of the most used experts per layer in VRAM, the paged
        cache of the others filled from the disk, the CUDA graphs. Returns a description."""
        t0 = time.time()
        self.head_fp8 = True
        self.feed([1, 1784])
        self.reset()
        torch.cuda.empty_cache()           # the trunk's conversion leaves GBs reserved and unused: back to the driver
        per = self.load_gpu_experts(gpu_experts)
        self.gx_per = per
        t1 = time.time()
        got = self._io_setup(ram_gb)
        t2 = time.time()
        self.step([1044])                              # captures the graphs
        self.reset()
        return (f"pronto in {time.time() - t0:.0f} s: {per} expert per strato in VRAM, {got} in RAM "
                f"({got * self.exp_bytes / 2**30:.1f} GB, letti in {t2 - t1:.0f} s), VRAM libera {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB")

    def snapshot(self):
        """A copy of the sequence state (GDP states, attention caches up to the position, position), to come back to
        with restore(). The attention caches go to the CPU's RAM: at 32k positions they are ~0.34 GB."""
        if self.static_live:
            self._from_static()
        P = self.pos
        self._kv_alloc()
        return (P, {i: (S.clone(), {n: t.clone() for n, t in tl.items()}) for i, (S, tl) in self.gdp_state.items()},
                {i: (self.sK[i][:P].cpu(), self.sV[i][:P].cpu(), self.sI[i][:P].cpu()) for i in self.sK})

    def restore(self, snap):
        pos, gs, kv = snap
        self.pos = pos
        self.gdp_state = {i: (S.clone(), {n: t.clone() for n, t in tl.items()}) for i, (S, tl) in gs.items()}
        self._kv_alloc()
        for i, (K, V, I) in kv.items():
            self.sK[i][:pos].copy_(K, non_blocking=True); self.sV[i][:pos].copy_(V, non_blocking=True)
            self.sI[i][:pos].copy_(I, non_blocking=True)
        self.static_live = False

    def mqa(self, x, L):
        """Prefill of an MQA layer on the static caches: the T new positions written at self.pos, then attention in
        blocks of QB queries (the scores never exist as [heads, T, P]), the DSA selection above topk_kv positions."""
        a = f"layers.{L}.attention."
        T = x.shape[0]
        P0, P = self.pos, self.pos + T
        if P > self.max_pos:
            raise RuntimeError(f"context over {self.max_pos} positions")
        self._kv_alloc()
        nh, hd = self.p["n_heads"], self.p["head_dim"]
        q = self.mm(x, a + "wq.weight").reshape(T, nh, hd)
        k = self.mm(x, a + "wk.weight")
        v = self.mm(x, a + "wv.weight")
        ik = self.layernorm(self.mm(x, a + "indexer.wk.weight"), a + "indexer.k_norm")
        self.sK[L][P0:P].copy_(k); self.sV[L][P0:P].copy_(v); self.sI[L][P0:P].copy_(ik)
        K, V = self.sK[L][:P].float(), self.sV[L][:P].float()
        sel = P > self.topk_kv
        if sel:
            iq = self.mm(self.layernorm(x, a + "indexer.q_input_norm"), a + "indexer.wq_b.weight").reshape(T, self.ixH, self.ixD)
            iw = (x @ self.g(a + "indexer.weights_proj.weight").T) * (self.ixD ** -0.5 * self.ixH ** -0.5)
            I = self.sI[L][:P].float()
        out = torch.empty(T, nh * hd, device=self.dev)
        QB = int(os.environ.get("NANO_QB", "128"))
        ar = torch.arange(P, device=self.dev)
        for s0 in range(0, T, QB):
            s1 = min(T, s0 + QB)
            allowed = ar[None, :] <= (P0 + torch.arange(s0, s1, device=self.dev))[:, None]          # [qb, P] causal
            if sel:
                score = torch.einsum("th,ths->ts", iw[s0:s1], torch.relu(torch.einsum("thd,sd->ths", iq[s0:s1], I)))
                score = score.masked_fill(~allowed, float("-inf"))
                top = torch.topk(score, self.topk_kv, dim=-1).indices
                allowed = allowed & torch.zeros_like(allowed).scatter_(1, top, True)
            o = F.scaled_dot_product_attention(q[s0:s1].transpose(0, 1)[None], K[None, None], V[None, None],
                                               attn_mask=allowed[None, None], scale=hd ** -0.5, enable_gqa=True)
            out[s0:s1] = o[0].transpose(0, 1).reshape(s1 - s0, nh * hd)
        return self.mm(out, a + "wo.weight")

    # ------------------------------------------------------------ single-token blocks on static buffers
    def gdp1(self, x, L):
        m = self.m
        H, K, V, N = m.gH, m.gK, m.gV, m.gN
        a = f"layers.{L}.attention."
        S, tails = self.sS[L], self.sT[L]
        conv = {}
        for n, wname in (("q", "wq"), ("k", "wk"), ("v", "wv")):
            z = self.mm(x, a + wname + ".weight")                                  # [1, ch]
            full = torch.cat([tails[n], z], 0)                                    # [C, ch]
            w = self.g(a + f"{n}_conv1d.weight")                                  # [ch, C]
            conv[n] = F.silu((full * w.T).sum(0, keepdim=True))
            tails[n].copy_(full[1:])
        gate = self.mm(x, a + "wo_gate.weight")
        dlog = self.mm(x, a + "w_decay.weight")
        beta = torch.sigmoid(self.mm(x, a + "w_beta.weight")).reshape(H, N)
        q = F.normalize(conv["q"].reshape(H, K), dim=-1, eps=1e-6)
        k = F.normalize(conv["k"].reshape(H, N, K), dim=-1, eps=1e-6)
        v = conv["v"].reshape(H, N, V)
        g = -torch.exp(self.g(a + "decay.A_log")) * F.softplus(dlog[0] + self.g(a + "decay.dt_bias"))
        St = S * torch.exp(g)[:, None, None]
        for j in range(N):
            kj = k[:, j]
            r = v[:, j] - torch.einsum("hvk,hk->hv", St, kj)
            St = St + (beta[:, j, None] * r)[:, :, None] * kj[:, None, :]
        S.copy_(St)
        out = (torch.einsum("hvk,hk->hv", St, q) / math.sqrt(K))[None]
        o = out * F.silu(gate.reshape(1, H, V))
        o = R.rmsnorm(o, self.g(a + "o_norm.weight").reshape(H, V), self.m.eps).reshape(1, H * V)
        return self.mm(o, a + "wo.weight")

    def mqa1(self, x, L):
        a = f"layers.{L}.attention."
        nh, hd = self.p["n_heads"], self.p["head_dim"]
        q = self.mm(x, a + "wq.weight").reshape(1, nh, hd)
        k = self.mm(x, a + "wk.weight")
        v = self.mm(x, a + "wv.weight")
        ik = self.layernorm(self.mm(x, a + "indexer.wk.weight"), a + "indexer.k_norm")
        idx = self.pos_t.view(1)
        self.sK[L].index_copy_(0, idx, k.to(torch.bfloat16)); self.sV[L].index_copy_(0, idx, v.to(torch.bfloat16))
        self.sI[L].index_copy_(0, idx, ik.to(torch.bfloat16))
        Kc, Vc, Ic = self.sK[L].float(), self.sV[L].float(), self.sI[L].float()
        allowed = torch.arange(self.max_pos, device=self.dev)[None, :] <= self.pos_t                 # [1, P]
        if self.max_pos > self.topk_kv:
            iq = self.mm(self.layernorm(x, a + "indexer.q_input_norm"), a + "indexer.wq_b.weight").reshape(1, self.ixH, self.ixD)
            iw = (x @ self.g(a + "indexer.weights_proj.weight").T) * (self.ixD ** -0.5 * self.ixH ** -0.5)
            score = torch.einsum("th,ths->ts", iw, torch.relu(torch.einsum("thd,sd->ths", iq, Ic)))
            score = score.masked_fill(~allowed, float("-inf"))
            top = torch.topk(score, self.topk_kv, dim=-1).indices
            sel = torch.zeros_like(allowed)
            sel.scatter_(1, top, True)
            # up to topk_kv positions every allowed one is selected (the -inf ones rank last), as the eager path
            allowed = allowed & (sel | (self.pos_t < self.topk_kv))
        s = torch.einsum("thd,sd->hts", q, Kc) / math.sqrt(hd)
        s = s.masked_fill(~allowed[None], float("-inf"))
        o = torch.einsum("hts,sd->thd", torch.softmax(s, -1), Vc).reshape(1, nh * hd)
        return self.mm(o, a + "wo.weight")

    # ------------------------------------------------------------ the decode program, cut at each MoE
    def _program(self):
        """Generator: runs one token through the trunk; at each MoE it stores the routing in self.pack_dev and yields,
        then reads the routed experts' sum from self.acc_in. Finally it stores the logits in self.logits_dev."""
        S = self.x_in[:, None, :].repeat(1, self.m.ns, 1)
        k = self.m.topk
        for i, kind, jj, fk in self.m.blocks:
            j = i if fk == "E" else jj
            if fk == "E":
                shortcut = self.rn(S, f"layers.{j}.shortcut_moe_reader", f"layers.{j}.shortcut_moe_pre_norm.weight")
            h = self.rn(S, f"layers.{i}.attention_connection.reader", f"layers.{i}.attention_norm.weight")
            y = self.gdp1(h, i) if kind == "M" else self.mqa1(h, i)
            S = self.write(S, y, f"layers.{i}.attention_connection.writer")
            if j is not None:
                f = self.rn(S, f"layers.{j}.ffn_connection.reader", f"layers.{j}.ffn_norm.weight")
                if fk == "E":
                    a = f"layers.{j}."
                    scores = torch.sigmoid(shortcut @ self.g(a + "gate.weight").T)
                    ids = torch.topk(scores + self.g(a + "router_biases"), k, dim=-1).indices
                    wts = scores.gather(1, ids)
                    wts = wts / wts.sum(-1, keepdim=True) * self.m.rscale
                    lat = self.mm(shortcut, a + "routed_expert_down_proj.weight")
                    nxt = self.next_moe.get(j)
                    if nxt is not None:                       # lookahead: the next MoE's router on this state
                        an = f"layers.{nxt}."
                        pred = torch.topk(torch.sigmoid(shortcut @ self.g(an + "gate.weight").T) + self.g(an + "router_biases"), k, dim=-1).indices
                    else:
                        pred = ids
                    self.pack_dev = torch.cat([ids.float(), wts, lat, pred.float()], 1)
                    yield j
                    shared = self.ffn(f, a + "shared_experts.w1.weight", a + "shared_experts.w2.weight")
                    acc = self.acc_in
                    if j in self.gx:
                        gx = self.gx[j]
                        og = torch.empty(1, 768, device=self.dev)
                        fp8gemv.moe_gpu(ids.contiguous(), wts.contiguous(), gx[4], gx[0], gx[1], gx[2], gx[3], lat.contiguous(), self.gh, og, self.m.clamp)
                        acc = acc + og
                    u = self.mm(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight") + shared
                else:
                    u = self.ffn(f, f"layers.{j}.ffn.ffn.w1.weight", f"layers.{j}.ffn.ffn.w2.weight")
                S = self.write(S, u, f"layers.{j}.ffn_connection.writer")
        h = self.norm(self.read(S, "wide_residual_readout"), "norm.weight")
        self.logits_dev = self.mm(h, "output.weight").float()
        yield None

    def _moe_order(self):
        ls = [i for i, kind, jj, fk in self.m.blocks if fk == "E"]
        self.next_moe = {a: b for a, b in zip(ls, ls[1:])}

    def _capture(self):
        # every trunk tensor on the GPU first: a capture cannot upload
        for i, kind, jj, fk in self.m.blocks:
            if kind != "M":
                a = f"layers.{i}.attention."
                for n in ("indexer.q_input_norm.weight", "indexer.q_input_norm.bias", "indexer.wq_b.weight", "indexer.weights_proj.weight"):
                    self.g(a + n)
        self._alloc()
        self._moe_order()
        self._to_static()
        snap = ({i: t.clone() for i, t in self.sS.items()}, {i: {n: t.clone() for n, t in d.items()} for i, d in self.sT.items()})
        pool = torch.cuda.graph_pool_handle()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                     # warm-up run (allocator, cuBLAS handles), not captured
            gen = self._program()
            while next(gen) is not None:
                pass
        torch.cuda.current_stream().wait_stream(s)
        self.graphs, self.packs = [], []
        gen = self._program()
        while True:
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=pool):
                r = next(gen)
            self.graphs.append((gr, r))
            if r is None:
                break
            self.packs.append(self.pack_dev)
        self.logits_static = self.logits_dev
        self._gen_keep = gen
        for i, t in snap[0].items():                   # the warm-up and the capture advanced the states: restore
            self.sS[i].copy_(t)
            for n, u in snap[1][i].items():
                self.sT[i][n].copy_(u)

    @torch.no_grad()
    def decode(self, tok):
        if self.graphs is None:
            self._capture()
        if not self.static_live:
            self._to_static()
        fh, a0, rb = self._emb
        row = np.empty(rb // 2, np.uint16)
        fh.seek(a0 + int(tok) * rb); fh.readinto(memoryview(row).cast("B"))
        self.x_in.copy_(torch.from_numpy(row.astype(np.int32) << 16).view(torch.float32)[None])
        self.pos_t.fill_(self.pos)
        k = self.m.topk
        for n, (gr, L) in enumerate(self.graphs):
            gr.replay()
            if L is None:
                break
            self.pack_host.copy_(self.packs[n])        # waits for the graph
            if self.trace is not None:
                self.trace.append((L, self.pack_host[0, :k].int().tolist()))
            if getattr(self, "io", False):
                t0 = time.perf_counter()
                r = self.lib.nano_layer(L, self.pack_host.data_ptr(), k, self.io_out.ctypes.data, float(self.m.clamp))
                if r:
                    raise RuntimeError(f"nano_layer {r}")
                self.t_cpu += time.perf_counter() - t0
                self.acc_in.copy_(torch.from_numpy(self.io_out)[None])
                continue
            pack = self.pack_host.numpy()
            out = self._experts(L, pack, k)
            self.acc_in.copy_(torch.from_numpy(out))
        self.pos += 1
        return self.logits_static[0].cpu()

    def _experts(self, L, pack, k):
        import time
        ids_c = pack[:, :k].astype(np.int64); wts_c = pack[:, k:2 * k]; lat_c = np.ascontiguousarray(pack[:, 2 * k:2 * k + 768], dtype=np.float32)
        pred = pack[0, 2 * k + 768:].astype(np.int64)
        by = {}
        for j in range(k):
            by.setdefault(int(ids_c[0, j]), []).append((0, float(wts_c[0, j])))
        es = sorted(by)
        t0 = time.perf_counter()
        ram, futs = [], {}
        on_gpu = self.gpu_set.get(L, ())
        for e in es:
            if e in on_gpu:
                continue
            k2 = (L, e)
            ent = self.tab[k2]
            if ent is not None:
                ram.append((e, ent[0], ent[1:]))
            elif k2 in self.cache:
                self.cache.move_to_end(k2); self.n_hit += 1
                ram.append((e, 0, [x.ctypes.data for x in self.cache[k2]]))
            elif k2 in self.pending:
                futs[e] = self.pending.pop(k2); self.n_pre += 1
            else:
                futs[e] = self.ssd.submit(self._ssd_load, k2)
        self.n_ssd += len(futs)
        for k2 in [x for x in self.pending if x[0] == L]:     # wrong guesses for this layer: keep what they read
            self.cache[k2] = self.pending.pop(k2).result()
        nxt = self.next_moe.get(L)
        if nxt is not None and self.lookahead:
            on_n = self.gpu_set.get(nxt, ())
            for e in pred[:self.lookahead].tolist():
                k2 = (nxt, e)
                if e not in on_n and self.tab[k2] is None and k2 not in self.cache and k2 not in self.pending:
                    self.pending[k2] = self.ssd.submit(self._ssd_load, k2)
        out = self._call(ram, by, 1, lat_c)
        t1 = time.perf_counter()
        if futs:
            cold = []
            for e, fu in futs.items():
                arr = fu.result()
                self.cache[(L, e)] = arr
                cold.append((e, 0, [x.ctypes.data for x in arr]))
            t2 = time.perf_counter()
            out += self._call(cold, by, 1, lat_c)
            self._cache_trim()
            self.t_ssd += t2 - t1
            self.t_cpu += time.perf_counter() - t2
        self.t_cpu += t1 - t0
        return out

    @torch.no_grad()
    def step(self, ids, all_logits=False):
        if len(ids) == 1 and not all_logits and self.pos < self.max_pos:
            return self.decode(ids[0])
        if self.static_live:
            self._from_static()
        return super().step(ids, all_logits)
