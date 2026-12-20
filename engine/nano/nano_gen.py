"""Incremental generation with the Mistral 5 Nano reference, for task evaluations (nano/run_nano.py).

Same math as nano_ref.Nano.forward, but with state: the GDP recurrent state and conv tails, the attention K/V,
the DSA indexer keys. Above dsa.topk (2048) positions each attention query only sees the keys its layer's
indexer picks (score = sum over heads of w * relu(q . k), as in DeepSeek V3.2 / vLLM SparseAttnIndexer, here in
float32 instead of the FP8 of the official kernels).

Placement for an 8 GB GPU: the trunk on the GPU (the tensors with qscale_weight as float8_e4m3 with those scales,
as the official vLLM code quantizes them at load; the others in bf16, as stored), the routed experts read from the safetensors and kept
in an LRU cache in VRAM (raw MXFP4), the embedding and output matrices on the CPU.
"""
import collections, concurrent.futures, json, math, os, sys, threading, time
import numpy as np
import torch
import torch.nn.functional as F
import nano_ref as R


class Gen:
    def __init__(self, d, dev="cuda", expert_cache_mb=1100):
        self.m = R.Nano(d, "cpu")
        self.dir = d
        self._tl = threading.local()
        self.pool = concurrent.futures.ThreadPoolExecutor(8)
        self.w, self.p, self.dev = self.m.w, self.m.p, dev
        self.W = {}
        lut = R._E2M1
        self.lut2 = torch.stack([lut[torch.arange(256) & 15], lut[torch.arange(256) >> 4]], -1).to(torch.bfloat16).to(dev)
        self.ecache = collections.OrderedDict()
        self.ecap = int(expert_cache_mb / 3.3)
        self.hits = self.miss = 0
        self.stats = None       # collections.Counter of (layer, expert) -> tokens, when set
        self.mass = None        # collections.Counter of (layer, expert) -> sum of routing weights, when set
        self.quant = None       # expert requantization to simulate (see q2.py)
        self.imp = None         # {(layer, 0|1): importance of the input columns of w1 / w2}
        self.acts = None        # when a dict: collects those (sum of squares, count) while running
        self.exact = None       # {layer: bool tensor}: experts kept as released when self.quant is set
        self.keep = None        # {layer: bool tensor [n_experts]} experts the router may pick (pruning), when set
        self.out = None
        dsa = self.p["dsa"]
        self.topk_kv, self.ixH, self.ixD, self.ix_eps = dsa["topk"], dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]
        self.reset()

    # ---------------------------------------------------------------- weights
    def mm(self, x, name):
        """x @ W.T with W in bf16 (as stored, or dequantized from FP8) and float32 accumulation."""
        e = self._entry(name)
        if e[0] == "f32":
            return x @ e[1].T
        if e[0] == "fp8":
            q8, s = e[1], e[2]
            W = (q8.to(torch.bfloat16).reshape(q8.shape[0], -1, 32) * s.to(torch.bfloat16)[:, :, None]).reshape(q8.shape)
        elif e[0] == "fp4":
            import nano_fast
            W = nano_fast.fp4_unpack(e[1], e[2], torch.bfloat16)
        else:
            W = e[1]
        return (x.to(torch.bfloat16) @ W.T).float()

    def g(self, name):
        """float32 view of a trunk tensor on the device (cached in its storage format)."""
        e = self._entry(name)
        if e[0] == "fp8":
            q8, s = e[1], e[2]
            return (q8.float().reshape(q8.shape[0], -1, 32) * s[:, :, None]).reshape(q8.shape)
        if e[0] == "fp4":
            import nano_fast
            return nano_fast.fp4_unpack(e[1], e[2])
        return e[1].float()

    def _entry(self, name):
        e = self.W.get(name)
        if e is None:
            base = name[:-len(".weight")] if name.endswith(".weight") else None
            if base and self.w.has(base + ".qscale_weight"):
                w = self.w.f32(name)
                s = self.w.f32(base + ".qscale_weight")                       # [rows, cols/32]
                q = (w.reshape(w.shape[0], -1, 32) / s[:, :, None]).reshape(w.shape)
                q8 = q.clamp(-448, 448).to(torch.float8_e4m3fn)                   # what vLLM does at load
                e = ("fp8", q8.to(self.dev), s.to(self.dev))
            else:
                t = self.w.f32(name)
                e = ("bf16", t.to(torch.bfloat16).to(self.dev)) if t.dim() == 2 and t.numel() > 1 << 16 else ("f32", t.to(self.dev))
            self.W[name] = e
        return e

    def _read(self, name):
        """Plain file read of one tensor (much faster than page faults on the memmap)."""
        fn, a, b, dt, sh = self.w.map[name]
        fh = getattr(self._tl, fn, None)
        if fh is None:
            fh = open(os.path.join(self.dir, fn), "rb", buffering=0)
            setattr(self._tl, fn, fh)
        buf = bytearray(b - a)
        fh.seek(a)
        fh.readinto(buf)
        return torch.frombuffer(buf, dtype=torch.uint8).reshape(sh)

    def _load(self, k):
        L, e = k
        return [tuple(self._read(f"layers.{L}.experts.{e}.{wn}.{x}") for x in ("weight", "weight_scale")) for wn in ("w1", "w2")]

    def prefetch(self, L, es):
        if self.stats is not None:
            for e in es:
                self.stats[(L, e)] += 1
        miss = [(L, e) for e in es if (L, e) not in self.ecache]
        self.hits += len(es) - len(miss)
        self.miss += len(miss)
        for k, v in zip(miss, self.pool.map(self._load, miss)):
            self.ecache[k] = [(q.to(self.dev), s.to(self.dev)) for q, s in v]
        for e in es:
            self.ecache.move_to_end((L, e))
        while len(self.ecache) > self.ecap:
            self.ecache.popitem(last=False)

    def _deq(self, q, s):
        """[..., rows, cols/2] MXFP4 bytes + [..., rows, cols/32] E8M0 -> [..., rows, cols] bf16 (exact)."""
        x = self.lut2[q.long()].reshape(*q.shape[:-1], -1, 32)
        return (x * torch.exp2(s.float() - 127).to(torch.bfloat16)[..., None]).reshape(*q.shape[:-1], -1)

    def expert(self, L, e):
        if self.exact is not None and bool(self.exact[L][e]):
            return [self._deq(q, s) for q, s in self.ecache[(L, e)]]
        return [self.fq(self._deq(q, s), L, i) for i, (q, s) in enumerate(self.ecache[(L, e)])]

    def fq(self, W, L=None, which=None):
        """Simulated requantization of decoded expert weights (self.quant: None, f(W) or f(W, importance of the
        input columns) when self.imp holds {(layer, 0 for w1 / 1 for w2): mean square of the input})."""
        if self.quant is None:
            return W
        qw = os.environ.get("QWHICH")                  # "1": only w2 (down), "0": only w1 (up); default both
        if qw is not None and which is not None and str(which) not in qw:
            return W
        if self.imp is not None and (L, which) in self.imp:
            return self.quant(W, self.imp[(L, which)])
        return self.quant(W)

    def experts_one(self, L, es, lat, wts):
        """One token: the experts es (their raw weights already in VRAM) as two batched matmuls."""
        v = [self.ecache[(L, e)] for e in es]
        W1 = self._deq(torch.stack([x[0][0] for x in v]), torch.stack([x[0][1] for x in v]))      # [k, 4096, 768]
        W2 = self._deq(torch.stack([x[1][0] for x in v]), torch.stack([x[1][1] for x in v]))      # [k, 768, 4096]
        if self.quant is not None:
            keep = self.exact[L][es][:, None, None] if self.exact is not None else torch.zeros(len(es), 1, 1, dtype=torch.bool, device=self.dev)
            W1 = torch.where(keep, W1, self.fq(W1, L, 0))
            W2 = torch.where(keep, W2, self.fq(W2, L, 1))
        h = R.clamped_relu2(torch.bmm(W1, lat.to(torch.bfloat16).expand(len(es), -1)[:, :, None]).float(), self.m.clamp)
        y = torch.bmm(W2, h.to(torch.bfloat16)).float()[:, :, 0]                                    # [k, 768]
        return (y * wts[:, None]).sum(0, keepdim=True)

    # ---------------------------------------------------------------- state
    def reset(self):
        self.pos = 0
        self.gdp_state = {}     # layer -> (S [H,V,K], tails {q,k,v: [C-1, ch]})
        self.kv = {}            # layer -> (K [T,hd], V [T,hd], index keys [T,ixD])

    # ---------------------------------------------------------------- blocks
    def read(self, S, prefix):
        return torch.einsum("s,tsd->td", torch.sigmoid(self.g(prefix + ".read_logit")), S)

    def write(self, S, U, prefix):
        Q = self.abl("write", prefix, U)
        if Q is not None:
            U = U - (U @ Q.T) @ Q
        wr = 2 * torch.sigmoid(self.g(prefix + ".write_logit"))
        ret = 1 - self.m.max_forget * torch.sigmoid(-self.g(prefix + ".discount.retention_logit"))
        S = S * ret[None, :, None] + U[:, None, :] * wr[None, :, None]
        Q = self.abl("state", prefix, S)
        return S if Q is None else R.ablate(S, Q)

    def rn(self, S, prefix, normw):
        """norm(read(S)), then the 'read' ablation of this reader."""
        x = self.norm(self.read(S, prefix), normw)
        Q = self.abl("read", prefix, x)
        return x if Q is None else x - (x @ Q.T) @ Q

    def _abl_build(self):
        """The ablation bases of R.ABLATE_MODE: {'state': {writer: [r, ns*C]}, 'write': {writer: [r, C]},
        'read': {reader: [r, C]}}, float32 on the CPU, each scaled by sqrt(ABLATE_ALPHA)."""
        src = R.ablate_dirs(self.m.blocks)
        c = {"state": src if "state" in R.ABLATE_MODE else {}, "write": {}, "read": {}}
        if not src:
            return c
        a, ns = math.sqrt(R.ABLATE_ALPHA), self.m.ns
        f = lambda n: self.g(n).float().cpu()
        if "write" in R.ABLATE_MODE:
            for n, Q in src.items():
                u = (Q.reshape(len(Q), ns, -1) / a * (2 * torch.sigmoid(f(n + ".write_logit")))[None, :, None]).sum(1)
                q = R.ortho(u)
                if len(q):
                    c["write"][n] = q * a
        if "read" in R.ABLATE_MODE:
            names = R.writer_order(self.m.blocks)
            for p, nw, k in R.reader_order(self.m.blocks):
                Q = src.get(names[k]) if k >= 0 else None
                if Q is None:
                    continue
                u = (Q.reshape(len(Q), ns, -1) / a * torch.sigmoid(f(p + ".read_logit"))[None, :, None]).sum(1) * f(nw)[None]
                q = R.ortho(u)
                if len(q):
                    c["read"][p] = q * a
        return c

    def abl(self, kind, prefix, like):
        """The ablation basis of this kind ('state', 'write', 'read') for this writer or reader, on like's device and
        dtype, or None."""
        c = self.__dict__.get("_ablc")
        if c is None:
            c = self._ablc = {"src": self._abl_build()}
        if not c["src"][kind]:
            return None
        k = (kind, prefix, like.device, like.dtype)
        Q = c.get(k)
        if Q is None:
            Q = c["src"][kind].get(prefix)
            if Q is None:
                return None
            Q = c[k] = Q.to(like.device, like.dtype)
        return Q

    def norm(self, x, name):
        return R.rmsnorm(x, self.g(name), self.m.eps)

    def gdp(self, x, L):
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
        out = torch.empty(T, H, V, device=self.dev)
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(N):
                kj = k[t, :, j]
                r = v[t, :, j] - torch.einsum("hvk,hk->hv", S, kj)
                S = S + (beta[t, :, j, None] * r)[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, q[t]) / math.sqrt(K)
        self.gdp_state[L] = (S, tails)
        o = out * F.silu(gate.reshape(T, H, V))
        o = R.rmsnorm(o, self.g(a + "o_norm.weight").reshape(H, V), self.m.eps).reshape(T, H * V)
        return self.mm(o, a + "wo.weight")

    def layernorm(self, x, prefix):
        return F.layer_norm(x, (x.shape[-1],), self.g(prefix + ".weight"), self.g(prefix + ".bias"), self.ix_eps)

    def mqa(self, x, L):
        a = f"layers.{L}.attention."
        T = x.shape[0]
        nh, hd = self.p["n_heads"], self.p["head_dim"]
        q = self.mm(x, a + "wq.weight").reshape(T, nh, hd)
        k = self.mm(x, a + "wk.weight")
        v = self.mm(x, a + "wv.weight")
        ik = self.layernorm(self.mm(x, a + "indexer.wk.weight"), a + "indexer.k_norm")
        Kc, Vc, Ic = self.kv.get(L, (k[:0], v[:0], ik[:0]))
        Kc, Vc, Ic = torch.cat([Kc, k]), torch.cat([Vc, v]), torch.cat([Ic, ik])
        self.kv[L] = (Kc, Vc, Ic)
        P = Kc.shape[0]
        qpos = torch.arange(P - T, P, device=self.dev)
        allowed = torch.arange(P, device=self.dev)[None, :] <= qpos[:, None]            # [T, P] causal
        if P > self.topk_kv:
            iq = self.mm(self.layernorm(x, a + "indexer.q_input_norm"), a + "indexer.wq_b.weight").reshape(T, self.ixH, self.ixD)
            iw = (x @ self.g(a + "indexer.weights_proj.weight").T) * (self.ixD ** -0.5 * self.ixH ** -0.5)
            score = torch.einsum("th,ths->ts", iw, torch.relu(torch.einsum("thd,sd->ths", iq, Ic)))
            score = score.masked_fill(~allowed, float("-inf"))
            top = torch.topk(score, self.topk_kv, dim=-1).indices
            sel = torch.zeros_like(allowed)
            sel.scatter_(1, top, True)
            allowed = allowed & sel
        s = torch.einsum("thd,sd->hts", q, Kc) / math.sqrt(hd)
        s = s.masked_fill(~allowed[None], float("-inf"))
        o = torch.einsum("hts,sd->thd", torch.softmax(s, -1), Vc).reshape(T, nh * hd)
        return self.mm(o, a + "wo.weight")

    def ffn(self, x, w1, w2):
        return self.mm(R.clamped_relu2(self.mm(x, w1), self.m.clamp), w2)

    def moe(self, shortcut, f, L):
        a = f"layers.{L}."
        scores = torch.sigmoid(shortcut @ self.g(a + "gate.weight").T)
        sel = scores + self.g(a + "router_biases")
        if self.keep is not None and L in self.keep:
            sel = sel.masked_fill(~self.keep[L], float("-inf"))
        ids = torch.topk(sel, self.m.topk, dim=-1).indices
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * self.m.rscale
        if self.mass is not None:
            for e, w in zip(ids.flatten().tolist(), wts.flatten().tolist()):
                self.mass[(L, e)] += w
        lat = self.mm(shortcut, a + "routed_expert_down_proj.weight")
        acc = torch.zeros_like(lat)
        if ids.shape[0] == 1:
            es = ids[0].tolist()
            self.prefetch(L, es)
            acc = self.experts_one(L, es, lat[0], wts[0])
            routed = self.mm(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight")
            return routed + self.ffn(f, a + "shared_experts.w1.weight", a + "shared_experts.w2.weight")
        es, cnt = torch.unique(ids, return_counts=True)
        es = es.tolist()
        st, self.stats = self.stats, None
        if st is not None:
            for e, c in zip(es, cnt.tolist()):
                st[(L, e)] += c
        for gi, e in enumerate(es):
            if gi % 64 == 0:                    # in groups, so the LRU cache never drops one before its use
                self.prefetch(L, es[gi:gi + 64])
            rows = (ids == e).nonzero()
            tok, slot = rows[:, 0], rows[:, 1]
            w1, w2 = self.expert(L, e)
            hh = R.clamped_relu2((lat[tok].to(torch.bfloat16) @ w1.T).float(), self.m.clamp)
            if self.acts is not None:
                for k, v in ((0, lat[tok]), (1, hh)):
                    sq, n = self.acts.get((L, k), (0, 0))
                    self.acts[(L, k)] = (sq + v.square().sum(0), n + v.shape[0])
            y = (hh.to(torch.bfloat16) @ w2.T).float()
            acc.index_add_(0, tok, y * wts[tok, slot, None])
        self.stats = st
        routed = self.mm(self.norm(acc, a + "routed_expert_norm.weight"), a + "routed_expert_up_proj.weight")
        return routed + self.ffn(f, a + "shared_experts.w1.weight", a + "shared_experts.w2.weight")

    @torch.no_grad()
    def step(self, ids, all_logits=False):
        """Feeds ids (a chunk) after the current state; returns the float32 logits of the last one (CPU),
        or of every position with all_logits."""
        buf, _, sh = self.w.raw("tok_embeddings.weight")
        rows = np.frombuffer(buf, dtype=np.uint16).reshape(sh)[np.array(ids)]          # only the rows needed
        x = torch.from_numpy(rows.astype(np.int32) << 16).view(torch.float32).to(self.dev)
        S = x[:, None, :].repeat(1, self.m.ns, 1)
        for i, kind, jj, fk in self.m.blocks:
            j = i if fk == "E" else jj
            if fk == "E":
                shortcut = self.rn(S, f"layers.{j}.shortcut_moe_reader", f"layers.{j}.shortcut_moe_pre_norm.weight")
            h = self.rn(S, f"layers.{i}.attention_connection.reader", f"layers.{i}.attention_norm.weight")
            y = self.gdp(h, i) if kind == "M" else self.mqa(h, i)
            S = self.write(S, y, f"layers.{i}.attention_connection.writer")
            if j is not None:
                f = self.rn(S, f"layers.{j}.ffn_connection.reader", f"layers.{j}.ffn_norm.weight")
                u = self.moe(shortcut, f, j) if fk == "E" else \
                    self.ffn(f, f"layers.{j}.ffn.ffn.w1.weight", f"layers.{j}.ffn.ffn.w2.weight")
                S = self.write(S, u, f"layers.{j}.ffn_connection.writer")
        self.pos += len(ids)
        h = self.norm(self.read(S if all_logits else S[-1:], "wide_residual_readout"), "norm.weight").cpu()
        if self.out is None:
            self.out = self.w.f32("output.weight")                            # [V, D] float32 on the CPU
        lg = h @ self.out.T
        return lg if all_logits else lg[0]

    def feed(self, ids, chunk=128):
        lg = None
        for i in range(0, len(ids), chunk):
            lg = self.step(ids[i:i + chunk])
        return lg


def sample(logits, gen, temp=1.0, min_p=0.005):
    """Mistral's recommended sampling for Nano: temperature 1.0, top-p 1.0, min-p 0.005."""
    # p >= min_p * max(p)  <=>  logit >= max(logit) + temp * ln(min_p): the same tokens and, renormalized over them,
    # the same probabilities, without a softmax over the whole vocabulary (7.7 ms -> well under 1 ms per token)
    # in numpy: torch's nonzero over 262144 values costs ~1.4 ms on this CPU, numpy ~0.1 ms
    lg = logits.reshape(-1)
    lg = (lg.float() if lg.dtype != torch.float32 else lg).numpy() if isinstance(lg, torch.Tensor) else np.asarray(lg, np.float32)
    m = float(lg.max())
    idx = np.flatnonzero(lg >= m + temp * math.log(min_p))
    p = np.exp((lg[idx].astype(np.float64) - m) / temp)
    u = float(torch.rand(1, generator=gen)) * p.sum()
    return int(idx[min(int(np.searchsorted(np.cumsum(p), u, side="right")), len(idx) - 1)])


def argmax(logits):
    """The greedy token: numpy's argmax (torch's on the CPU takes ~4 ms over 262144 values here, numpy ~0.07)."""
    lg = logits.reshape(-1)
    return int(np.argmax(lg.numpy() if isinstance(lg, torch.Tensor) else lg))


def chat_ids(tok, user, effort="high"):
    """<s>[MODEL_SETTINGS]{"reasoning_effort": ...}[/MODEL_SETTINGS][INST]user[/INST] (mistral-common v15)."""
    sp = tok.special
    return ([tok.bos, sp["[MODEL_SETTINGS]"]] + tok.encode(json.dumps({"reasoning_effort": effort}), bos=False) +
            [sp["[/MODEL_SETTINGS]"], sp["[INST]"]] + tok.encode(user, bos=False) + [sp["[/INST]"]])
