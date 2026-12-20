"""Slow, plain reference of Mistral 5 Nano (NemoChonk-Nano-95B-A7B), from the official checkpoint.

Written from params.json, the tensor shapes and Mistral's own model code (vllm/models/mistral/mistral_large5 in
mistral/Mistral5-NemoChonk-Preview, Apache-2.0), read as a specification. Float32 on the CPU or the GPU, one
sequence at a time, layer by layer: the weights are read lazily from the safetensors files, the routed experts
only when a token picks them. It is the yardstick for the fast engine, not a way to run the model.

Not here: the vision encoder, the MTP head, the DSA indexer (with at most dsa.topk = 2048 positions it selects
every key, so dense attention is exact up to there).
"""
import base64, json, math, os, struct, sys
import numpy as np
import regex
import torch
import torch.nn.functional as F

# ------------------------------------------------------------------ tokenizer (Tekken v15)

class Tekken:
    def __init__(self, path):
        t = json.load(open(path, encoding="utf-8"))
        self.nspecial = t["config"]["default_num_special_tokens"]
        self.pat = regex.compile(t["config"]["pattern"])
        self.ranks = {}
        self.bytes_of = {}
        for e in t["vocab"]:
            b = base64.b64decode(e["token_bytes"])
            self.ranks[b] = e["rank"]
            self.bytes_of[e["rank"] + self.nspecial] = b
        self.special = {s["token_str"]: s["rank"] for s in t["special_tokens"]}
        for s in t["special_tokens"]:
            self.bytes_of[s["rank"]] = s["token_str"].encode()
        self.bos, self.eos = self.special["<s>"], self.special["</s>"]
        self._memo = {}

    def _bpe(self, b):
        c = self._memo.get(b)
        if c is None:
            c = self._memo[b] = self._bpe1(b)
        return c

    def _bpe1(self, b):
        if b in self.ranks:
            return [self.ranks[b] + self.nspecial]
        parts = [bytes([c]) for c in b]
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi < 0:
                break
            parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
        return [self.ranks[p] + self.nspecial for p in parts]

    def encode(self, text, bos=True):
        ids = [self.bos] if bos else []
        for m in self.pat.finditer(text):
            ids += self._bpe(m.group(0).encode("utf-8"))
        return ids

    def decode(self, ids):
        return b"".join(self.bytes_of.get(i, b"?") for i in ids).decode("utf-8", "replace")

# ------------------------------------------------------------------ weights


def _blocked(s):
    """'layer:expert,...' -> {layer: {expert, ...}}; BLOCK_EXPERTS="" in the environment turns the block off."""
    b = {}
    for it in filter(None, (x.strip() for x in s.split(","))):
        L, e = map(int, it.split(":"))
        b.setdefault(L, set()).add(e)
    return b


# routed experts that never get chosen (their router bias goes to -1e4 at load)
BLOCKED = _blocked(os.environ.get("BLOCK_EXPERTS",
    "7:234,16:448,21:469,23:19,25:322,27:33,27:88,30:350,30:366,32:286,32:319,32:409,32:498,34:293,36:12,36:27,"
    "36:70,36:145,36:271,39:97,39:260,41:163,41:277,41:373,41:477,43:96,43:242,43:493,45:321,48:162,50:485,52:13,"
    "52:372,54:77,57:59,61:482,66:60"))


def writer_order(blocks):
    """The residual writers in the order a token goes through them (the order of probe_cyber.py's records)."""
    out = []
    for i, kind, jj, fk in blocks:
        j = i if fk == "E" else jj
        out.append(f"layers.{i}.attention_connection.writer")
        if j is not None:
            out.append(f"layers.{j}.ffn_connection.writer")
    return out


# directional ablation: ABLATE_DIRS=path.npy (probe_dirs.py), per writer one direction [n_writers, ns*C] or a subspace
# [n_writers, r, ns*C] (all-zero rows are ignored); after every write the component of each token's wide residual state
# in that writer's subspace is removed. ABLATE_RANK=r keeps only the first r directions of each writer.
ABLATE_DIRS = os.environ.get("ABLATE_DIRS", "")
ABLATE_RANK = int(os.environ.get("ABLATE_RANK", "0"))
# ABLATE_LAYERS="20-44,60": only the writers with these indices (0..71, in writer_order); ABLATE_ALPHA=a removes the
# fraction a of the component (1 = all of it; stored as Q*sqrt(a), so every path computes S - a*(S Q^T) Q)
ABLATE_LAYERS = os.environ.get("ABLATE_LAYERS", "")
ABLATE_ALPHA = float(os.environ.get("ABLATE_ALPHA", "1"))
# ABLATE_MODE, a comma list of:
#   state  the wide residual state after each write (default)
#   write  each mixer's output U before it is written: the same as orthogonalizing every matrix that produces U
#          (attention o_proj, MLP and shared expert w2, routed_expert_up_proj, which carries all routed experts) against
#          the direction the write takes in the 3 streams, sum_s write_weight[s] * d[s]
#   read   each read after its norm: the same as orthogonalizing the input of every matrix that reads it (q/k/v and
#          the GDP projections, MLP w1, the expert down projection and the router) against what the previous writer's
#          direction becomes there, norm_weight * sum_s read_weight[s] * d[s]
ABLATE_MODE = set(filter(None, os.environ.get("ABLATE_MODE", "state").split(",")))


def reader_order(blocks):
    """(reader prefix, its norm weight, index of the last writer before it or -1), for the readers of the blocks."""
    out, k = [], -1
    for i, kind, jj, fk in blocks:
        j = i if fk == "E" else jj
        if fk == "E":
            out.append((f"layers.{j}.shortcut_moe_reader", f"layers.{j}.shortcut_moe_pre_norm.weight", k))
        out.append((f"layers.{i}.attention_connection.reader", f"layers.{i}.attention_norm.weight", k))
        k += 1
        if j is not None:
            out.append((f"layers.{j}.ffn_connection.reader", f"layers.{j}.ffn_norm.weight", k))
            k += 1
    return out


def _ranges(s):
    out = set()
    for it in filter(None, (x.strip() for x in s.split(","))):
        a, _, b = it.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def ortho(D):
    """[r, n] -> orthonormal basis [r', n] of the span of the non-zero rows, in their order (Gram-Schmidt, twice)."""
    out = []
    for v in D.double():
        for _ in range(2):
            for q in out:
                v = v - (v @ q) * q
        n = v.norm()
        if n > 1e-6 * max(1.0, float(D.double().norm(dim=1).max())):
            out.append(v / n)
    return torch.stack(out).float() if out else D.new_zeros(0, D.shape[1])


def load_dirs(path, n_writers):
    """The file as [n_writers, r, n] float32."""
    D = torch.from_numpy(np.load(path)).float()
    if D.dim() == 2:
        D = D[:, None]
    if D.shape[0] != n_writers:
        raise ValueError(f"{path}: directions for {D.shape[0]} writers, the model has {n_writers}")
    return D


def ablate_dirs(blocks):
    """{writer prefix: orthonormal basis Q [r, ns*C] float32 on the CPU}, empty when ABLATE_DIRS is not set."""
    if not ABLATE_DIRS or ABLATE_ALPHA <= 0:
        return {}
    names = writer_order(blocks)
    D = load_dirs(ABLATE_DIRS, len(names))
    if ABLATE_RANK:
        D = D[:, :ABLATE_RANK]
    keep = _ranges(ABLATE_LAYERS) if ABLATE_LAYERS else set(range(len(names)))
    out = {}
    for k, (n, d) in enumerate(zip(names, D)):
        q = ortho(d)
        if len(q) and k in keep:
            out[n] = q * math.sqrt(ABLATE_ALPHA)
    return out


def ablate(S, Q):
    """S [..., ns, C] without its component in the subspace of the orthonormal rows of Q [r, ns*C]."""
    f = S.reshape(*S.shape[:-2], -1)
    return (f - (f @ Q.T) @ Q).reshape(S.shape)


_E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


class Weights:
    """Tensors of the consolidated safetensors files, memory-mapped, converted to float32 on request."""

    def __init__(self, d):
        self.map = {}
        self.mm = {}
        for fn in sorted(os.listdir(d)):
            if not (fn.startswith("consolidated-") and fn.endswith(".safetensors")):
                continue
            p = os.path.join(d, fn)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self.mm[fn] = np.memmap(p, dtype=np.uint8, mode="r")
            for k, v in h.items():
                self.map[k] = (fn, 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1], v["dtype"], v["shape"])

    def raw(self, name):
        fn, a, b, dt, sh = self.map[name]
        return self.mm[fn][a:b], dt, sh

    def f32(self, name):
        buf, dt, sh = self.raw(name)
        if dt == "BF16":
            u = torch.from_numpy(np.frombuffer(buf, dtype=np.uint16).astype(np.int32) << 16)
            t = u.view(torch.float32).reshape(sh)
        elif dt == "F32":
            t = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy()).reshape(sh)
        else:
            raise ValueError(f"{name}: {dt}")
        if name.endswith(".router_biases"):
            ex = BLOCKED.get(int(name.split(".")[1]))
            if ex:                       # every router picks topk(sigmoid + bias): these never get chosen
                t[list(ex)] = -1e4
        return t

    def mxfp4(self, name):
        """[rows, cols/2] E2M1 pairs (low nibble first) + [rows, cols/32] E8M0 scales -> [rows, cols] float32."""
        q, _, sh = self.raw(name + ".weight")
        s, _, ssh = self.raw(name + ".weight_scale")
        q = torch.from_numpy(np.frombuffer(q, dtype=np.uint8).astype(np.int64)).reshape(sh)
        s = torch.from_numpy(np.frombuffer(s, dtype=np.uint8).astype(np.int32)).reshape(ssh)
        v = torch.stack([_E2M1[q & 15], _E2M1[q >> 4]], -1).reshape(sh[0], sh[1] * 2)
        scale = torch.exp2((s - 127).float())
        return (v.reshape(sh[0], -1, 32) * scale[:, :, None]).reshape(sh[0], sh[1] * 2)

    def has(self, name):
        return name in self.map

# ------------------------------------------------------------------ model


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def clamped_relu2(x, c):
    return torch.relu(c * torch.tanh(x / c)).square()


class Nano:
    def __init__(self, d, device="cpu"):
        self.p = json.load(open(os.path.join(d, "params.json")))
        self.w = Weights(d)
        self.dev = device
        p = self.p
        self.eps = p["norm_eps"]
        self.D = p["dim"]
        pat = p["hybrid_layer_pattern"]
        self.blocks = []          # (mixer sublayer, mixer kind, ffn sublayer or None, ffn kind)
        for i, c in enumerate(pat):
            if c in "M*":
                self.blocks.append([i, c, None, None])
            else:
                self.blocks[-1][2], self.blocks[-1][3] = i, c
        self.ns = p["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        g = p["gdp"]
        self.gH, self.gK, self.gV, self.gN, self.gC = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
        m = p["moe"]
        self.topk, self.rscale = m["num_experts_per_tok"], m["routed_scale"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        self.cache = {}

    def t(self, name):
        return self.w.f32(name).to(self.dev)

    # wide residual: [T, ns, D]
    def read(self, S, prefix):
        f = torch.sigmoid(self.t(prefix + ".read_logit"))
        return torch.einsum("s,tsd->td", f, S)

    def write(self, S, U, prefix):
        wr = 2 * torch.sigmoid(self.t(prefix + ".write_logit"))
        ret = 1 - self.max_forget * torch.sigmoid(-self.t(prefix + ".discount.retention_logit"))
        S = S * ret[None, :, None] + U[:, None, :] * wr[None, :, None]
        if not hasattr(self, "_abl"):
            self._abl = ablate_dirs(self.blocks)
        Q = self._abl.get(prefix)
        return S if Q is None else ablate(S, Q.to(S.device, S.dtype))

    def gdp(self, x, L):
        T, H, K, V, N = x.shape[0], self.gH, self.gK, self.gV, self.gN
        a = f"layers.{L}.attention."
        q, k, v = x @ self.t(a + "wq.weight").T, x @ self.t(a + "wk.weight").T, x @ self.t(a + "wv.weight").T
        gate = x @ self.t(a + "wo_gate.weight").T
        dlog = x @ self.t(a + "w_decay.weight").T
        beta = torch.sigmoid(x @ self.t(a + "w_beta.weight").T).reshape(T, H, N)

        def conv(z, wname):
            w = self.t(a + wname)                                    # [C, k]
            zp = F.pad(z.T[None], (self.gC - 1, 0))                   # [1, C, T + k - 1]
            return F.silu(F.conv1d(zp, w[:, None, :], groups=w.shape[0])[0].T)
        q, k, v = conv(q, "q_conv1d.weight"), conv(k, "k_conv1d.weight"), conv(v, "v_conv1d.weight")
        q = F.normalize(q.reshape(T, H, K), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape(T, H, N, K), dim=-1, eps=1e-6)
        v = v.reshape(T, H, N, V)
        g = -torch.exp(self.t(a + "decay.A_log")) * F.softplus(dlog + self.t(a + "decay.dt_bias"))   # [T, H]
        S = torch.zeros(H, V, K, device=self.dev)
        out = torch.empty(T, H, V, device=self.dev)
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(N):
                kj = k[t, :, j]                                       # [H, K]
                r = v[t, :, j] - torch.einsum("hvk,hk->hv", S, kj)
                S = S + (beta[t, :, j, None] * r)[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, q[t]) / math.sqrt(K)
        o = out * F.silu(gate.reshape(T, H, V))
        o = rmsnorm(o, self.t(a + "o_norm.weight").reshape(H, V), self.eps).reshape(T, H * V)
        return o @ self.t(a + "wo.weight").T

    def mqa(self, x, L):
        a = f"layers.{L}.attention."
        T = x.shape[0]
        nh, hd = self.p["n_heads"], self.p["head_dim"]
        q = (x @ self.t(a + "wq.weight").T).reshape(T, nh, hd)
        k = x @ self.t(a + "wk.weight").T
        v = x @ self.t(a + "wv.weight").T
        s = torch.einsum("thd,sd->hts", q, k) / math.sqrt(hd)
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=self.dev), 1), float("-inf"))
        o = torch.einsum("hts,sd->thd", torch.softmax(s, -1), v).reshape(T, nh * hd)
        return o @ self.t(a + "wo.weight").T

    def ffn(self, x, w1, w2):
        return clamped_relu2(x @ self.t(w1).T, self.clamp) @ self.t(w2).T

    def moe(self, shortcut, f, L, stats=None):
        a = f"layers.{L}."
        logits = shortcut @ self.t(a + "gate.weight").T
        scores = torch.sigmoid(logits)
        ids = torch.topk(scores + self.t(a + "router_biases"), self.topk, dim=-1).indices
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * self.rscale
        lat = shortcut @ self.t(a + "routed_expert_down_proj.weight").T          # [T, 768]
        acc = torch.zeros_like(lat)
        for e in torch.unique(ids).tolist():
            rows = (ids == e).nonzero()
            tok, slot = rows[:, 0], rows[:, 1]
            w1 = self.w.mxfp4(f"{a}experts.{e}.w1").to(self.dev)              # [4096, 768]
            w2 = self.w.mxfp4(f"{a}experts.{e}.w2").to(self.dev)              # [768, 4096]
            y = clamped_relu2(lat[tok] @ w1.T, self.clamp) @ w2.T
            acc.index_add_(0, tok, y * wts[tok, slot, None])
            if stats is not None:
                stats.append((L, e, len(tok)))
        routed = rmsnorm(acc, self.t(a + "routed_expert_norm.weight"), self.eps) @ self.t(a + "routed_expert_up_proj.weight").T
        shared = self.ffn(f, a + "shared_experts.w1.weight", a + "shared_experts.w2.weight")
        return routed + shared

    @torch.no_grad()
    def forward(self, ids, stats=None, verbose=False):
        x = self.t("tok_embeddings.weight")[torch.tensor(ids)] if self.dev == "cpu" else \
            self.w.f32("tok_embeddings.weight")[torch.tensor(ids)].to(self.dev)
        S = x[:, None, :].repeat(1, self.ns, 1)
        for bi, (i, kind, jj, fk) in enumerate(self.blocks):
            # tensors are named by sublayer (layers.0..71), but a MoE's are under its mixer's index
            j = i if fk == "E" else jj
            if fk == "E":
                shortcut = rmsnorm(self.read(S, f"layers.{j}.shortcut_moe_reader"), self.t(f"layers.{j}.shortcut_moe_pre_norm.weight"), self.eps)
            h = rmsnorm(self.read(S, f"layers.{i}.attention_connection.reader"), self.t(f"layers.{i}.attention_norm.weight"), self.eps)
            y = self.gdp(h, i) if kind == "M" else self.mqa(h, i)
            S = self.write(S, y, f"layers.{i}.attention_connection.writer")
            if j is not None:
                f = rmsnorm(self.read(S, f"layers.{j}.ffn_connection.reader"), self.t(f"layers.{j}.ffn_norm.weight"), self.eps)
                if fk == "E":
                    u = self.moe(shortcut, f, j, stats)
                else:
                    u = self.ffn(f, f"layers.{j}.ffn.ffn.w1.weight", f"layers.{j}.ffn.ffn.w2.weight")
                S = self.write(S, u, f"layers.{j}.ffn_connection.writer")
            if verbose:
                print(f"  blocco {bi} ({kind}{fk or ''}) |S| {S.norm().item():.1f}", file=sys.stderr, flush=True)
        h = rmsnorm(self.read(S, "wide_residual_readout"), self.t("norm.weight"), self.eps)
        out = self.w.f32("output.weight")
        logits = torch.cat([h.cpu() @ out[i:i + 65536].T for i in range(0, out.shape[0], 65536)], -1)
        return logits


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"C:\Users\silve\models\nemochonk\nano")
    ap.add_argument("--text", default="The capital of France is Paris. The capital of Italy is")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gen", type=int, default=0)
    a = ap.parse_args()
    tok = Tekken(os.path.join(a.dir, "tekken.json"))
    m = Nano(a.dir, a.device)
    ids = tok.encode(a.text)
    print("token:", len(ids), ids[:20])
    t0 = time.time()
    lg = m.forward(ids, verbose=True)
    lp = torch.log_softmax(lg, -1)
    nll = -lp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).mean().item()
    print(f"{time.time() - t0:.0f} s; NLL del testo {nll:.3f} (perplexity {math.exp(nll):.2f})")
    top = torch.topk(lp[-1], 8)
    print("dopo il testo:", [(tok.decode([i]), round(v, 2)) for v, i in zip(top.values.tolist(), top.indices.tolist())])
    for _ in range(a.gen):
        ids.append(int(lg[-1].argmax()))
        lg = m.forward(ids)
    if a.gen:
        print(tok.decode(ids))
