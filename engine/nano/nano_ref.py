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
            return u.view(torch.float32).reshape(sh)
        if dt == "F32":
            return torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy()).reshape(sh)
        raise ValueError(f"{name}: {dt}")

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
        return S * ret[None, :, None] + U[:, None, :] * wr[None, :, None]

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
