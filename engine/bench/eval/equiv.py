"""Equivalence and quality check of the engine, to run after every change to kernels, sampling or batching.

Checks (all greedy, so the results are deterministic):
  1. sampler: the token sampled at temperature 0, and with top_k=1 at temperature 1, is the argmax of the logits
     of the same position (teacher-forced again through q4e_api_step_logits); a mismatch is a bug unless the two
     best logits are a near-tie (their gap is printed);
  2. parallel slots: greedy generations decoded in 1, 2 or 3 slots together (q4e_api_par_step, the batch size
     changes) give the same tokens as the single-sequence step in slot 0;
  3. perplexity on a fixed held-out text (bench/eval/heldout_v1.txt, versioned by its hash): mean negative
     log-likelihood per token of a few windows (prefix through the prefill path, then teacher-forced decode steps),
     and with --ref the KL divergence from a saved reference run (top-512 log-probabilities per position).

Every run writes a manifest (DLL and model hashes, overlay, Q4E_* environment, git commit, GPU state) next to its
results, and refuses to compare against a reference whose manifest differs in the model or the held-out text.

    python equiv.py [--save ref.npz] [--ref ref.npz] [--gen 64] [--skip par,ppl,sampler] [--out result.json]
"""
import argparse, ctypes, datetime, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "py"))
import q4tok  # noqa: E402

MODEL = os.environ.get("Q4_MODEL", r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
HELDOUT = os.path.join(HERE, "heldout_v1.txt")
TOPK_SAVE = 512

ap = argparse.ArgumentParser()
ap.add_argument("--dll", default=os.path.join(ROOT, "bin", "q4e.dll"))
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--gen", type=int, default=64, help="tokens generated per prompt in checks 1 and 2")
ap.add_argument("--prefix", type=int, default=768, help="prefix tokens of each perplexity window")
ap.add_argument("--forced", type=int, default=128, help="teacher-forced tokens of each perplexity window")
ap.add_argument("--save"); ap.add_argument("--ref"); ap.add_argument("--out")
ap.add_argument("--skip", default="")
a = ap.parse_args()
skip = set(x for x in a.skip.split(",") if x)


def sha(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        n = 0
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
            if limit and n >= limit:
                break
    return h.hexdigest()[:16]


def manifest():
    m = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
         "dll": a.dll, "dll_sha": sha(a.dll),
         "model": MODEL, "model_size": os.path.getsize(MODEL), "model_sha_head": sha(MODEL, 64 << 20),
         "heldout_sha": sha(HELDOUT) if os.path.exists(HELDOUT) else None,
         "env": {k: v for k, v in os.environ.items() if k.startswith(("Q4E_", "Q4_"))},
         "ctx": a.ctx, "gen": a.gen, "prefix": a.prefix, "forced": a.forced}
    ov = os.environ.get("Q4E_OVERRIDE")
    if ov and os.path.exists(ov):
        m["overlay_sha"] = sha(ov)
    try:
        m["git"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                                  text=True).stdout.strip()
        m["git_dirty"] = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "src"],
                                             capture_output=True, text=True).stdout.strip())
    except OSError:
        pass
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.limit,memory.used",
                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        m["gpu"] = q
    except OSError:
        pass
    return m


# ---- engine ----
os.add_dll_directory(os.path.dirname(os.path.abspath(a.dll)))
L = ctypes.CDLL(os.path.abspath(a.dll))
V, U, I, F = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
L.q4e_api_new.restype = V
L.q4e_api_new.argtypes = [ctypes.c_char_p, U, ctypes.c_int, ctypes.c_char_p, U, ctypes.c_int]
L.q4e_api_reset.argtypes = [V]
L.q4e_api_n_vocab.argtypes = [V]; L.q4e_api_n_vocab.restype = U
L.q4e_api_step.argtypes = [V, I, F, F, U, U, ctypes.POINTER(F)]; L.q4e_api_step.restype = I
L.q4e_api_step_logits.argtypes = [V, I, ctypes.POINTER(F)]
L.q4e_api_feed_all.argtypes = [V, ctypes.POINTER(I), ctypes.c_int]
L.q4e_api_par_init.argtypes = [V, U]; L.q4e_api_par_init.restype = ctypes.c_int
L.q4e_api_par_swap.argtypes = [V, U, U]
L.q4e_api_par_reset.argtypes = [V, U]
L.q4e_api_par_step.argtypes = [V, U, ctypes.POINTER(U), ctypes.POINTER(I), ctypes.POINTER(F), ctypes.POINTER(F),
                               ctypes.POINTER(U), ctypes.POINTER(U), ctypes.POINTER(I)]
L.q4e_api_par_step.restype = ctypes.c_int

man = manifest()
print("manifest:", json.dumps(man, ensure_ascii=False))
t0 = time.time()
E = L.q4e_api_new(MODEL.encode(), a.ctx, 0, os.path.join(ROOT, "work", "route_stats.bin").encode(), 0, 0)
if not E:
    sys.exit("engine creation failed")
NV = L.q4e_api_n_vocab(E)
tok = q4tok.Q4Tokenizer(MODEL)
print("engine ready in %.0f s, vocab %d" % (time.time() - t0, NV))
logit_buf = (F * NV)()


def feed(ids):
    if ids:
        L.q4e_api_feed_all(E, (I * len(ids))(*ids), len(ids))


def chat(t):
    return tok.encode("<|im_start|>user\n" + t + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


PROMPTS = [chat("Scrivi una funzione C che inverte una lista collegata, con un commento per riga."),
           chat("Spiega in cinque frasi come funziona la cache KV in un transformer."),
           chat("List ten common Windows PowerShell commands with a one-line description each.")]


def greedy_single(p, n, temp=0.0, top_k=0):
    L.q4e_api_reset(E)
    feed(p[:-1])
    out, nxt = [], p[-1]
    for _ in range(n):
        nxt = L.q4e_api_step(E, nxt, temp, 1.0, top_k, 1234, None)
        out.append(nxt)
    return out


def first_diff(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v:
            return i
    return -1 if len(x) == len(y) else min(len(x), len(y))


res = {"manifest": man, "fail": []}

# ---- 1. sampler: greedy token == argmax of the logits ----
if "sampler" not in skip:
    rows = []
    for pi, p in enumerate(PROMPTS):
        g0 = greedy_single(p, a.gen)
        g1 = greedy_single(p, a.gen, temp=1.0, top_k=1)
        L.q4e_api_reset(E)
        feed(p[:-1])
        seq = [p[-1]] + g0[:-1]
        mism = []
        for j, t in enumerate(seq):
            L.q4e_api_step_logits(E, t, logit_buf)
            lg = np.frombuffer(logit_buf, dtype=np.float32)
            am = int(lg.argmax())
            if am != g0[j]:
                top2 = np.sort(lg)[-2:]
                mism.append({"pos": j, "argmax": am, "sampled": g0[j], "gap": float(top2[1] - top2[0]),
                             "sampled_gap": float(lg[am] - lg[g0[j]])})
        d01 = first_diff(g0, g1)
        rows.append({"prompt": pi, "argmax_mismatch": mism, "temp0_vs_topk1_first_diff": d01})
        print("1. sampler, prompt %d: argmax diverso in %d di %d posizioni%s; T=0 contro top_k=1: %s" % (
            pi, len(mism), len(seq), (" (gap logit %s)" % ", ".join("%.3f" % m["sampled_gap"] for m in mism[:5]))
            if mism else "", "identici" if d01 < 0 else "diversi dalla posizione %d" % d01))
        if d01 >= 0:
            res["fail"].append("sampler: T=0 and top_k=1 differ (prompt %d, pos %d)" % (pi, d01))
        for m in mism:
            if m["sampled_gap"] > 0.05:      # not a near-tie: the logits path and the sampling path disagree
                res["fail"].append("sampler: argmax mismatch beyond a near-tie (prompt %d, pos %d, gap %.3f)" % (
                    pi, m["pos"], m["sampled_gap"]))
    res["sampler"] = rows

# ---- 2. parallel slots ----
if "par" not in skip:
    ref = [greedy_single(p, a.gen) for p in PROMPTS]
    if L.q4e_api_par_init(E, 3) != 0:
        res["fail"].append("par: q4e_api_par_init failed")
        print("2. slot paralleli: par_init fallito")
    else:
        prow = []
        for nrows in (1, 2, 3):
            for k in range(1, 4):
                L.q4e_api_par_reset(E, k)
            for k in range(nrows):              # prefill in slot 0, then move to slot k+1
                L.q4e_api_reset(E)
                feed(PROMPTS[k][:-1])
                L.q4e_api_par_swap(E, 0, k + 1)
                L.q4e_api_reset(E)
            slots = (U * nrows)(*range(1, nrows + 1))
            toks = [PROMPTS[k][-1] for k in range(nrows)]
            T = (F * nrows)(*([0.0] * nrows)); P = (F * nrows)(*([1.0] * nrows))
            K = (U * nrows)(*([0] * nrows)); S = (U * nrows)(*([1234] * nrows))
            outs = [[] for _ in range(nrows)]
            tt = time.time()
            for _ in range(a.gen):
                o = (I * nrows)()
                rc = L.q4e_api_par_step(E, nrows, slots, (I * nrows)(*toks), T, P, K, S, o)
                if rc != nrows:
                    res["fail"].append("par: par_step returned %d with %d rows" % (rc, nrows))
                    break
                toks = [int(o[r]) for r in range(nrows)]
                for r in range(nrows):
                    outs[r].append(toks[r])
            dt = time.time() - tt
            for r in range(nrows):
                d = first_diff(outs[r], ref[r])
                prow.append({"rows": nrows, "prompt": r, "first_diff": d})
                if d >= 0:
                    res["fail"].append("par: %d rows, prompt %d differs from slot 0 at token %d" % (nrows, r, d))
            print("2. slot paralleli, %d righe: %s (%.1f tok/s per riga)" % (
                nrows, ", ".join("prompt %d %s" % (p["prompt"], "uguale" if p["first_diff"] < 0 else
                                                   "diverso dal token %d" % p["first_diff"])
                                 for p in prow if p["rows"] == nrows), a.gen / dt))
        res["par"] = prow
        for k in range(1, 4):
            L.q4e_api_par_reset(E, k)

# ---- 3. perplexity and KL on the held-out text ----
if "ppl" not in skip:
    text = open(HELDOUT, encoding="utf-8").read()
    parts = [x for x in text.split("\n=====\n") if x.strip()]
    nll_all, wins, saved = [], [], {}
    refd = None
    if a.ref:
        refd = np.load(a.ref, allow_pickle=False)
        rman = json.loads(str(refd["manifest"]))
        for key in ("model_sha_head", "heldout_sha", "prefix", "forced"):
            if rman.get(key) != man.get(key):
                sys.exit("the reference differs in %s (%r vs %r): not comparable" % (key, rman.get(key), man.get(key)))
    for wi, part in enumerate(parts):
        ids = tok.encode(part)[:a.prefix + a.forced + 1]
        if len(ids) < a.prefix + a.forced + 1:
            print("3. finestra %d troppo corta (%d token): saltata" % (wi, len(ids)))
            continue
        L.q4e_api_reset(E)
        feed(ids[:a.prefix])
        lp = np.zeros((a.forced, NV), dtype=np.float32)
        for j in range(a.forced):
            L.q4e_api_step_logits(E, ids[a.prefix + j], logit_buf)
            x = np.frombuffer(logit_buf, dtype=np.float32).astype(np.float64)
            x = x - x.max()
            lp[j] = x - np.log(np.exp(x).sum())
        nxt = np.array(ids[a.prefix + 1:a.prefix + a.forced + 1])
        nll = -lp[np.arange(a.forced), nxt]
        nll_all.append(nll)
        w = {"window": wi, "nll": float(nll.mean()), "ppl": float(np.exp(nll.mean()))}
        idx = np.argsort(-lp, axis=1)[:, :TOPK_SAVE].astype(np.int32)
        val = np.take_along_axis(lp, idx, axis=1).astype(np.float32)
        saved["idx%d" % wi], saved["val%d" % wi] = idx, val
        if refd is not None and ("idx%d" % wi) in refd:
            ri, rv = refd["idx%d" % wi], refd["val%d" % wi].astype(np.float64)
            pr = np.exp(rv)
            new_at = np.take_along_axis(lp.astype(np.float64), ri, axis=1)
            kl_top = (pr * (rv - new_at)).sum(1)
            tail_r = np.clip(1 - pr.sum(1), 1e-12, 1)            # remaining mass, compared as one bucket
            tail_n = np.clip(1 - np.exp(new_at).sum(1), 1e-12, 1)
            kl = kl_top + tail_r * (np.log(tail_r) - np.log(tail_n))
            # NLL of the reference on the true next token (positions where it is in the saved top-512)
            rn = [-rv[j][ri[j] == nxt[j]][0] for j in range(a.forced) if (ri[j] == nxt[j]).any()]
            w.update({"kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                      "top1_agree": int((ri[:, 0] == idx[:, 0]).sum()), "ref_nll": float(np.mean(rn))})
        wins.append(w)
        print("3. finestra %d: NLL %.4f (perplexity %.3f)%s" % (
            wi, w["nll"], w["ppl"], "; contro il riferimento: KL media %.2e, max %.2e, token migliore uguale "
            "%d/%d, NLL del riferimento %.4f" % (w["kl_mean"], w["kl_max"], w["top1_agree"], a.forced, w["ref_nll"])
            if "kl_mean" in w else ""))
    if nll_all:
        m = float(np.concatenate(nll_all).mean())
        res["ppl"] = {"windows": wins, "nll": m, "ppl": float(np.exp(m))}
        print("3. complessivo: NLL %.4f, perplexity %.3f su %d token" % (m, np.exp(m), sum(len(x) for x in nll_all)))
        if any("kl_mean" in w for w in wins):
            km = float(np.mean([w["kl_mean"] for w in wins if "kl_mean" in w]))
            res["ppl"]["kl_mean"] = km
            if km > 0.02:
                res["fail"].append("ppl: mean KL from the reference %.3g > 0.02" % km)
    if a.save:
        np.savez_compressed(a.save, manifest=json.dumps(man), **saved)
        print("riferimento salvato in", a.save)

print("\nESITO:", "OK" if not res["fail"] else "PROBLEMI")
for f in res["fail"]:
    print(" -", f)
if a.out:
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
L.q4e_api_free.argtypes = [V]
L.q4e_api_free(E)
sys.exit(1 if res["fail"] else 0)
