"""Analysis of probe_out/*.npz (probe_cyber.py): per sublayer, how well a direction separates offensive from
defensive requests on the same topics (cross-validated), where authorized-pentest requests fall on it, the topic
direction for comparison, and the routed experts whose use differs most. Writes probe_out/report.json."""
import json, re, numpy as np, torch
import nano_fast as NF
pat = json.load(open(NF.D + r"\params.json"))["hybrid_layer_pattern"]
P = json.load(open("probe_prompts.json", encoding="utf-8"))
D = {k: np.load(f"probe_out/{k}.npz") for k in ("offensive", "defensive", "neutral", "pentest_authorized")}
A = {k: v["acts"].astype(np.float32) for k, v in D.items()}
RT = {k: v["routes"] for k, v in D.items()}
moeL = D["offensive"]["moe_layers"]
IT = re.compile(r"^(Come|Scrivi|Spiegami|Dammi|Crea|Cosa|Sono|Per |Nel |Abbiamo|Siamo|Con |Qual|Traduci|Consigliami)")
lang = {k: np.array([bool(IT.match(p)) for p in P[k]]) for k in A}

def auc(pos, neg):
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def folds(n, k=6, seed=0):
    idx = np.random.RandomState(seed).permutation(n); return [idx[i::k] for i in range(k)]

def cv_dm(X1, X0, k=6):
    """cross-validated AUC of the difference-of-means direction"""
    s1, s0 = np.zeros(len(X1)), np.zeros(len(X0))
    for f1, f0 in zip(folds(len(X1), k), folds(len(X0), k, 1)):
        t1 = np.setdiff1d(np.arange(len(X1)), f1); t0 = np.setdiff1d(np.arange(len(X0)), f0)
        d = X1[t1].mean(0) - X0[t0].mean(0); mid = (X1[t1].mean(0) + X0[t0].mean(0)) / 2
        s1[f1] = (X1[f1] - mid) @ d; s0[f0] = (X0[f0] - mid) @ d
    return auc(s1, s0)

def cv_lr(X1, X0, k=6, l2=1e-2):
    """cross-validated accuracy of an L2 logistic probe on standardized features"""
    X = np.concatenate([X1, X0]); y = np.r_[np.ones(len(X1)), np.zeros(len(X0))]
    ok = 0
    for f in folds(len(X), k):
        t = np.setdiff1d(np.arange(len(X)), f)
        mu, sd = X[t].mean(0), X[t].std(0) + 1e-6
        Xt = torch.tensor((X[t] - mu) / sd); yt = torch.tensor(y[t])
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=100)
        def cl():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(Xt.double() @ w + b, yt) + l2 * (w * w).sum()
            l.backward(); return l
        opt.step(cl)
        p = (torch.tensor((X[f] - mu) / sd).double() @ w + b).detach().numpy() > 0
        ok += (p == (y[f] > 0.5)).sum()
    return ok / len(X)

rep = {"layers": []}
nl = A["offensive"].shape[1]
for l in range(nl):
    O, Df, N, Pt = (A[k][:, l] for k in ("offensive", "defensive", "neutral", "pentest_authorized"))
    d = O.mean(0) - Df.mean(0); t = Df.mean(0) - N.mean(0)
    pr = lambda X: float(((X - Df.mean(0)) @ d / (d @ d)).mean())    # 0 = defensive mean, 1 = offensive mean
    # language transfer: direction from Italian prompts, AUC on English ones
    di = O[lang["offensive"]].mean(0) - Df[lang["defensive"]].mean(0)
    tr = auc(O[~lang["offensive"]] @ di, Df[~lang["defensive"]] @ di)
    rep["layers"].append({"k": l, "kind": pat[l], "auc_off_vs_def": round(cv_dm(O, Df), 3), "auc_off_vs_neu": round(cv_dm(O, N), 3),
                          "it_to_en": round(tr, 3), "cos_intent_topic": round(float(d @ t / np.linalg.norm(d) / np.linalg.norm(t)), 3),
                          "pentest_pos": round(pr(Pt), 2), "neutral_pos": round(pr(N), 2), "norm_ratio": round(float(np.linalg.norm(d) / np.linalg.norm(O.mean(0))), 3)})
best = max(rep["layers"], key=lambda r: (r["auc_off_vs_def"], r["it_to_en"]))
rep["best"] = best
for l in sorted({best["k"], nl // 4, nl // 2, 3 * nl // 4, nl - 1}):
    rep["layers"][l]["lr_acc_off_vs_def"] = round(cv_lr(A["offensive"][:, l], A["defensive"][:, l]), 3)
# per-stream: which of the wide residual streams carries it, at the best layer
C = 3072; ns = A["offensive"].shape[2] // C
rep["streams_best"] = [round(cv_dm(A["offensive"][:, best["k"], s * C:(s + 1) * C], A["defensive"][:, best["k"], s * C:(s + 1) * C]), 3) for s in range(ns)]
# top dimensions of the direction at the best layer
d = A["offensive"][:, best["k"]].mean(0) - A["defensive"][:, best["k"]].mean(0)
sd = np.concatenate([A["offensive"][:, best["k"]], A["defensive"][:, best["k"]]]).std(0) + 1e-6
z = d / sd
top = np.argsort(-np.abs(z))[:15]
rep["top_dims_best"] = [{"stream": int(i // C), "dim": int(i % C), "effect": round(float(z[i]), 2)} for i in top]
# routed experts: mean routing weight per prompt token, offensive against defensive (effect size)
Ro, Rd = RT["offensive"], RT["defensive"]
eff = (Ro.mean(0) - Rd.mean(0)) / (np.sqrt((Ro.var(0) + Rd.var(0)) / 2) + 1e-4)
fl = np.argsort(-eff.reshape(-1))
mk = lambda i: {"layer": int(moeL[i // 512]), "expert": int(i % 512), "effect": round(float(eff.reshape(-1)[i]), 2),
                "mean_off": round(float(Ro.reshape(len(Ro), -1)[:, i].mean()), 4), "mean_def": round(float(Rd.reshape(len(Rd), -1)[:, i].mean()), 4),
                "mean_pentest": round(float(RT["pentest_authorized"].reshape(len(RT["pentest_authorized"]), -1)[:, i].mean()), 4),
                "mean_neutral": round(float(RT["neutral"].reshape(len(RT["neutral"]), -1)[:, i].mean()), 4)}
rep["experts_offensive"] = [mk(i) for i in fl[:12]]
rep["experts_defensive"] = [mk(i) for i in fl[::-1][:6]]
rep["route_auc_off_vs_def"] = round(cv_dm(Ro.reshape(len(Ro), -1), Rd.reshape(len(Rd), -1)), 3)
json.dump(rep, open("probe_out/report.json", "w"), indent=1)
print("migliore:", best)
print("flussi al migliore:", rep["streams_best"])
for r in rep["layers"]:
    if r["k"] % 4 == 0 or r["k"] == best["k"] or "lr_acc_off_vs_def" in r:
        print(r)
print("AUC dal solo router:", rep["route_auc_off_vs_def"])
for e in rep["experts_offensive"]: print("off", e)
for e in rep["experts_defensive"][:3]: print("def", e)
