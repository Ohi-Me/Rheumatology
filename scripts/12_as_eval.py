"""Evaluation of the antisymmetric noise-aware change model (AS) against CS-diff and PR, plus label-free image-change checks.
Writes results/as_eval.md. Inputs: results/runs/{run}_CS, {run}_PR and results_probe/runs/{run}_AS (+ results_probe/{run}_AS_probe.csv)."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from scipy.stats import spearmanr
P = pd.read_csv("proc/pairs.csv"); rng = np.random.RandomState(11); B = 1000
def auc(y, s):
    y = np.asarray(y); return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def boot(df, fn):
    g = df.groupby("pid").indices; k = list(g); e = fn(df); v = []
    for _ in range(B): v.append(fn(df.iloc[np.concatenate([g[x] for x in rng.choice(k, len(k))])]))
    v = np.array([x for x in v if x == x]); return e, np.percentile(v, 2.5), np.percentile(v, 97.5)
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
def load(runs):
    parts = []
    for r in runs:
        c, p, a = f"results/runs/{r}_CS/crops_pred.csv", f"results/runs/{r}_PR/pairs_pred.csv", f"results_probe/runs/{r}_AS/pairs_pred.csv"
        if not all(map(os.path.exists, (c, p, a))): print("missing", r); continue
        cc = pd.read_csv(c).set_index("idx").pred
        t = P.merge(pd.read_csv(p)[["pidx", "pr_prog"]], on="pidx").merge(
            pd.read_csv(a)[["pidx", "pr_prog", "pr_delta"]].rename(columns={"pr_prog": "as_prog", "pr_delta": "as_u"}), on="pidx")
        t["cs_e0"] = cc.loc[t.idx0].values; t["cs_e1"] = cc.loc[t.idx1].values; t["run"] = r; parts.append(t)
    D = pd.concat(parts, ignore_index=True); D["cs_diff"] = D.cs_e1 - D.cs_e0; D["resid0"] = D.cs_e0 - D.s0
    D["up"] = (D.delta > 0).astype(int); D["down"] = (D.delta < 0).astype(int); D["years"] = D.days / 365.25
    return D
L = ["# Antisymmetric noise-aware change model (AS) and label-free checks", "",
     "AS: change score u(a,b) = m(a,b) - m(b,a) (reversal flips sign, identical images give 0), trained on decrease/same/increase "
     "plus re-augmented identical pairs as 'no change'. Patient-clustered bootstrap 95% CI.", ""]
D = load([f"cv{k}" for k in range(5)])
S = (("CS-diff", "cs_diff"), ("PR-prog", "pr_prog"), ("AS-prog", "as_prog"), ("Baseline residual", "resid0"))
L += ["## 1. 5-fold CV: AUROC for labelled increase and for labelled decrease (lower decrease-AUROC = less reader-noise mimicry)", "",
      "| Task | Method | AUROC increase | AUROC decrease (reversed score) |", "|---|---|---|---|"]
for t, g in D.groupby("task"):
    for n, s in S: L.append(f"| {t} | {n} | {fmt(boot(g, lambda d, s=s: auc(d.up, d[s])))} | {fmt(boot(g, lambda d, s=s: auc(d.down, -d[s])))} |")
L += ["", "## 2. Paired difference AS-prog minus CS-diff and AS-prog minus PR-prog (AUROC increase)", "", "| Task | AS - CS | AS - PR |", "|---|---|---|"]
for t, g in D.groupby("task"):
    L.append(f"| {t} | {fmt(boot(g, lambda d: auc(d.up, d.as_prog) - auc(d.up, d.cs_diff)))} | {fmt(boot(g, lambda d: auc(d.up, d.as_prog) - auc(d.up, d.pr_prog)))} |")
L += ["", "## 3. Information beyond the baseline-label residual (patient-grouped logistic, out-of-fold AUROC for increase)", "",
      "| Task | resid0 | resid0 + PR-prog | resid0 + AS-prog | resid0 + AS-u + PR-prog |", "|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    g = g.reset_index(drop=True); out = []
    for cols in (["resid0"], ["resid0", "pr_prog"], ["resid0", "as_prog"], ["resid0", "as_u", "pr_prog"]):
        o = cross_val_predict(LogisticRegression(max_iter=1000), g[cols], g.up, groups=g.pid, cv=GroupKFold(5), method="predict_proba")[:, 1]
        g["_o"] = o; out.append(fmt(boot(g, lambda d: auc(d.up, d._o))))
    L.append(f"| {t} | " + " | ".join(out) + " |")
L += ["", "## 4. Confirmed progression (s1 > s0 and s2 >= s1 vs s0 = s1 = s2)", "", "| Task | n (pos) | CS-diff | PR-prog | AS-prog |", "|---|---|---|---|---|"]
nxt = P[["idx0", "s1"]].rename(columns={"idx0": "idx1", "s1": "s2"}); C = D.merge(nxt, on="idx1", how="inner")
C = C[((C.s1 > C.s0) & (C.s2 >= C.s1)) | ((C.s0 == C.s1) & (C.s1 == C.s2))].copy(); C["conf"] = (C.s1 > C.s0).astype(int)
for t, g in C.groupby("task"):
    L.append(f"| {t} | {len(g)} ({int(g.conf.sum())}) | " + " | ".join(fmt(boot(g, lambda d, s=s: auc(d.conf, d[s]))) for s in ("cs_diff", "pr_prog", "as_prog")) + " |")
# ---- probes for AS (antisymmetry holds by construction; report identical-image level and increase-vs-decrease ranking)
pr = [pd.read_csv(f"results_probe/cv{k}_AS_probe.csv") for k in range(5) if os.path.exists(f"results_probe/cv{k}_AS_probe.csv")]
if pr:
    Q = P.merge(pd.concat(pr), on="pidx")
    L += ["", "## 5. AS probes", "", "| Task | mean P(prog) fwd | reversed | identical | AUROC fwd u: increase vs decrease |", "|---|---|---|---|---|"]
    for t, g in Q.groupby("task"):
        ch = g[g.delta != 0]
        L.append(f"| {t} | {g.prog_fwd.mean():.3f} | {g.prog_rev.mean():.3f} | {g.prog_same0.mean():.3f} | {auc((ch.delta > 0).astype(int), ch.delta_fwd):.3f} |")
# ---- generalisation
L += ["", "## 6. Official split and leave-centre-out (AUROC increase)", "", "| Run | Task | n pairs | CS-diff | PR-prog | AS-prog |", "|---|---|---|---|---|---|"]
for r in ("official", "loco_HMCRD", "loco_other"):
    try: E = load([r])
    except ValueError: continue
    for t, g in E.groupby("task"):
        L.append(f"| {r} | {t} | {len(g)} | " + " | ".join(fmt(boot(g, lambda d, s=s: auc(d.up, d[s]))) for s in ("cs_diff", "pr_prog", "as_prog")) + " |")
# ---- label-free: does image-derived change rise with follow-up time where the labels do not?
L += ["", "## 7. Label-free check: image-derived change vs follow-up time", "",
      "If disease progresses, image-derived change should rise with follow-up even if labels are noisy. Spearman rho with years; "
      "mean change in the shortest vs longest follow-up tertile.", "",
      "| Task | Quantity | Spearman rho (95% CI) | Mean, shortest tertile | Mean, longest tertile |", "|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    tert = pd.qcut(g.years, 3, labels=False)
    for n, s in (("Labelled change (s1 - s0)", "delta"), ("CS predicted change (e1 - e0)", "cs_diff"), ("AS change score u", "as_u")):
        L.append(f"| {t} | {n} | {fmt(boot(g, lambda d, s=s: spearmanr(d[s], d.years)[0]))} | {g[s][tert == 0].mean():+.3f} | {g[s][tert == 2].mean():+.3f} |")
# aligned pixel change magnitude
X0 = np.load("proc/crops.npy", mmap_mode="r"); X1 = np.load("proc/aligned1.npy", mmap_mode="r")
def z(a): a = a.astype(np.float32); return (a - a.mean((1, 2), keepdims=True)) / (a.std((1, 2), keepdims=True) + 1e-6)
c = slice(16, 112); pix = np.empty(len(P), np.float32)
for i in range(0, len(P), 2000):
    j = P.iloc[i:i + 2000]; pix[i:i + len(j)] = np.abs(z(X0[j.idx0.values][:, c, c]) - z(X1[j.pidx.values][:, c, c])).mean((1, 2))
Pp = P.assign(pix=pix, years=P.days / 365.25)
L += ["", "## 8. Label-free check: aligned pixel change magnitude", "",
      "Mean absolute difference of intensity-normalised aligned crops. If labelled increases reflect visible change and decreases are noise, "
      "pixel change should separate increases from no-change better than decreases from no-change.", "",
      "| Task | AUROC pixel change: increase vs none | decrease vs none | Spearman(pixel change, years) |", "|---|---|---|---|"]
for t, g in Pp.groupby("task"):
    nc = g[g.delta == 0]
    a1 = auc(np.r_[np.ones((g.delta > 0).sum()), np.zeros(len(nc))], np.r_[g.pix[g.delta > 0], nc.pix])
    a2 = auc(np.r_[np.ones((g.delta < 0).sum()), np.zeros(len(nc))], np.r_[g.pix[g.delta < 0], nc.pix])
    L.append(f"| {t} | {a1:.3f} | {a2:.3f} | {spearmanr(g.pix, g.years)[0]:.3f} |")
open("results/as_eval.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("AS_EVAL_OK")
