"""Stress tests of the PR-vs-CS result against reference-noise explanations. Uses saved out-of-fold predictions (cv0-4).
Writes results/noise_checks.md."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
RES = os.environ.get("RA_RESULTS", "results")
P = pd.read_csv("proc/pairs.csv")
rng = np.random.RandomState(7); B = 1000
def auc(y, s):
    y = np.asarray(y); return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def boot(df, fn):
    g = df.groupby("pid").indices; k = list(g); e = fn(df); v = []
    for _ in range(B): v.append(fn(df.iloc[np.concatenate([g[x] for x in rng.choice(k, len(k))])]))
    v = np.array([x for x in v if x == x]); return f"{e:.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
parts = []
for k in range(5):
    c = pd.read_csv(f"{RES}/runs/cv{k}_CS/crops_pred.csv").set_index("idx").pred
    p = pd.read_csv(f"{RES}/runs/cv{k}_PR/pairs_pred.csv")
    t = P.merge(p, on="pidx"); t["cs_e0"] = c.loc[t.idx0].values; t["cs_e1"] = c.loc[t.idx1].values; parts.append(t)
D = pd.concat(parts, ignore_index=True); D["cs_diff"] = D.cs_e1 - D.cs_e0
D["resid0"] = D.cs_e0 - D.s0  # image looks worse than its baseline label -> later label likely higher (reader inconsistency)
D["up"] = (D.delta > 0).astype(int); D["down"] = (D.delta < 0).astype(int)
L = ["# Noise stress tests (CV out-of-fold, joint pairs)", ""]
L += ["## 1. Does reference change depend on follow-up interval?", "", "True progression should rise with follow-up time; reader noise should not.", "",
      "| Task | Interval tertile (days) | n | % increased | % decreased |", "|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    for b, h in g.groupby(pd.qcut(g.days, 3), observed=True): L.append(f"| {t} | {b} | {len(h)} | {100*h.up.mean():.1f} | {100*h.down.mean():.1f} |")
    L.append(f"| {t} | AUROC of interval for increase / decrease | | {boot(g, lambda d: auc(d.up, d.days))} | {boot(g, lambda d: auc(d.down, d.days))} |")
L += ["", "## 2. Do the models predict decreases as well as increases?", "",
      "If a method predicts score decreases (biologically implausible) about as well as increases, it is modelling reader inconsistency rather than progression.", "",
      "| Task | Method | AUROC for increase | AUROC for decrease (reversed score) |", "|---|---|---|---|"]
for t, g in D.groupby("task"):
    for name, s in (("CS-diff", "cs_diff"), ("PR-delta", "pr_delta"), ("PR-prog", "pr_prog"), ("Baseline label residual (cs_e0 - s0)", "resid0")):
        L.append(f"| {t} | {name} | {boot(g, lambda d, s=s: auc(d.up, d[s]))} | {boot(g, lambda d, s=s: auc(d.down, -d[s]))} |")
L += ["", "## 3. Does PR-prog add information beyond the baseline-label residual?", "", "Patient-grouped 5-fold logistic regression, out-of-fold AUROC for increase.", "",
      "| Task | resid0 only | PR-prog only | resid0 + PR-prog | CS-diff + resid0 |", "|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    g = g.reset_index(drop=True)
    for n, cols in (("r", ["resid0"]), ("p", ["pr_prog"]), ("rp", ["resid0", "pr_prog"]), ("cr", ["cs_diff", "resid0"])):
        g["oof_" + n] = cross_val_predict(LogisticRegression(max_iter=1000), g[cols], g.up, groups=g.pid, cv=GroupKFold(5), method="predict_proba")[:, 1]
    L.append(f"| {t} | " + " | ".join(boot(g, lambda d, n=n: auc(d.up, d["oof_" + n])) for n in ("r", "p", "rp", "cr")) + " |")
L += ["", "## 4. Confirmed progression (change persists at the next visit)", "",
      "Positives: s1 > s0 and the following visit keeps s2 >= s1. Negatives: s0 = s1 = s2. Pairs without a following visit are excluded.", "",
      "| Task | n (confirmed positives) | CS-diff | PR-prog | PR-delta | resid0 |", "|---|---|---|---|---|---|"]
nxt = P[["idx0", "s1"]].rename(columns={"idx0": "idx1", "s1": "s2"})
C = D.merge(nxt, on="idx1", how="inner")
C = C[((C.s1 > C.s0) & (C.s2 >= C.s1)) | ((C.s0 == C.s1) & (C.s1 == C.s2))].copy(); C["conf"] = (C.s1 > C.s0).astype(int)
for t, g in C.groupby("task"):
    L.append(f"| {t} | {len(g)} ({int(g.conf.sum())}) | " + " | ".join(boot(g, lambda d, s=s: auc(d.conf, d[s])) for s in ("cs_diff", "pr_prog", "pr_delta", "resid0")) + " |")
# 5 excess-increase estimate of true progression (assumes true change >= 0 and symmetric reader noise)
L += ["", "## 5. How much labelled change could be real?", "", "Under symmetric reader noise and non-decreasing true damage, true progression share is about (% increased - % decreased).", "",
      "| Task | % increased | % decreased | Excess (estimated true progression) | Share of labelled increases that may be noise |", "|---|---|---|---|---|"]
for t, g in P.groupby("task"):
    up, dn = (g.delta > 0).mean(), (g.delta < 0).mean()
    L.append(f"| {t} | {100*up:.1f} | {100*dn:.1f} | {100*(up-dn):.1f} | {100*min(dn/up,1):.0f}% |")
# 6 time-consistent reference: isotonic (non-decreasing) fit of each joint's scores across >=3 visits
from sklearn.isotonic import IsotonicRegression
Mt = pd.read_csv("proc/meta.csv")
iso = {}
for (pid, side, task, joint), g in Mt.groupby(["pid", "side", "task", "joint"]):
    if len(g) < 3: continue
    g = g.sort_values("date"); f = IsotonicRegression(increasing=True).fit_transform(np.arange(len(g)), g.score.values)
    iso.update(dict(zip(g.idx, f)))
Di = D[D.idx0.isin(iso) & D.idx1.isin(iso)].copy()
Di["iso_d"] = Di.idx1.map(iso) - Di.idx0.map(iso); Di["iso_up"] = (Di.iso_d >= 0.5).astype(int)
L += ["", "## 6. Evaluation against a time-consistent (isotonic, non-decreasing) reference", "",
      "Joints with >= 3 visits; reference progression = isotonic-smoothed score rises by >= 0.5 between the two visits.", "",
      "| Task | n (events) | CS-diff | PR-prog | PR-delta | resid0 |", "|---|---|---|---|---|---|"]
for t, g in Di.groupby("task"):
    L.append(f"| {t} | {len(g)} ({int(g.iso_up.sum())}) | " + " | ".join(boot(g, lambda d, s=s: auc(d.iso_up, d[s])) for s in ("cs_diff", "pr_prog", "pr_delta", "resid0")) + " |")
open(f"{RES}/noise_checks.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("NOISE_OK")
