"""Does higher input resolution (224 px) change the conclusions? Compares 128-px and 224-px CS and AS models (5-fold CV pooled).
Writes results/resolution.md."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from scipy.stats import spearmanr
P = pd.read_csv("proc/pairs.csv"); M = pd.read_csv("proc/meta.csv"); rng = np.random.RandomState(4)
H = pd.read_csv("results/hmm_posterior.csv") if os.path.exists("results/hmm_posterior.csv") else None
def ci(g, fn):
    ix = g.groupby("pid").indices; k = list(ix); e = fn(g); v = []
    for _ in range(500):
        h = g.iloc[np.concatenate([ix[x] for x in rng.choice(k, len(k))])]
        try: v.append(fn(h))
        except ValueError: pass
    return f"{e:.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
L = ["# Input resolution: 128 px vs 224 px (ResNet-18, 5-fold CV pooled)", "",
     "| Resolution | Task | CS QWK | CS-diff AUROC increase | AS-prog AUROC increase | AS-prog AUROC decrease (reversed) | Spearman(CS-diff, years) | Spearman(AS u, years) | Spearman(AS u, latent P(progression)) |",
     "|---|---|---|---|---|---|---|---|---|"]
for tag, lab in (("", "128 px"), ("_r224", "224 px")):
    cs, parts = [], []
    for k in range(5):
        c, a = f"results/runs/cv{k}_CS{tag}/crops_pred.csv", f"results_probe/runs/cv{k}_AS{tag}/pairs_pred.csv"
        if not (os.path.exists(c) and os.path.exists(a)): continue
        cc = pd.read_csv(c); cs.append(cc); cc = cc.set_index("idx").pred
        t = P.merge(pd.read_csv(a)[["pidx", "pr_prog", "pr_delta"]].rename(columns={"pr_prog": "as_prog", "pr_delta": "as_u"}), on="pidx")
        t["cs_diff"] = cc.loc[t.idx1].values - cc.loc[t.idx0].values; parts.append(t)
    if len(parts) < 5: L.append(f"| {lab} | - | missing folds ({len(parts)}/5) | | | | | | |"); continue
    C = pd.concat(cs).merge(M[["idx", "task", "score"]], on="idx"); D = pd.concat(parts); D["years"] = D.days / 365.25
    D["up"] = (D.delta > 0).astype(int); D["down"] = (D.delta < 0).astype(int)
    if H is not None: D = D.merge(H[H.ds == "H1200"][["idx0", "idx1", "p_true_up"]], on=["idx0", "idx1"], how="left")
    for t, g in D.groupby("task"):
        ct = C[C.task == t]; lv = sorted(ct.score.unique())
        pr = np.array([min(lv, key=lambda v: abs(v - x)) for x in ct.pred]); q = cohen_kappa_score(ct.score, pr, weights="quadratic")
        hh = ci(g.dropna(subset=["p_true_up"]), lambda d: spearmanr(d.as_u, d.p_true_up)[0]) if H is not None else "n/a"
        L.append(f"| {lab} | {t} | {q:.3f} | {ci(g, lambda d: roc_auc_score(d.up, d.cs_diff))} | {ci(g, lambda d: roc_auc_score(d.up, d.as_prog))} | "
                 f"{ci(g, lambda d: roc_auc_score(d.down, -d.as_prog))} | {ci(g, lambda d: spearmanr(d.cs_diff, d.years)[0])} | "
                 f"{ci(g, lambda d: spearmanr(d.as_u, d.years)[0])} | {hh} |")
open("results/resolution.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("RES_OK")
