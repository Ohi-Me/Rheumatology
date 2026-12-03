"""Seed/backbone robustness of the CS-diff vs PR-prog comparison (CV pooled), written to results/robust.md."""
import os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P = pd.read_csv("proc/pairs.csv")
def auc(y, s): return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
L = ["# Robustness across seeds and backbones (5-fold CV pooled, joint-level AUROC for score increase)", "",
     "| Config | Task | CS-diff | PR-prog | PR-prog minus CS-diff | PR-prog AUROC for decrease (higher = flags decreases) |", "|---|---|---|---|---|---|"]
for suf, lab in (("", "resnet18 seed0"), ("_aresnet18_s1", "resnet18 seed1"), ("_aresnet18_s2", "resnet18 seed2"), ("_aefficientnet_b0_s0", "efficientnet_b0 seed0")):
    parts = []
    for k in range(5):
        c, p = f"results/runs/cv{k}_CS{suf}/crops_pred.csv", f"results/runs/cv{k}_PR{suf}/pairs_pred.csv"
        if not (os.path.exists(c) and os.path.exists(p)): continue
        cc = pd.read_csv(c).set_index("idx").pred; t = P.merge(pd.read_csv(p), on="pidx")
        t["cs_diff"] = cc.loc[t.idx1].values - cc.loc[t.idx0].values; parts.append(t)
    if len(parts) < 5: L.append(f"| {lab} | - | missing folds ({len(parts)}/5) | | | |"); continue
    D = pd.concat(parts)
    for t, g in D.groupby("task"):
        up, dn = (g.delta > 0).astype(int), (g.delta < 0).astype(int)
        a, b = auc(up, g.cs_diff), auc(up, g.pr_prog)
        L.append(f"| {lab} | {t} | {a:.3f} | {b:.3f} | {b-a:+.3f} | {auc(dn, g.pr_prog):.3f} |")
open("results/robust.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("ROBUST_OK")
