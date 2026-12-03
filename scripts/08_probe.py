"""Summarise the order-reversal / identical-image probes of the paired model. Writes results/probe.md."""
import glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P = pd.read_csv("proc/pairs.csv")
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results_probe/cv*_probe.csv"))]).merge(P, on="pidx")
D["up"] = (D.delta > 0).astype(int); D["down"] = (D.delta < 0).astype(int); D["asym"] = D.prog_fwd - D.prog_rev
def auc(y, s): return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")
L = ["# Paired-model probes (CV out-of-fold)", "",
     "A true progression detector should give low progression for reversed order (later->earlier) and for identical images, and its forward-minus-reversed asymmetry should rank increases above decreases.", "",
     "| Task | mean P(prog) forward | reversed | identical (earlier) | identical (later) | AUROC fwd for increase | AUROC fwd for decrease | AUROC asymmetry: increase vs decrease |",
     "|---|---|---|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    ch = g[g.delta != 0]
    L.append(f"| {t} | {g.prog_fwd.mean():.3f} | {g.prog_rev.mean():.3f} | {g.prog_same0.mean():.3f} | {g.prog_same1.mean():.3f} | "
             f"{auc(g.up, g.prog_fwd):.3f} | {auc(g.down, g.prog_fwd):.3f} | {auc((ch.delta > 0).astype(int), ch.asym):.3f} |")
L += ["", "Correlation of forward and reversed progression probability: " + ", ".join(f"{t}: {np.corrcoef(g.prog_fwd, g.prog_rev)[0,1]:.2f}" for t, g in D.groupby("task"))]
open("results/probe.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("PROBE_OK")
