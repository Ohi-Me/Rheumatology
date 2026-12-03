"""Is the paired model a label-instability detector? AUROC for any labelled change (up or down) vs no change, CV pooled. Writes results/instability.md."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P = pd.read_csv("proc/pairs.csv"); rng = np.random.RandomState(3)
parts = []
for k in range(5):
    c = pd.read_csv(f"results/runs/cv{k}_CS/crops_pred.csv").set_index("idx").pred
    t = P.merge(pd.read_csv(f"results/runs/cv{k}_PR/pairs_pred.csv")[["pidx", "pr_prog"]], on="pidx")
    t = t.merge(pd.read_csv(f"results_probe/runs/cv{k}_AS/pairs_pred.csv")[["pidx", "pr_delta"]].rename(columns={"pr_delta": "as_u"}), on="pidx")
    e0 = c.loc[t.idx0].values; t["cs_absdiff"] = np.abs(c.loc[t.idx1].values - e0)
    t["cs_frac"] = -np.abs(e0 - np.round(e0))  # closeness of baseline estimate to a grade boundary (higher = more ambiguous)
    t["as_absu"] = t.as_u.abs(); parts.append(t)
D = pd.concat(parts, ignore_index=True); D["chg"] = (D.delta != 0).astype(int); D["up"] = (D.delta > 0).astype(int)
def boot(g, s, y):
    ix = g.groupby("pid").indices; k = list(ix); e = roc_auc_score(g[y], g[s]); v = []
    for _ in range(1000):
        h = g.iloc[np.concatenate([ix[x] for x in rng.choice(k, len(k))])]
        if 0 < h[y].sum() < len(h): v.append(roc_auc_score(h[y], h[s]))
    return f"{e:.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
L = ["# Label instability: AUROC for any labelled change (increase or decrease) vs no change (CV pooled)", "",
     "| Task | PR-prog | AS abs(u) | CS abs(diff) | Baseline estimate near grade boundary | PR-prog among changed: increase vs decrease |", "|---|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    ch = g[g.chg == 1]
    L.append(f"| {t} | {boot(g, 'pr_prog', 'chg')} | {boot(g, 'as_absu', 'chg')} | {boot(g, 'cs_absdiff', 'chg')} | {boot(g, 'cs_frac', 'chg')} | {boot(ch, 'pr_prog', 'up')} |")
open("results/instability.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("INSTAB_OK")
