"""Sensitivity analysis restricted to patients with RA (RAM-H1200 includes non-RA controls).
Reads data/H1200/Metadata.xlsx (Mapped Image Stem, isRA), proc/pairs.csv and the 5-fold CV predictions.
Writes results/ra_only.md: pair counts by RA status, labelled increase/decrease shares, interval AUROC, and model AUROCs (RA only)."""
import re, zipfile, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
rng = np.random.RandomState(11)


def read_xlsx(f):
    z = zipfile.ZipFile(f)
    ss = [re.sub("<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8").replace("x:si","si"), re.S)]
    rows = []
    for r in re.findall(r"<(?:x:)?row[^>]*>(.*?)</(?:x:)?row>", z.read("xl/worksheets/sheet1.xml").decode("utf-8"), re.S):
        d = {}
        for attrs, body in re.findall(r"<(?:x:)?c ([^>]*?)(?:/>|>(.*?)</(?:x:)?c>)", r, re.S):
            col = re.search(r'r="([A-Z]+)\d+"', attrs).group(1); v = re.search(r"<(?:x:)?v>(.*?)</(?:x:)?v>", body or "")
            if v is not None: d[col] = ss[int(v.group(1))] if 't="s"' in attrs else v.group(1)
        rows.append(d)
    H = rows[0]; return pd.DataFrame([{H[c]: r.get(c) for c in H} for r in rows[1:]])


X = read_xlsx("data/H1200/Metadata.xlsx"); print(X.columns.tolist()); print(X.head(3).to_string())
stem = [c for c in X.columns if "Stem" in c][0]; ra = [c for c in X.columns if c.lower() == "isra"][0]
X["stem"] = X[stem].astype(str).str.replace(r"\.(bmp|png|jpg)$", "", regex=True); X["isra"] = pd.to_numeric(X[ra], errors="coerce")
P = pd.read_csv("proc/pairs.csv"); P["stem"] = P.img0.str.replace(r"(_[LR])?\.(bmp|png|jpg)$", "", regex=True)
P = P.merge(X[["stem", "isra"]].drop_duplicates("stem"), on="stem", how="left"); P["years"] = P.days / 365.25
print("unmatched", P.isra.isna().sum())


def boot(g, fn, B=1000):
    ix = g.groupby("pid").indices; ks = list(ix); v = []
    for _ in range(B):
        h = g.iloc[np.concatenate([ix[k] for k in rng.choice(ks, len(ks))])]
        try: v.append(fn(h))
        except ValueError: pass
    return f"{fn(g):.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"


L = ["# Sensitivity analysis: patients with RA only (RAM-H1200)", "", "| Task | RA status | Patients | Joint pairs | % increased | % decreased |", "|---|---|---|---|---|---|"]
for t, g in P.groupby("task"):
    for s, h in g.groupby(g.isra.fillna(-1)):
        L.append(f"| {t} | {dict([(1, 'RA'), (0, 'non-RA'), (-1, 'unknown')]).get(int(s))} | {h.pid.nunique()} | {len(h)} | {100*(h.delta>0).mean():.1f} | {100*(h.delta<0).mean():.1f} |")
parts = []
for k in range(5):
    c = pd.read_csv(f"results/runs/cv{k}_CS/crops_pred.csv").set_index("idx").pred
    t = P.merge(pd.read_csv(f"results/runs/cv{k}_PR/pairs_pred.csv")[["pidx", "pr_prog"]], on="pidx").merge(
        pd.read_csv(f"results_probe/runs/cv{k}_AS/pairs_pred.csv")[["pidx", "pr_prog"]].rename(columns={"pr_prog": "as_prog"}), on="pidx")
    t["cs_diff"] = c.loc[t.idx1].values - c.loc[t.idx0].values; parts.append(t)
D = pd.concat(parts); D = D[D.isra == 1]
L += ["", "## RA only: interval and model AUROC (5-fold CV pooled, 95% patient-bootstrap CI)", "",
      "| Task | Pairs | Interval: increase | Interval: decrease | CS-diff: increase | PR: increase | AS: increase | PR: later decrease (same score) |", "|---|---|---|---|---|---|---|---|"]
for t, g in D.groupby("task"):
    L.append(f"| {t} | {len(g)} | {boot(g, lambda d: roc_auc_score((d.delta>0).astype(int), d.years))} | {boot(g, lambda d: roc_auc_score((d.delta<0).astype(int), d.years))} | "
             f"{boot(g, lambda d: roc_auc_score((d.delta>0).astype(int), d.cs_diff))} | {boot(g, lambda d: roc_auc_score((d.delta>0).astype(int), d.pr_prog))} | "
             f"{boot(g, lambda d: roc_auc_score((d.delta>0).astype(int), d.as_prog))} | {boot(g, lambda d: roc_auc_score((d.delta<0).astype(int), d.pr_prog))} |")
open("results/ra_only.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("RAONLY_OK")
