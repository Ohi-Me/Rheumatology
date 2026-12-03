"""External replication of the reference-noise analysis on RAM-W600 (wrist SvdH erosion, consensus labels, longitudinal studies).
Reads data/W600/Metadata.xlsx (study dates in days, IsRA, institution) and SvdHBEScoreClassification/JointBE_SvdH_GT.json.
Writes results/w600_noise.md."""
import json, re, zipfile, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
rng = np.random.RandomState(5); B = 1000


def read_xlsx(f):
    z = zipfile.ZipFile(f)
    ss = [re.sub("<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8"), re.S)]
    rows = []
    for r in re.findall(r"<row[^>]*>(.*?)</row>", z.read("xl/worksheets/sheet1.xml").decode("utf-8"), re.S):
        d = {}
        for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", r, re.S):
            col = re.search(r'r="([A-Z]+)\d+"', attrs).group(1); v = re.search(r"<v>(.*?)</v>", body or "")
            if v is None: continue
            d[col] = ss[int(v.group(1))] if 't="s"' in attrs else v.group(1)
        rows.append(d)
    H = rows[0]; return pd.DataFrame([{H[c]: r.get(c) for c in H} for r in rows[1:]])


M = read_xlsx("data/W600/Metadata.xlsx"); print(M.columns.tolist()); print(M.head(5).to_string())
stem = M.columns[0]; M["pid"] = M[stem].str.split("_").str[0]; M["study"] = M[stem].str.split("_").str[1]
M["days"] = pd.to_numeric(M["StudyDate (Days)"], errors="coerce"); M["isra"] = pd.to_numeric(M["IsRA"], errors="coerce")
G = json.load(open("data/W600/SvdHBEScoreClassification/JointBE_SvdH_GT.json"))
rows = []
for r in G:
    for j, v in r["joints"].items():
        if isinstance(v, (int, float)): rows.append(dict(pid=r["patient_id"], study=r["study_id"], hand=r["hand"], joint=j, score=v))
S = pd.DataFrame(rows).merge(M[["pid", "study", "days", "isra", "InstitutionName"]], on=["pid", "study"], how="left")
print("joint scores", len(S), "with dates", S.days.notna().sum(), "RA", (S.isra == 1).sum())
S = S[S.days.notna()]
pairs = []
for (pid, hand, joint), g in S.groupby(["pid", "hand", "joint"]):
    g = g.sort_values("days")
    if len(g) < 2: continue
    v, d = g.score.values, g.days.values
    for i in range(len(g) - 1):
        nxt = v[i + 2] if i + 2 < len(g) else np.nan
        pairs.append(dict(pid=pid, hand=hand, joint=joint, k=i, s0=v[i], s1=v[i + 1], s2=nxt, years=(d[i + 1] - d[i]) / 365.25,
                          isra=g.isra.values[0], inst=g.InstitutionName.values[0]))
P = pd.DataFrame(pairs); P["delta"] = P.s1 - P.s0; P["up"] = (P.delta > 0).astype(int); P["down"] = (P.delta < 0).astype(int)
P = P[P.years > 0]
def auc(y, s): return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def boot(df, fn):
    g = df.groupby("pid").indices; k = list(g); e = fn(df); v = []
    for _ in range(B): v.append(fn(df.iloc[np.concatenate([g[x] for x in rng.choice(k, len(k))])]))
    v = np.array([x for x in v if x == x]); return f"{e:.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" if len(v) else f"{e:.3f}"
L = ["# External replication on RAM-W600 (wrist SvdH erosion, consensus labels)", "",
     f"Patients with >= 2 dated studies: {P.pid.nunique()}; consecutive joint pairs: {len(P)}; "
     f"median follow-up {P.years.median():.2f} y (IQR {P.years.quantile(.25):.2f}-{P.years.quantile(.75):.2f}).", "",
     "| Subset | Patients | Joint pairs | % increased | % decreased | Excess (est. true progression) | Share of increases possibly noise | Interval AUROC increase | Interval AUROC decrease |",
     "|---|---|---|---|---|---|---|---|---|"]
for name, g in (("All", P), ("RA only", P[P.isra == 1])):
    if len(g) == 0: continue
    up, dn = g.up.mean(), g.down.mean()
    L.append(f"| {name} | {g.pid.nunique()} | {len(g)} | {100*up:.1f} | {100*dn:.1f} | {100*(up-dn):.1f} | {100*min(dn/up,1) if up else float('nan'):.0f}% | "
             f"{boot(g, lambda d: auc(d.up, d.years))} | {boot(g, lambda d: auc(d.down, d.years))} |")
R = P[P.isra == 1] if (P.isra == 1).any() else P
L += ["", "## By joint", "", "| Joint | pairs | % up | % down |", "|---|---|---|---|"]
for j, g in R.groupby("joint"): L.append(f"| {j} | {len(g)} | {100*g.up.mean():.1f} | {100*g.down.mean():.1f} |")
L += ["", "## By institution", "", "| Institution | pairs | % up | % down |", "|---|---|---|---|"]
for j, g in R.groupby("inst"): L.append(f"| {j} | {len(g)} | {100*g.up.mean():.1f} | {100*g.down.mean():.1f} |")
W = R.groupby(["pid", "hand", "k"]).agg(d=("delta", "sum"), years=("years", "first")).reset_index()
L += ["", "## Wrist-level change (sum over wrist joints)", "",
      f"Wrist pairs {len(W)}; dSvdH >= +1: {100*(W.d>=1).mean():.1f}%, <= -1: {100*(W.d<=-1).mean():.1f}%; >= +2: {100*(W.d>=2).mean():.1f}%, <= -2: {100*(W.d<=-2).mean():.1f}%; "
      f"Spearman(d, years) {spearmanr(W.d, W.years)[0]:.3f}."]
rev = R[R.s2.notna() & (R.s1 > R.s0)]
L += ["", "## Persistence of labelled increases", "",
      f"Of {len(rev)} labelled increases with a following study, {100*(rev.s2 >= rev.s1).mean():.1f}% persisted and {100*(rev.s2 < rev.s1).mean():.1f}% reverted at the next study."]
open("results/w600_noise.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("W600_OK")
