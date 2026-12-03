"""Simulation with known truth + formal statistics for the reference-noise claim. Writes results/sim_stats.md.
1) GEE logistic: P(score increase) and P(decrease) vs follow-up years, clustered by patient.
2) Hand-level change at SDC-like thresholds (|dSvdH| >= 2, 3): symmetry and interval dependence.
3) Repair sensitivity: true-progression estimate if a share r of decreases is genuine repair.
4) Simulation on the real joint/visit structure: true damage rises by +1 with rate p per joint-year; each visit is labelled independently
   with reader noise e (label = truth +/-1 with prob e/2 each, bounded). Grid (p, e) -> observed % up, % down, interval AUROC; fit to data.
   Then, at the best-fitting noise and p = 0, an oracle that knows the true baseline state scores 'progression' via (truth0 - label0)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
M = pd.read_csv("proc/meta.csv"); P = pd.read_csv("proc/pairs.csv")
L = ["# Simulation and formal statistics for reference noise", ""]
# ---- 1 GEE
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf
    L += ["## 1. Patient-clustered logistic models (GEE, exchangeable): odds ratio per year of follow-up", "", "| Task | Outcome | OR per year | 95% CI | p |", "|---|---|---|---|---|"]
    for t, g in P.groupby("task"):
        g = g.assign(years=g.days / 365.25, up=(g.delta > 0).astype(int), down=(g.delta < 0).astype(int))
        for y in ("up", "down"):
            r = smf.gee(f"{y} ~ years", "pid", g, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            b, (lo, hi) = r.params["years"], r.conf_int().loc["years"]
            L.append(f"| {t} | {'increase' if y=='up' else 'decrease'} | {np.exp(b):.3f} | {np.exp(lo):.3f}-{np.exp(hi):.3f} | {r.pvalues['years']:.3g} |")
except Exception as e:
    L += [f"GEE unavailable: {e}"]
# ---- 2 hand level
L += ["", "## 2. Hand-level change (sum over joints, BE+JSN combined and separately)", "", "| Score | Hand pairs | dSvdH >= +2 | <= -2 | >= +3 | <= -3 | Spearman(d, years) |", "|---|---|---|---|---|---|---|"]
H = P.groupby(["img0", "img1", "task"]).agg(d=("delta", "sum"), days=("days", "first"), pid=("pid", "first")).reset_index()
for name, h in list(H.groupby("task")) + [("BE+JSN", H.groupby(["img0", "img1"]).agg(d=("d", "sum"), days=("days", "first")).reset_index())]:
    n = len(h)
    L.append(f"| {name} | {n} | {(h.d>=2).mean()*100:.1f}% | {(h.d<=-2).mean()*100:.1f}% | {(h.d>=3).mean()*100:.1f}% | {(h.d<=-3).mean()*100:.1f}% | {h[['d','days']].corr('spearman').iloc[0,1]:.3f} |")
# ---- 3 repair sensitivity
L += ["", "## 3. If some decreases are genuine repair", "", "| Task | r = share of decreases that are real | Estimated true progression (% joint pairs) | Share of labelled increases that may be noise |", "|---|---|---|---|"]
for t, g in P.groupby("task"):
    up, dn = (g.delta > 0).mean(), (g.delta < 0).mean()
    for r in (0, .1, .2, .3, .5):
        L.append(f"| {t} | {r:.1f} | {100*(up-(1-r)*dn):.1f} | {100*min((1-r)*dn/up,1):.0f}% |")
# ---- 4 simulation
rng = np.random.default_rng(0)
KM = {"BE": 5, "JSN": 4}
seqs = []
for (pid, side, task, joint), g in M.groupby(["pid", "side", "task", "joint"]):
    if len(g) < 2: continue
    g = g.sort_values("date"); d = pd.to_datetime(g.date.astype(str)).values
    seqs.append((task, g.score.values[0], np.diff(d).astype("timedelta64[D]").astype(float) / 365.25))
def simulate(task, p, e, reps=6):
    ups = downs = n = 0; aucs = []; orc_up = []; orc_dn = []
    S = [s for s in seqs if s[0] == task]; K = KM[task]
    for _ in range(reps):
        Y, D, R0 = [], [], []
        for _, s0, yrs in S:
            truth = [min(s0, K)]
            for y in yrs: truth.append(min(truth[-1] + rng.binomial(1, 1 - np.exp(-p * y)), K))
            truth = np.array(truth); u = rng.random(len(truth)); noise = np.where(u < e / 2, -1, np.where(u < e, 1, 0))
            lab = np.clip(truth + noise, 0, K)
            dl = np.diff(lab); Y.append(dl); D.append(yrs); R0.append((truth - lab)[:-1])
        Y, D, R0 = np.concatenate(Y), np.concatenate(D), np.concatenate(R0)
        up, dn = (Y > 0), (Y < 0); ups += up.mean(); downs += dn.mean()
        aucs.append(roc_auc_score(up, D) if 0 < up.sum() < len(up) else .5)
        orc_up.append(roc_auc_score(up, R0) if 0 < up.sum() < len(up) else .5); orc_dn.append(roc_auc_score(dn, -R0) if 0 < dn.sum() < len(dn) else .5)
    return ups / reps, downs / reps, np.mean(aucs), np.mean(orc_up), np.mean(orc_dn)
L += ["", "## 4. Simulation with known truth on the real joint/visit structure", ""]
for t, g in P.groupby("task"):
    obs_up, obs_dn = (g.delta > 0).mean(), (g.delta < 0).mean(); obs_auc = roc_auc_score((g.delta > 0).astype(int), g.days)
    grid = []
    for p in (0, .005, .01, .02, .03, .05, .08):
        for e in np.arange(.04, .42, .02):
            u, d, a, ou, od = simulate(t, p, e, reps=2); grid.append((p, e, u, d, a, ou, od, (u - obs_up) ** 2 + (d - obs_dn) ** 2))
    G = pd.DataFrame(grid, columns=["p", "e", "up", "down", "auc_int", "oracle_up", "oracle_dn", "err"]).sort_values("err")
    best = G.iloc[0]
    L += [f"### {t}: observed increase {100*obs_up:.1f}%, decrease {100*obs_dn:.1f}%, interval AUROC {obs_auc:.3f}", "",
          "Best-fitting (true progression rate p per joint-year, reader noise e) combinations:", "", "| p | e | sim % up | sim % down | sim interval AUROC | oracle AUROC increase | oracle AUROC decrease |", "|---|---|---|---|---|---|---|"]
    for r in G.head(6).itertuples(): L.append(f"| {r.p:.3f} | {r.e:.2f} | {100*r.up:.1f} | {100*r.down:.1f} | {r.auc_int:.3f} | {r.oracle_up:.3f} | {r.oracle_dn:.3f} |")
    e0 = best.e; z = simulate(t, 0.0, e0, reps=8); h = simulate(t, 0.05, e0, reps=8)
    L += ["", f"At the fitted noise e = {e0:.2f}:",
          f"- **zero true progression** (p = 0): labelled increases {100*z[0]:.1f}%, decreases {100*z[1]:.1f}%, interval AUROC {z[2]:.3f}; an oracle discordance detector 'predicts progression' with AUROC {z[3]:.3f} (and decreases {z[4]:.3f}).",
          f"- **substantial progression** (p = 0.05 per joint-year): increases {100*h[0]:.1f}%, decreases {100*h[1]:.1f}%, interval AUROC {h[2]:.3f}.", ""]
    G.to_csv(f"results/sim_grid_{t}.csv", index=False)
open("results/sim_stats.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("SIM_OK")
