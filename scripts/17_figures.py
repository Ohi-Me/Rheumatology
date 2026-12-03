"""Manuscript figures. Reads proc/pairs.csv, results/hmm_posterior.csv, results/hmm.md and the 5-fold CV predictions
(results/runs/cv{k}_CS|PR, results_probe/runs/cv{k}_AS[_r224]). Writes results/fig/Fig1-Fig4 (.png 300 dpi and .pdf)."""
import os, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
os.makedirs("results/fig", exist_ok=True); rng = np.random.RandomState(7)
C = dict(up="#D55E00", down="#0072B2", nc="#999999", CS="#E69F00", PR="#CC79A7", AS="#009E73", AS224="#56B4E9", lab="#000000")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
def save(fig, n): fig.tight_layout(); [fig.savefig(f"results/fig/{n}.{e}", dpi=300) for e in ("png", "pdf")]; plt.close(fig); print("saved", n)
def panel(ax, s): ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold")

P = pd.read_csv("proc/pairs.csv"); P["years"] = P.days / 365.25
H = pd.read_csv("results/hmm_posterior.csv")
W = H[H.ds == "W600"].copy(); W["delta"] = W.s1 - W.s0
SETS = [("H1200 BE", P[P.task == "BE"]), ("H1200 JSN", P[P.task == "JSN"]), ("W600 BE", W)]

# ---------------- Fig 1: labelled change is symmetric and time-independent
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
x = np.arange(3); up = [100 * (d.delta > 0).mean() for _, d in SETS]; dn = [100 * (d.delta < 0).mean() for _, d in SETS]
ax[0].bar(x - 0.2, up, 0.4, color=C["up"], label="Increase"); ax[0].bar(x + 0.2, dn, 0.4, color=C["down"], label="Decrease")
for i in range(3): ax[0].text(x[i] - 0.2, up[i] + 0.2, f"{up[i]:.1f}", ha="center", fontsize=7); ax[0].text(x[i] + 0.2, dn[i] + 0.2, f"{dn[i]:.1f}", ha="center", fontsize=7)
ax[0].set_xticks(x, [n for n, _ in SETS]); ax[0].set_ylabel("Joint pairs with labelled change (%)"); ax[0].legend(frameon=False); panel(ax[0], "A")
bins = [0, 0.75, 1.25, 2, 99]; lab = ["<0.75", "0.75-1.25", "1.25-2", ">2"]
for (n, d), mk in zip(SETS, ("o", "s", "^")):
    b = pd.cut(d.years, bins, labels=lab); g = d.groupby(b, observed=False)
    ax[1].plot(lab, 100 * g.apply(lambda z: (z.delta > 0).mean()), marker=mk, color=C["up"], lw=1)
    ax[1].plot(lab, 100 * g.apply(lambda z: (z.delta < 0).mean()), marker=mk, color=C["down"], lw=1, ls="--")
for n, mk in zip([s for s, _ in SETS], ("o", "s", "^")): ax[1].plot([], [], marker=mk, color="k", ls="", label=n)
ax[1].plot([], [], color=C["up"], label="Increase"); ax[1].plot([], [], color=C["down"], ls="--", label="Decrease")
ax[1].set_xlabel("Follow-up interval (years)"); ax[1].set_ylabel("Joint pairs with labelled change (%)"); ax[1].legend(frameon=False, fontsize=6.5, ncol=2); panel(ax[1], "B")
save(fig, "Fig1")

# ---------------- Fig 2: latent-trajectory model
md = open("results/hmm.md", encoding="utf-8").read()
def matrix(sec):
    blk = md.split(sec)[1].split("M3 misclassification matrix")[1].split("M3 bootstrap")[0]
    rows = [r for r in blk.splitlines() if re.match(r"\| \d", r)]
    lv = [r.split("|")[1].strip() for r in rows]; return lv, np.array([[float(v) for v in r.split("|")[2:-1]] for r in rows])
fig, ax = plt.subplots(1, 4, figsize=(10, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.2, 1.1]))
for k, (sec, t) in enumerate((("## H1200 BE", "H1200 BE"), ("## H1200 JSN", "H1200 JSN"))):
    lv, E = matrix(sec); im = ax[k].imshow(E, cmap="Greys", vmin=0, vmax=1)
    for i in range(len(lv)):
        for j in range(len(lv)): ax[k].text(j, i, f"{E[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if E[i, j] > 0.5 else "k")
    ax[k].set_xticks(range(len(lv)), lv); ax[k].set_yticks(range(len(lv)), lv); ax[k].set_xlabel("Labelled grade"); ax[k].set_ylabel("Latent true grade")
    ax[k].set_title(f"{t}: reader misclassification", fontsize=8); panel(ax[k], "AB"[k])
cats = [("Decrease", lambda d: d.s1 < d.s0, C["down"]), ("Unchanged", lambda d: d.s1 == d.s0, C["nc"]), ("Increase", lambda d: d.s1 > d.s0, C["up"])]
for j, (cn, f, col) in enumerate(cats):
    v = [H[(H.ds == ds) & (H.task == t)].pipe(lambda d: d[f(d)].p_true_up.mean()) for ds, t in (("H1200", "BE"), ("H1200", "JSN"), ("W600", "BE"))]
    ax[2].bar(np.arange(3) + (j - 1) * 0.27, v, 0.27, color=col, label=f"Labelled {cn.lower()}")
ax[2].set_xticks(range(3), ["H1200 BE", "H1200 JSN", "W600 BE"]); ax[2].set_ylim(0, 1); ax[2].set_ylabel("Mean posterior P(true progression)")
ax[2].legend(frameon=False, fontsize=6.5); panel(ax[2], "C")
tr = [r for r in md.split("Consequence for a two-arm trial")[1].splitlines() if re.match(r"\| \d+x", r)]
lab2 = [r.split("|")[1].strip().split(" ")[0] for r in tr]; n0 = [int(r.split("|")[2]) for r in tr]; n1 = [int(r.split("|")[3]) for r in tr]; inf = [r.split("|")[4].strip() for r in tr]
xx = np.arange(len(tr)); ax[3].bar(xx - 0.2, n0, 0.4, color=C["AS"], label="Error-free reading"); ax[3].bar(xx + 0.2, n1, 0.4, color=C["up"], label="Single-image reading")
for i in range(len(tr)): ax[3].text(xx[i] + 0.2, n1[i] * 1.1, inf[i], ha="center", fontsize=7)
ax[3].set_yscale("log"); ax[3].set_xticks(xx, [f"{l} fitted" for l in lab2]); ax[3].set_xlabel("Control progression rate"); ax[3].set_ylabel("Patients per arm (80% power)")
ax[3].legend(frameon=False, fontsize=6.5); panel(ax[3], "D")
save(fig, "Fig2")

# ---------------- CV predictions
def load(tag=""):
    parts = []
    for k in range(5):
        cc = pd.read_csv(f"results/runs/cv{k}_CS{tag}/crops_pred.csv").set_index("idx").pred
        t = P.merge(pd.read_csv(f"results_probe/runs/cv{k}_AS{tag}/pairs_pred.csv")[["pidx", "pr_prog", "pr_delta"]].rename(columns={"pr_prog": "as_prog", "pr_delta": "as_u"}), on="pidx")
        if not tag: t = t.merge(pd.read_csv(f"results/runs/cv{k}_PR/pairs_pred.csv")[["pidx", "pr_prog"]], on="pidx")
        t["cs_diff"] = cc.loc[t.idx1].values - cc.loc[t.idx0].values; parts.append(t)
    return pd.concat(parts)
D = load(); D2 = load("_r224")
def boot(g, fn, B=300):
    ix = g.groupby("pid").indices; ks = list(ix); v = []
    for _ in range(B):
        h = g.iloc[np.concatenate([ix[z] for z in rng.choice(ks, len(ks))])]
        try: v.append(fn(h))
        except ValueError: pass
    return fn(g), np.percentile(v, 2.5), np.percentile(v, 97.5)

# ---------------- Fig 3: what the models detect
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
tasks = [("Labelled\nincrease", lambda d: (d.delta > 0).astype(int)), ("Labelled\ndecrease", lambda d: (d.delta < 0).astype(int)),
         ("Any labelled\nchange", lambda d: (d.delta != 0).astype(int))]
meth = [("CS-diff", "cs_diff", C["CS"]), ("Paired (PR)", "pr_prog", C["PR"]), ("Order-consistent (AS)", "as_prog", C["AS"])]
for a, (tk, g) in zip(ax, D.groupby("task")):
    for j, (mn, col, cl) in enumerate(meth):
        r = [boot(g, lambda d, f=f, col=col: roc_auc_score(f(d), d[col])) for _, f in tasks]
        e = np.array([[x[0] - x[1] for x in r], [x[2] - x[0] for x in r]])
        a.bar(np.arange(3) + (j - 1) * 0.27, [x[0] for x in r], 0.27, yerr=e, color=cl, label=mn, capsize=1.5, error_kw=dict(lw=0.6))
    a.axhline(0.5, color="k", lw=0.6, ls=":"); a.set_ylim(0.4, 0.8); a.set_xticks(range(3), [t for t, _ in tasks]); a.set_title(f"H1200 {tk}", fontsize=8)
ax[0].set_ylabel("AUROC (5-fold CV, 95% CI)"); ax[0].legend(frameon=False, fontsize=6.5); panel(ax[0], "A"); panel(ax[1], "B")
save(fig, "Fig3")

# ---------------- Fig 4: label-free time signal
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
bins = [0, 0.5, 1, 1.5, 2, 3, 99]; lab = ["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", ">3"]
for a, tk in zip(ax, ("BE", "JSN")):
    for nm, d, col, cl in (("Labelled change", D, "delta", C["lab"]), ("AS change score, 128 px", D, "as_u", C["AS"]), ("AS change score, 224 px", D2, "as_u", C["AS224"])):
        g = d[d.task == tk].copy(); g["z"] = (g[col] - g[col].mean()) / g[col].std(); b = pd.cut(g.years, bins, labels=lab)
        st = g.groupby(b, observed=False).z.agg(["mean", "sem"]); rho = spearmanr(g[col], g.years)[0]
        a.errorbar(np.arange(len(lab)), st["mean"], yerr=1.96 * st["sem"], marker="o", ms=3, lw=1, capsize=2, color=cl, label=f"{nm} (rho {rho:.3f})")
    a.axhline(0, color="k", lw=0.5, ls=":"); a.set_xticks(range(len(lab)), lab); a.set_xlabel("Follow-up interval (years)"); a.set_title(f"H1200 {tk}", fontsize=8)
    a.legend(frameon=False, fontsize=6.3)
ax[0].set_ylabel("Standardised change (mean, 95% CI)"); panel(ax[0], "A"); panel(ax[1], "B")
save(fig, "Fig4")
print("FIG_OK")
