"""Aggregate results/runs/* into metrics with patient-clustered bootstrap CIs; write results/summary.md, results/metrics.csv, figures."""
import os, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, cohen_kappa_score, mean_absolute_error
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RES = os.environ.get("RA_RESULTS", "results"); os.makedirs(RES + "/fig", exist_ok=True)
M = pd.read_csv("proc/meta.csv"); P = pd.read_csv("proc/pairs.csv")
rng = np.random.RandomState(42); B = 1000
def auc(y, s):
    y = np.asarray(y); return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def boot(df, fn, by="pid"):
    g = df.groupby(by).indices; keys = list(g); est = fn(df); vals = []
    for _ in range(B):
        idx = np.concatenate([g[k] for k in rng.choice(keys, len(keys))]); vals.append(fn(df.iloc[idx]))
    v = np.array([x for x in vals if x == x]); return est, (np.percentile(v, 2.5) if len(v) else np.nan), (np.percentile(v, 97.5) if len(v) else np.nan)
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if t[0] == t[0] else "NA"
lines = ["# PROG-RA overnight results", "", f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. All numbers are from automated runs; check before use.", ""]
# ---- data / reference-noise audit
lines += ["## 1. Data and reference-standard audit", "", "| Task | Joint pairs | Δ>0 | Δ<0 (score decreased) | Δ=0 | Hand pairs | Patients |", "|---|---|---|---|---|---|---|"]
for t, g in P.groupby("task"):
    lines.append(f"| {t} | {len(g)} | {(g.delta>0).sum()} ({100*(g.delta>0).mean():.1f}%) | {(g.delta<0).sum()} ({100*(g.delta<0).mean():.1f}%) | {(g.delta==0).sum()} | {g.groupby(['img0','img1']).ngroups} | {g.pid.nunique()} |")
lines += ["", "Score decreases by centre (share of joint pairs): " + ", ".join(f"{c}: {100*(g.delta<0).mean():.1f}% of {len(g)}" for c, g in P.groupby("centre")), ""]
lines += ["Interval (days) median [IQR]: " + f"{P.days.median():.0f} [{P.days.quantile(.25):.0f}-{P.days.quantile(.75):.0f}]", ""]
# ---- collect runs
rows = []; logs = {}
for d in sorted(glob.glob(RES + "/runs/*")):
    n = os.path.basename(d)
    if not os.path.exists(d + "/log.json"): continue
    logs[n] = json.load(open(d + "/log.json"))
def load_pairs(run, kind="CS", variant=""):
    name = f"{run}_{kind}" + (f"_{variant}" if variant else "")
    if name not in logs: return None
    if kind == "CS":
        c = pd.read_csv(f"{RES}/runs/{name}/crops_pred.csv").set_index("idx").pred
        t = P[P.idx0.isin(c.index) & P.idx1.isin(c.index)].copy(); t["cs_e0"] = c.loc[t.idx0].values; t["cs_e1"] = c.loc[t.idx1].values
        t["cs_diff"] = t.cs_e1 - t.cs_e0; return t
    p = pd.read_csv(f"{RES}/runs/{name}/pairs_pred.csv"); return P.merge(p, on="pidx")
runs = sorted({n.split("_")[0] if n.startswith("cv") or n.startswith("official") else "_".join(n.split("_")[:2]) for n in logs})
def merged(run, variant=""):
    a, b = load_pairs(run, "CS"), load_pairs(run, "PR", variant)
    if a is None or b is None: return None
    return a.merge(b[["pidx", "pr_prog", "pr_delta", "pr_e0", "pr_e1"]], on="pidx")
groups = {"CV (5 folds pooled)": [f"cv{k}" for k in range(5)], "Official split": ["official"], "Leave-centre-out: train HMCRD": ["loco_HMCRD"], "Leave-centre-out: test HMCRD": ["loco_other"]}
lines += ["## 2. Joint-level progression detection (Δ>0), AUROC [patient-clustered 95% bootstrap CI]", "",
          "Scores compared: **CS-diff** = cross-sectional model, later minus earlier expected score (current practice); **PR-prog** = paired model progression probability; **PR-delta** = paired model predicted change; Time-only = interval length.", ""]
lines += ["| Evaluation | Task | n pairs (events) | CS-diff | PR-prog | PR-delta | Time-only | PR-prog minus CS-diff |", "|---|---|---|---|---|---|---|---|"]
hand_rows = []
for gname, rl in groups.items():
    parts = [m for m in (merged(r) for r in rl) if m is not None]
    if not parts: continue
    D = pd.concat(parts)
    for t, g in D.groupby("task"):
        y = (g.delta > 0).astype(int)
        r = {k: boot(g, lambda d, k=k: auc((d.delta > 0).astype(int), d[k])) for k in ("cs_diff", "pr_prog", "pr_delta", "days")}
        dif = boot(g, lambda d: auc((d.delta > 0).astype(int), d.pr_prog) - auc((d.delta > 0).astype(int), d.cs_diff))
        lines.append(f"| {gname} | {t} | {len(g)} ({y.sum()}) | {fmt(r['cs_diff'])} | {fmt(r['pr_prog'])} | {fmt(r['pr_delta'])} | {fmt(r['days'])} | {fmt(dif)} |")
        rows.append(dict(eval=gname, task=t, n=len(g), events=int(y.sum()), **{f"auc_{k}": v[0] for k, v in r.items()}, diff=dif[0], diff_lo=dif[1], diff_hi=dif[2]))
        # reliable subset: drop pairs whose reference score decreased
        gg = g[g.delta >= 0]
        if 0 < (gg.delta > 0).sum() < len(gg):
            d2 = boot(gg, lambda d: auc((d.delta > 0).astype(int), d.pr_prog) - auc((d.delta > 0).astype(int), d.cs_diff))
            rows[-1].update(diff_nodecrease=d2[0], diff_nodecrease_lo=d2[1], diff_nodecrease_hi=d2[2])
        # hand level
        h = g.groupby(["img0", "img1", "pid"]).agg(true=("delta", "sum"), cs=("cs_diff", "sum"), pr=("pr_delta", "sum"), days=("days", "first")).reset_index()
        for k in ("cs", "pr"):
            hand_rows.append(dict(eval=gname, task=t, model=k, n_hands=len(h), spearman=h[["true", k]].corr("spearman").iloc[0, 1],
                                  mae=mean_absolute_error(h.true, h[k]), bias=(h[k] - h.true).mean(), loa=1.96 * (h[k] - h.true).std(),
                                  auc_progressor=auc((h.true > 0).astype(int), h[k])))
        if gname.startswith("CV"):
            fig, ax = plt.subplots(1, 2, figsize=(9, 4))
            for k, lab in (("cs", "CS-diff"), ("pr", "PR")):
                ax[0].scatter(h.true, h[k], s=8, alpha=.5, label=lab)
            ax[0].plot([h.true.min(), h.true.max()], [h.true.min(), h.true.max()], "k--", lw=1); ax[0].set_xlabel("reference ΔSvdH (hand)"); ax[0].set_ylabel("predicted"); ax[0].legend()
            from sklearn.metrics import roc_curve
            for k, lab in (("cs_diff", "CS-diff"), ("pr_prog", "PR-prog")):
                if 0 < y.sum() < len(y): f, tp, _ = roc_curve(y, g[k]); ax[1].plot(f, tp, label=lab)
            ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend(); ax[1].set_title(f"{t} joint progression")
            fig.tight_layout(); fig.savefig(f"{RES}/fig/cv_{t}.png", dpi=150); plt.close(fig)
pd.DataFrame(rows).to_csv(RES + "/metrics_progression.csv", index=False)
H = pd.DataFrame(hand_rows); H.to_csv(RES + "/metrics_hand.csv", index=False)
lines += ["", "Same comparison after removing pairs whose reference score decreased (likely reader noise): see `metrics_progression.csv` columns diff_nodecrease*.", ""]
lines += ["## 3. Hand-level change (sum over joints)", "", "| Evaluation | Task | Model | Hands | Spearman | MAE | Bias | 95% LoA ± | AUROC progressor |", "|---|---|---|---|---|---|---|---|---|"]
for r in hand_rows: lines.append(f"| {r['eval']} | {r['task']} | {r['model']} | {r['n_hands']} | {r['spearman']:.3f} | {r['mae']:.2f} | {r['bias']:.2f} | {r['loa']:.2f} | {r['auc_progressor']:.3f} |")
# ---- ablations
lines += ["", "## 4. Ablations of the paired model (CV pooled), joint-level AUROC", "", "| Variant | Task | PR-prog AUROC |", "|---|---|---|"]
for v in ("", "noalign", "nointerval", "nomono"):
    parts = [m for m in (merged(f"cv{k}", v) for k in range(5)) if m is not None]
    if not parts: continue
    D = pd.concat(parts)
    for t, g in D.groupby("task"): lines.append(f"| {v or 'full'} | {t} | {fmt(boot(g, lambda d: auc((d.delta > 0).astype(int), d.pr_prog)))} |")
# ---- cross-sectional agreement
lines += ["", "## 5. Cross-sectional scoring agreement (CS model, CV pooled)", "", "| Task | Crops | MAE | Quadratic κ | BE/JSN>0 AUROC |", "|---|---|---|---|---|"]
parts = []
for k in range(5):
    f = f"{RES}/runs/cv{k}_CS/crops_pred.csv"
    if os.path.exists(f): parts.append(pd.read_csv(f))
if parts:
    C = pd.concat(parts).merge(M, on="idx")
    for t, g in C.groupby("task"):
        lines.append(f"| {t} | {len(g)} | {mean_absolute_error(g.score, g.pred):.3f} | {cohen_kappa_score(g.score, np.rint(g.pred).astype(int), weights='quadratic'):.3f} | {auc((g.score>0).astype(int), g.pred):.3f} |")
# ---- noise ceiling: if reference change has the observed share of decreases from symmetric noise, how often is a true non-change labelled progression?
lines += ["", "## 6. Reference-noise ceiling (rough)", ""]
for t, g in P.groupby("task"):
    dec, inc = (g.delta < 0).mean(), (g.delta > 0).mean()
    fp = min(dec / max(inc, 1e-9), 1)
    lines.append(f"- {t}: decreases {100*dec:.1f}% vs increases {100*inc:.1f}%. If decreases are pure symmetric reader noise, about {100*fp:.0f}% of reference 'progressions' could be noise, which caps achievable AUROC well below 1.")
lines += ["", "## 7. Run log", "", "| Run | Minutes | Train crops | Test crops | Train pairs | Test pairs | Pretrained | Best val loss |", "|---|---|---|---|---|---|---|---|"]
for n, l in sorted(logs.items()): lines.append(f"| {n} | {l.get('minutes')} | {l['n_train']} | {l['n_test']} | {l['pairs_train']} | {l['pairs_test']} | {l['pretrained']} | {l['best_val']:.4f} |")
lines += ["", "Pre-registered decision rule (protocol): H1 met if PR-prog minus CS-diff AUROC ≥ 0.05 with CI excluding 0 (CV pooled). Otherwise report as a negative result."]
open(RES + "/summary.md", "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines)); print("ANALYSE_OK")
