"""Latent-trajectory (continuous-time hidden Markov) model of true joint damage observed through reader misclassification.
Fits, per task and dataset, by maximum likelihood (torch, L-BFGS):
  M1 progression + reader noise (no repair) | M2 progression + repair, no reader noise | M3 progression + repair + reader noise
Reports BIC, the progression rate, the repair rate and the misclassification rate (patient-bootstrap CIs for M3), per-pair posterior
probability of true progression (forward-backward) used as an alternative reference to re-score CS-diff / PR / AS, and the
sample-size consequence for a two-arm trial. Writes results/hmm.md and results/hmm_posterior.csv."""
import os, json, re, zipfile, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, norm
torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
NB = int(os.environ.get("HMM_BOOT", "40")); rng = np.random.RandomState(0)


# ---------------- data
def seqs_h1200(task):
    M = pd.read_csv("proc/meta.csv"); M = M[M.task == task].copy(); M["t"] = pd.to_datetime(M.date.astype(str)); out = []
    for (pid, side, joint), g in M.groupby(["pid", "side", "joint"]):
        g = g.sort_values("t").drop_duplicates("t")
        if len(g) >= 2: out.append(dict(pid=pid, obs=g.score.values, yrs=(g.t.diff().dt.days.values[1:] / 365.25), idx=g.idx.values))
    return out


def read_xlsx(f):
    z = zipfile.ZipFile(f)
    ss = [re.sub("<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8"), re.S)]
    rows = []
    for r in re.findall(r"<row[^>]*>(.*?)</row>", z.read("xl/worksheets/sheet1.xml").decode("utf-8"), re.S):
        d = {}
        for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", r, re.S):
            col = re.search(r'r="([A-Z]+)\d+"', attrs).group(1); v = re.search(r"<v>(.*?)</v>", body or "")
            if v is not None: d[col] = ss[int(v.group(1))] if 't="s"' in attrs else v.group(1)
        rows.append(d)
    H = rows[0]; return pd.DataFrame([{H[c]: r.get(c) for c in H} for r in rows[1:]])


def seqs_w600():
    M = read_xlsx("data/W600/Metadata.xlsx"); st = M.columns[0]
    M["pid"] = M[st].str.split("_").str[0]; M["study"] = M[st].str.split("_").str[1]; M["days"] = pd.to_numeric(M["StudyDate (Days)"], errors="coerce")
    G = json.load(open("data/W600/SvdHBEScoreClassification/JointBE_SvdH_GT.json"))
    S = pd.DataFrame([dict(pid=r["patient_id"], study=r["study_id"], hand=r["hand"], joint=j, score=v) for r in G for j, v in r["joints"].items()
                      if isinstance(v, (int, float))]).merge(M[["pid", "study", "days"]], on=["pid", "study"]).dropna(subset=["days"])
    out = []
    for (pid, hand, joint), g in S.groupby(["pid", "hand", "joint"]):
        g = g.sort_values("days").drop_duplicates("days")
        if len(g) >= 2: out.append(dict(pid=pid, obs=g.score.values, yrs=np.diff(g.days.values) / 365.25, idx=None))
    return out


def pack(seqs, levels):
    lv = {v: i for i, v in enumerate(levels)}; N = len(seqs); T = max(len(s["obs"]) for s in seqs)
    O = np.zeros((N, T), int); Mk = np.zeros((N, T), bool); D = np.zeros((N, max(T - 1, 1)))
    for i, s in enumerate(seqs):
        n = len(s["obs"]); O[i, :n] = [lv[v] for v in s["obs"]]; Mk[i, :n] = True; D[i, :n - 1] = np.maximum(s["yrs"], 1e-3)
    return torch.tensor(O), torch.tensor(Mk), torch.tensor(D)


# ---------------- model
class HMM(torch.nn.Module):
    def __init__(s, S, noise=True, repair=True):
        super().__init__(); s.S, s.noise, s.repair = S, noise, repair
        s.pi = torch.nn.Parameter(torch.zeros(S)); s.ll = torch.nn.Parameter(torch.tensor(-3.0)); s.lm = torch.nn.Parameter(torch.tensor(-4.0))
        E = torch.full((S, S), -4.0); E.fill_diagonal_(0.0); s.E = torch.nn.Parameter(E)
    def parts(s):
        S = s.S; lam = torch.exp(s.ll); mu = torch.exp(s.lm) if s.repair else torch.tensor(0.0)
        Q = torch.diag(lam * torch.ones(S - 1), 1) + torch.diag(mu * torch.ones(S - 1), -1); Q = Q - torch.diag(Q.sum(1))
        Em = torch.softmax(s.E, 1) if s.noise else torch.eye(S) * (1 - 1e-9) + 1e-9 / S
        return torch.softmax(s.pi, 0), Q, Em, lam, mu
    def forward(s, O, Mk, D, post=False):
        pi, Q, Em, _, _ = s.parts(); N, T = O.shape
        P = torch.matrix_exp(Q[None, None] * D[..., None, None])  # (N,T-1,S,S)
        e = Em.T[O]  # (N,T,S): P(label_t | true state)
        a = pi[None] * e[:, 0]; c = a.sum(1); a = a / c[:, None]; ll = torch.log(c); A = [a]
        for t in range(1, T):
            an = torch.einsum("ns,nsk->nk", a, P[:, t - 1]) * e[:, t]; cn = an.sum(1); m = Mk[:, t]
            ll = ll + torch.where(m, torch.log(cn), torch.zeros_like(cn)); a = torch.where(m[:, None], an / cn[:, None], a); A.append(a)
        if not post: return ll.sum()
        b = torch.ones(N, s.S); Xi = [None] * (T - 1)
        for t in range(T - 2, -1, -1):
            m = Mk[:, t + 1]; w = e[:, t + 1] * b
            xi = A[t][:, :, None] * P[:, t] * w[:, None, :]; xi = xi / xi.sum((1, 2), keepdim=True)
            Xi[t] = torch.where(m[:, None, None], xi, torch.zeros_like(xi))
            bn = torch.einsum("nsk,nk->ns", P[:, t], w); bn = bn / bn.sum(1, keepdim=True); b = torch.where(m[:, None], bn, torch.ones_like(bn))
        return ll.sum(), torch.stack(Xi, 1)  # Xi: (N,T-1,S,S) posterior of (true_t, true_t+1)


def fit(O, Mk, D, S, init=None, **kw):
    m = HMM(S, **kw)
    if init is not None: m.load_state_dict(init.state_dict())
    opt = torch.optim.LBFGS(m.parameters(), max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-7)
    def clos():
        opt.zero_grad(); loss = -m(O, Mk, D); loss.backward(); return loss
    for _ in range(2): opt.step(clos)
    with torch.no_grad(): return m, float(m(O, Mk, D))


def summarise(m, O, Mk, D):
    with torch.no_grad():
        pi, Q, Em, lam, mu = m.parts(); _, Xi = m(O, Mk, D, post=True)
        occ = Xi.sum((0, 1, 3)); occ = occ / occ.sum()  # true-state occupancy at the earlier visit of each pair
        mis = float((occ * (1 - torch.diag(Em))).sum())
    return dict(lam=float(lam), mu=float(mu), mis=mis, Em=Em.numpy(), occ=occ.numpy()), Xi


L = ["# Latent-trajectory (hidden Markov) model: true progression vs reader noise vs repair", "",
     "Continuous-time Markov chain over true grades (up-rate = progression, down-rate = repair, per joint-year) observed through a "
     "reader misclassification matrix. M1: progression + reader noise. M2: progression + repair, no reader noise. M3: all three. "
     "Misclassification = expected share of labelled visits whose label differs from the true grade. 95% CI from patient-bootstrap refits.", ""]
post_rows = []; params = {}
for ds, task in (("H1200", "BE"), ("H1200", "JSN"), ("W600", "BE")):
    seqs = seqs_h1200(task) if ds == "H1200" else seqs_w600()
    levels = sorted({v for s in seqs for v in s["obs"]}); S = len(levels); O, Mk, D = pack(seqs, levels); nobs = int(Mk.sum())
    L += [f"## {ds} {task}: {len(seqs)} joint sequences, {nobs} labelled visits, grades {levels}", "",
          "| Model | log-likelihood | parameters | BIC | progression rate (/joint-year) | repair rate | misclassification |", "|---|---|---|---|---|---|---|"]
    fits = {}
    for name, kw in (("M1 progression + noise", dict(noise=True, repair=False)), ("M2 progression + repair, no noise", dict(noise=False, repair=True)),
                     ("M3 progression + repair + noise", dict(noise=True, repair=True))):
        m, ll = fit(O, Mk, D, S, **kw); k = (S - 1) + 1 + (1 if kw["repair"] else 0) + (S * (S - 1) if kw["noise"] else 0)
        sm, Xi = summarise(m, O, Mk, D); fits[name] = (m, sm, Xi)
        L.append(f"| {name} | {ll:.1f} | {k} | {-2*ll + k*np.log(nobs):.1f} | {sm['lam']:.4f} | {sm['mu']:.4f} | {100*sm['mis']:.1f}% |")
        print(ds, task, name, ll, sm["lam"], sm["mu"], sm["mis"], flush=True)
    m3, s3, Xi3 = fits["M3 progression + repair + noise"]; params[(ds, task)] = s3
    L += ["", "M3 misclassification matrix (rows = true grade, columns = label):", "", "| true \\ label | " + " | ".join(map(str, levels)) + " |", "|---" * (S + 1) + "|"]
    for i, v in enumerate(levels): L.append(f"| {v} | " + " | ".join(f"{x:.3f}" for x in s3["Em"][i]) + " |")
    pids = np.array([s["pid"] for s in seqs]); up = np.unique(pids); bs = []
    for b in range(NB):
        pick = rng.choice(up, len(up)); ix = torch.tensor(np.concatenate([np.where(pids == p)[0] for p in pick]))
        try:
            mb, _ = fit(O[ix], Mk[ix], D[ix], S, init=m3, noise=True, repair=True); sb, _ = summarise(mb, O[ix], Mk[ix], D[ix]); bs.append((sb["lam"], sb["mu"], sb["mis"]))
        except Exception as ex: print("boot fail", ex)
    bs = np.array(bs); bs = bs[np.isfinite(bs).all(1)] if len(bs) else bs; print("valid refits", len(bs), "of", NB, flush=True)
    if len(bs):
        q = lambda j: f"{np.percentile(bs[:, j], 2.5):.4f}-{np.percentile(bs[:, j], 97.5):.4f}"
        L += ["", f"M3 bootstrap ({len(bs)} refits): progression rate {s3['lam']:.4f} ({q(0)}); repair rate {s3['mu']:.4f} ({q(1)}); "
              f"misclassification {100*s3['mis']:.1f}% ({100*np.percentile(bs[:, 2], 2.5):.1f}-{100*np.percentile(bs[:, 2], 97.5):.1f}%)."]
    with torch.no_grad(): pu = (Xi3 * torch.triu(torch.ones(S, S), 1)).sum((2, 3)).numpy()  # P(true grade rose between visits)
    rows = []
    for i, s in enumerate(seqs):
        for t in range(len(s["obs"]) - 1):
            rows.append(dict(ds=ds, task=task, pid=s["pid"], idx0=-1 if s["idx"] is None else int(s["idx"][t]), idx1=-1 if s["idx"] is None else int(s["idx"][t + 1]),
                             s0=s["obs"][t], s1=s["obs"][t + 1], years=s["yrs"][t], p_true_up=pu[i, t]))
    R = pd.DataFrame(rows); post_rows += rows; inc, dec, nc = R[R.s1 > R.s0], R[R.s1 < R.s0], R[R.s1 == R.s0]
    L += ["", f"Posterior probability of true progression (M3): labelled increases {inc.p_true_up.mean():.3f}, labelled decreases {dec.p_true_up.mean():.3f}, "
          f"unchanged {nc.p_true_up.mean():.3f}. Expected true progression events {R.p_true_up.sum():.0f} vs {len(inc)} labelled increases "
          f"({100*R.p_true_up.sum()/max(len(inc),1):.0f}%). Spearman(p_true_up, years) {spearmanr(R.p_true_up, R.years)[0]:.3f}.", ""]
Pst = pd.DataFrame(post_rows); Pst.to_csv("results/hmm_posterior.csv", index=False)

# ---------------- re-score models against the posterior reference (H1200 CV)
P = pd.read_csv("proc/pairs.csv"); parts = []
for k in range(5):
    try:
        c = pd.read_csv(f"results/runs/cv{k}_CS/crops_pred.csv").set_index("idx").pred
        t = P.merge(pd.read_csv(f"results/runs/cv{k}_PR/pairs_pred.csv")[["pidx", "pr_prog"]], on="pidx").merge(
            pd.read_csv(f"results_probe/runs/cv{k}_AS/pairs_pred.csv")[["pidx", "pr_prog", "pr_delta"]].rename(columns={"pr_prog": "as_prog", "pr_delta": "as_u"}), on="pidx")
        t["cs_diff"] = c.loc[t.idx1].values - c.loc[t.idx0].values; parts.append(t)
    except FileNotFoundError as ex: print("missing", ex)
if parts:
    Dd = pd.concat(parts).merge(Pst[Pst.ds == "H1200"][["idx0", "idx1", "p_true_up"]], on=["idx0", "idx1"]); Dd["lab_up"] = (Dd.delta > 0).astype(float)
    L += ["## Models scored against the latent-trajectory reference (H1200, 5-fold CV out-of-fold)", "",
          "Reference event: posterior P(true progression) > 0.5. Also Spearman correlation with the posterior probability. "
          "The labelled increase itself is scored too, to show how good the single-read label is as a reference.", "",
          "| Task | n (events) | Labelled increase | CS-diff | PR-prog | AS-prog | Spearman: CS / PR / AS |", "|---|---|---|---|---|---|---|"]
    for t, g in Dd.groupby("task"):
        y = (g.p_true_up > 0.5).astype(int); f = lambda s: f"{roc_auc_score(y, g[s]):.3f}" if 0 < y.sum() < len(y) else "n/a"
        L.append(f"| {t} | {len(g)} ({int(y.sum())}) | {f('lab_up')} | {f('cs_diff')} | {f('pr_prog')} | {f('as_prog')} | "
                 f"{spearmanr(g.cs_diff, g.p_true_up)[0]:.3f} / {spearmanr(g.pr_prog, g.p_true_up)[0]:.3f} / {spearmanr(g.as_prog, g.p_true_up)[0]:.3f} |")

# ---------------- trial consequence (illustrative)
L += ["", "## Consequence for a two-arm trial (illustrative)", "",
      "Patients simulated from the fitted H1200 M3 model (true-grade distribution, progression and repair rates, misclassification), "
      "1-year interval, both hands, all BE and JSN joints. Treatment halves the progression rate. Sample size per arm for 80% power "
      "(two-sided alpha 0.05) on mean change of the summed score: error-free reading vs independent single-image reading at the fitted noise, "
      "for control progression rates 1x, 3x and 10x the fitted rate.", "",
      "| Control progression rate | n per arm, error-free | n per arm, fitted reader noise | Inflation |", "|---|---|---|---|"]
NJ = {"BE": 32, "JSN": 30}; sim = np.random.default_rng(1)
def arm(n, mult, eff, noisy):
    tot = np.zeros(n)
    for task in ("BE", "JSN"):
        p = params[("H1200", task)]; S = len(p["occ"]); lam = p["lam"] * mult * eff; mu = p["mu"]
        Q = np.diag([lam] * (S - 1), 1) + np.diag([mu] * (S - 1), -1); Q -= np.diag(Q.sum(1))
        Pm = torch.matrix_exp(torch.tensor(Q)).numpy().clip(0, None); Pm /= Pm.sum(1, keepdims=True)
        x0 = sim.choice(S, (n, NJ[task]), p=p["occ"] / p["occ"].sum())
        x1 = (sim.random((n, NJ[task]))[..., None] > Pm.cumsum(1)[x0]).sum(-1).clip(0, S - 1)
        if noisy:
            ce = p["Em"].cumsum(1)
            l0 = (sim.random(x0.shape)[..., None] > ce[x0]).sum(-1).clip(0, S - 1); l1 = (sim.random(x1.shape)[..., None] > ce[x1]).sum(-1).clip(0, S - 1)
        else: l0, l1 = x0, x1
        tot += (l1 - l0).sum(1)
    return tot
z = (norm.ppf(.975) + norm.ppf(.8)) ** 2
for mult in (1, 3, 10):
    row = []
    for noisy in (False, True):
        c, t = arm(40000, mult, 1.0, noisy), arm(40000, mult, 0.5, noisy); d = c.mean() - t.mean(); v = (c.var() + t.var()) / 2
        row.append(2 * z * v / d ** 2 if d > 0 else np.inf)
    L.append(f"| {mult}x ({params[('H1200','BE')]['lam']*mult:.3f} BE per joint-year) | {row[0]:.0f} | {row[1]:.0f} | {row[1]/row[0]:.1f}x |")
open("results/hmm.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L)); print("HMM_OK")
