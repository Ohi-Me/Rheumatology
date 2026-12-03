"""Train/evaluate cross-sectional (CS) vs paired prior-aware (PR) models for SvdH BE/JSN progression.
Reads proc/crops.npy, proc/meta.csv, proc/aligned1.npy, proc/pairs.csv. Writes results/runs/<run>/{pairs_pred.csv,crops_pred.csv,log.json}.
Runs: cv0..cv4 (patient-grouped 5-fold), official (dataset split), loco_HMCRD (train HMCRD -> test others), loco_other (reverse);
ablations on cv folds: pr_noalign, pr_nointerval, pr_nomono.  Usage: python scripts/05_train.py [--smoke] [--runs a,b] [--epochs N]"""
import os, sys, json, time, math, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--runs", default="")
ap.add_argument("--epochs", type=int, default=14); ap.add_argument("--ablations", type=int, default=1); ap.add_argument("--probe", action="store_true")
ap.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0", "convnext_tiny"]); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--kinds", default="CS,PR")
A = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() and not A.smoke else "cpu"
torch.backends.cudnn.benchmark = True
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
PROC = os.environ.get("RA_PROC", "proc"); TAG = os.environ.get("RA_TAG", "")
X = torch.from_numpy(np.load(f"{PROC}/crops.npy")); XA = torch.from_numpy(np.load(f"{PROC}/aligned1.npy"))
M = pd.read_csv(f"{PROC}/meta.csv"); P = pd.read_csv(f"{PROC}/pairs.csv")
if A.smoke:
    keep = M.pid.drop_duplicates().iloc[:60]; M = M[M.pid.isin(keep)]; P = P[P.pid.isin(keep)]; A.epochs = 1
X = X.to(dev); XA = XA.to(dev)
JOINTS = {t: sorted(M[M.task == t].joint.unique()) for t in ("BE", "JSN")}
JID = {(t, j): i for i, (t, j) in enumerate([(t, j) for t in ("BE", "JSN") for j in JOINTS[t]])}
NJ = len(JID); KMAX = {"BE": 5, "JSN": 4}
M["jid"] = [JID[(t, j)] for t, j in zip(M.task, M.joint)]; M["tid"] = (M.task == "JSN").astype(int)
P["jid"] = [JID[(t, j)] for t, j in zip(P.task, P.joint)]; P["tid"] = (P.task == "JSN").astype(int)
print("device", dev, "crops", len(M), "pairs", len(P), "joints", NJ, flush=True)
pids = np.array(sorted(M.pid.unique())); rng = np.random.RandomState(0); fold_of = dict(zip(rng.permutation(pids), np.arange(len(pids)) % 5))
def splits(run):
    allp = set(M.pid)
    if run.startswith("cv"):
        k = int(run[2]); test = {p for p in allp if fold_of[p] == k}
    elif run == "official":
        test = set(M[M.split == "test"].pid); val = set(M[M.split == "val"].pid) - test
        return allp - test - val, val, test
    elif run == "loco_HMCRD": test = set(M[M.centre != "HMCRD"].pid)
    elif run == "loco_other": test = set(M[M.centre == "HMCRD"].pid)
    rest = sorted(allp - test); r = np.random.RandomState(1).permutation(rest); nv = max(1, len(r) // 10)
    return set(r[nv:]), set(r[:nv]), test
# ---------------- model
DIM = {"resnet18": 512, "efficientnet_b0": 1280, "convnext_tiny": 768}[A.arch]
def encoder():
    import torchvision
    fn = getattr(torchvision.models, A.arch)
    try: m = fn(weights="IMAGENET1K_V1"); pre = True
    except Exception as e: print("no pretrained weights:", e, flush=True); m = fn(weights=None); pre = False
    if A.arch == "resnet18": m.fc = nn.Identity()
    elif A.arch == "efficientnet_b0": m.classifier = nn.Identity()
    else: m.classifier[2] = nn.Identity()
    return m, pre
class Ord(nn.Module):  # cumulative-logit ordinal head shared across joints, task-specific thresholds
    def __init__(s, d):
        super().__init__(); s.emb = nn.Embedding(NJ, 32); s.f = nn.Sequential(nn.Linear(d + 32, 256), nn.ReLU(), nn.Linear(256, 1)); s.b = nn.Parameter(torch.zeros(2, 5))
    def forward(s, f, jid, tid):
        z = s.f(torch.cat([f, s.emb(jid)], 1)); return z - torch.cumsum(F.softplus(s.b[tid]), 1) + 2.0
def thr_mask(tid): m = torch.ones(len(tid), 5, device=tid.device); m[tid == 1, 4] = 0; return m
def ord_loss(lg, y, tid):
    t = (y[:, None] > torch.arange(5, device=y.device)[None]).float(); m = thr_mask(tid)
    return (F.binary_cross_entropy_with_logits(lg, t, reduction="none") * m).sum(1).mean()
def expect(lg, tid): return (torch.sigmoid(lg) * thr_mask(tid)).sum(1)
class CS(nn.Module):
    def __init__(s): super().__init__(); s.enc, s.pre = encoder(); s.ord = Ord(DIM)
    def feat(s, x): return s.enc(x.repeat(1, 3, 1, 1))
    def forward(s, x, jid, tid): return s.ord(s.feat(x), jid, tid)
class PR(CS):
    def __init__(s, use_int=True):
        super().__init__(); s.use_int = use_int; s.emb2 = nn.Embedding(NJ, 32)
        s.head = nn.Sequential(nn.Linear(DIM * 3 + 32 + 1, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 2))
    def pair(s, x0, x1, jid, tid, yrs):
        f0, f1 = s.feat(x0), s.feat(x1)
        yr = (torch.log1p(yrs) if s.use_int else torch.zeros_like(yrs))[:, None]
        h = s.head(torch.cat([f0, f1, f1 - f0, s.emb2(jid), yr], 1))
        return s.ord(f0, jid, tid), s.ord(f1, jid, tid), h[:, 0], h[:, 1]
class AS(CS):  # antisymmetric change model: u(a,b) = m(a,b) - m(b,a), so reversed order flips the sign and identical images give u = 0
    def __init__(s):
        super().__init__(); s.emb2 = nn.Embedding(NJ, 32); s.tau = nn.Parameter(torch.zeros(2))
        s.m = nn.Sequential(nn.Linear(DIM * 3 + 32 + 1, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 1))
    def pair(s, x0, x1, jid, tid, yrs):
        f0, f1 = s.feat(x0), s.feat(x1); e = s.emb2(jid); yr = torch.log1p(yrs)[:, None]
        u = (s.m(torch.cat([f0, f1, f1 - f0, e, yr], 1)) - s.m(torch.cat([f1, f0, f0 - f1, e, yr], 1)))[:, 0]
        t = F.softplus(s.tau[tid]) + 0.1
        return s.ord(f0, jid, tid), s.ord(f1, jid, tid), u - t, u   # pg = logit P(increase); dl = signed change score
def as_loss(pg, u, d):  # three-level ordinal (decrease / same / increase) on the antisymmetric score
    t = u - pg
    return F.binary_cross_entropy_with_logits(pg, (d > 0).float()) + F.binary_cross_entropy_with_logits(u + t, (d >= 0).float())
# ---------------- augmentation
def prep(xb): return (xb.float() / 255.0 - 0.5) / 0.25
def aug(x, theta=None):
    B = x.shape[0]
    if theta is None:
        ang = (torch.rand(B, device=x.device) - .5) * 2 * math.radians(7); sc = 1 + (torch.rand(B, device=x.device) - .5) * .14
        tx, ty = [(torch.rand(B, device=x.device) - .5) * .08 for _ in range(2)]; fl = torch.where(torch.rand(B, device=x.device) < .5, -1.0, 1.0)
        theta = torch.stack([torch.stack([fl * sc * torch.cos(ang), -sc * torch.sin(ang), tx], 1), torch.stack([fl * sc * torch.sin(ang), sc * torch.cos(ang), ty], 1)], 1)
    g = F.affine_grid(theta, x.shape, align_corners=False); x = F.grid_sample(x, g, padding_mode="border", align_corners=False)
    c = 1 + (torch.rand(B, 1, 1, 1, device=x.device) - .5) * .2; b = (torch.rand(B, 1, 1, 1, device=x.device) - .5) * .2
    return x * c + b, theta
def jitter(theta, px=1.5 / 64):
    t = theta.clone(); t[:, :, 2] += (torch.rand_like(t[:, :, 2]) - .5) * 2 * px; return t
# ---------------- train / eval
def batches(n, bs, shuffle=True):
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs): yield idx[i:i + bs]
def run_one(run, kind, variant=""):
    tr, va, te = splits(run)
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    Mtr, Mva = M[M.pid.isin(tr)], M[M.pid.isin(va)]
    Ptr, Pva, Pte = P[P.pid.isin(tr)], P[P.pid.isin(va)], P[P.pid.isin(te)]
    model = (PR(use_int=(variant != "nointerval")) if kind == "PR" else AS() if kind == "AS" else CS()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = A.epochs * math.ceil(len(Mtr) / 256); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=max(steps, 1), pct_start=.1)
    ci = torch.tensor(Mtr.idx.values, device=dev); cy = torch.tensor(Mtr.score.values, device=dev); cj = torch.tensor(Mtr.jid.values, device=dev); ct = torch.tensor(Mtr.tid.values, device=dev)
    def pt(Pd):
        return [torch.tensor(Pd[c].values, device=dev) for c in ("idx0", "pidx", "s0", "s1", "jid", "tid")] + [torch.tensor(Pd.days.values / 365.25, device=dev, dtype=torch.float32)]
    ptr = pt(Ptr); lam = 0.0 if variant == "nomono" else 0.1
    best, best_state, hist = 1e9, None, []
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    for ep in range(A.epochs):
        model.train(); t0 = time.time(); pb = list(batches(len(Ptr), 128)) if kind in ("PR", "AS") and len(Ptr) else []
        for k, b in enumerate(batches(len(Mtr), 256)):
            b = torch.tensor(b, device=dev)
            with torch.autocast(**amp):
                x, _ = aug(prep(X[ci[b]][:, None])); loss = ord_loss(model(x, cj[b], ct[b]).float(), cy[b], ct[b])
                if pb:
                    q = torch.tensor(pb[k % len(pb)], device=dev); i0, pi, s0, s1, jj, tt, yr = [v[q] for v in ptr]
                    x0, th = aug(prep(X[i0][:, None])); src = X[torch.tensor(Ptr.idx1.values, device=dev)[q]] if variant == "noalign" else XA[pi]
                    x1, _ = aug(prep(src[:, None]), jitter(th))
                    l0, l1, pg, dl = model.pair(x0, x1, jj, tt, yr)
                    l0, l1, pg, dl = l0.float(), l1.float(), pg.float(), dl.float()
                    e0, e1 = expect(l0, tt), expect(l1, tt); d = (s1 - s0).float()
                    if kind == "AS":  # plus: same image re-augmented must read as no change
                        _, _, pgs, us = model.pair(x0, aug(prep(X[i0][:, None]), jitter(th))[0], jj, tt, yr)
                        loss = loss + ord_loss(l0, s0, tt) + ord_loss(l1, s1, tt) + as_loss(pg, dl, d) + 0.5 * as_loss(pgs.float(), us.float(), torch.zeros_like(d))
                    else:
                        loss = loss + ord_loss(l0, s0, tt) + ord_loss(l1, s1, tt) + F.binary_cross_entropy_with_logits(pg, (d > 0).float()) \
                            + 0.5 * F.smooth_l1_loss(dl, d) + lam * F.relu(e0 - e1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        vl = evaluate(model, kind, Mva, Pva, variant, loss_only=True)
        hist.append(dict(ep=ep, val=vl, sec=round(time.time() - t0, 1))); print(run, kind, variant, hist[-1], flush=True)
        if vl < best: best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    cp, pp = evaluate(model, kind, M[M.pid.isin(te)], Pte, variant)
    if A.probe and kind in ("PR", "AS") and len(Pte):  # order-reversal and identical-image probes
        model.eval(); out = []
        with torch.no_grad():
            for b in batches(len(Pte), 512, False):
                r = Pte.iloc[b]; x0 = prep(X[torch.tensor(r.idx0.values, device=dev)][:, None]); x1 = prep(XA[torch.tensor(r.pidx.values, device=dev)][:, None])
                jj = torch.tensor(r.jid.values, device=dev); tt = torch.tensor(r.tid.values, device=dev); yr = torch.tensor(r.days.values / 365.25, device=dev, dtype=torch.float32)
                res = {"pidx": r.pidx.values}
                for nm, (a, c) in {"fwd": (x0, x1), "rev": (x1, x0), "same0": (x0, x0), "same1": (x1, x1)}.items():
                    _, _, pg, dl = [v.float() for v in model.pair(a, c, jj, tt, yr)]
                    res[f"prog_{nm}"] = torch.sigmoid(pg).numpy(force=True); res[f"delta_{nm}"] = dl.numpy(force=True)
                out.append(pd.DataFrame(res))
        os.makedirs("results_probe", exist_ok=True); pd.concat(out).to_csv(f"results_probe/{run}" + ("_AS" if kind == "AS" else "") + TAG + "_probe.csv", index=False)
    return cp, pp, dict(run=run, kind=kind, variant=variant, n_train=len(Mtr), n_test=int(M.pid.isin(te).sum()), pairs_train=len(Ptr), pairs_test=len(Pte),
                        pretrained=model.pre, best_val=best, hist=hist)
@torch.no_grad()
def evaluate(model, kind, Md, Pd, variant, loss_only=False):
    model.eval(); L, n, cps, pps = 0.0, 0, [], []
    for b in batches(len(Md), 512, False):
        r = Md.iloc[b]; x = prep(X[torch.tensor(r.idx.values, device=dev)][:, None]); jj = torch.tensor(r.jid.values, device=dev); tt = torch.tensor(r.tid.values, device=dev)
        lg = model(x, jj, tt).float(); y = torch.tensor(r.score.values, device=dev)
        L += ord_loss(lg, y, tt).item() * len(b); n += len(b)
        if not loss_only: cps.append(pd.DataFrame(dict(idx=r.idx.values, pred=expect(lg, tt).numpy(force=True))))
    if kind in ("PR", "AS") and len(Pd):
        for b in batches(len(Pd), 512, False):
            r = Pd.iloc[b]; x0 = prep(X[torch.tensor(r.idx0.values, device=dev)][:, None])
            src = X[torch.tensor(r.idx1.values, device=dev)] if variant == "noalign" else XA[torch.tensor(r.pidx.values, device=dev)]
            x1 = prep(src[:, None]); jj = torch.tensor(r.jid.values, device=dev); tt = torch.tensor(r.tid.values, device=dev)
            yr = torch.tensor(r.days.values / 365.25, device=dev, dtype=torch.float32)
            l0, l1, pg, dl = [v.float() for v in model.pair(x0, x1, jj, tt, yr)]
            d = torch.tensor((r.s1 - r.s0).values, device=dev).float()
            L += (as_loss(pg, dl, d).item() if kind == "AS" else F.binary_cross_entropy_with_logits(pg, (d > 0).float()).item() + 0.5 * F.smooth_l1_loss(dl, d).item()) * len(b); n += len(b)
            if not loss_only: pps.append(pd.DataFrame(dict(pidx=r.pidx.values, pr_prog=torch.sigmoid(pg).numpy(force=True), pr_delta=dl.numpy(force=True),
                                                         pr_e0=expect(l0, tt).numpy(force=True), pr_e1=expect(l1, tt).numpy(force=True))))
    if loss_only: return L / max(n, 1)
    return (pd.concat(cps) if cps else pd.DataFrame()), (pd.concat(pps) if pps else pd.DataFrame())
RUNS = ["cv0", "cv1", "cv2", "cv3", "cv4", "official", "loco_HMCRD", "loco_other"]
if A.runs: RUNS = A.runs.split(",")
if A.smoke: RUNS = ["cv0"]
KINDS = A.kinds.split(",")
tasks = [(r, k, "") for k in KINDS for r in RUNS]
if A.probe: tasks = [(r, k, "") for k in KINDS if k != "CS" for r in RUNS]
if A.ablations and not A.smoke: tasks += [(r, "PR", v) for v in ("noalign", "nointerval", "nomono") for r in RUNS if r.startswith("cv")]
for run, kind, variant in tasks:
    name = f"{run}_{kind}" + (f"_{variant}" if variant else "") + ("" if A.arch == "resnet18" and A.seed == 0 else f"_a{A.arch}_s{A.seed}") + TAG; od =("results_smoke" if A.smoke else "results_probe" if A.probe else "results") + f"/runs/{name}"
    if os.path.exists(od + "/log.json") and not A.smoke: print("skip done", name); continue
    os.makedirs(od, exist_ok=True); t0 = time.time()
    cp, pp, log = run_one(run, kind, variant); log["minutes"] = round((time.time() - t0) / 60, 1)
    cp.to_csv(od + "/crops_pred.csv", index=False); pp.to_csv(od + "/pairs_pred.csv", index=False); json.dump(log, open(od + "/log.json", "w"), indent=1)
    print("DONE", name, log["minutes"], "min", flush=True)
print("TRAIN_OK")
