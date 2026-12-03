"""Build joint crops and consecutive-visit pairs from RAM-H1200-v1.
Inputs : data/H1200/Segmentation/<split>/*.bmp (full hands)
         data/H1200/SvdH_Scoring/{SvdH_BE_Scoring,SvdH_JSN_Scoring}/<split>/_annotations_*_joint_detection.coco.json and _annotation_*_scores.json
Outputs: proc/crops.npy (N,128,128) uint8 ; proc/meta.csv (one row per crop) ;
         proc/aligned1.npy (P,128,128) uint8 = later-visit crop aligned to earlier one ; proc/pairs.csv (one row per joint pair)
Usage  : python scripts/04_prepare.py [--smoke]"""
import os, sys, json, glob, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
SMOKE = "--smoke" in sys.argv
R = int(os.environ.get("RA_RES", "128")); PAD = 0.15; OUT = os.environ.get("RA_PROC", "proc")
os.makedirs(OUT, exist_ok=True)
paths = {os.path.basename(p): p for p in glob.glob("data/H1200/Segmentation/*/*.bmp")}
print("full images", len(paths), flush=True)
def load(p):
    im = Image.open(p)
    a = np.array(im)
    if a.ndim == 3: a = np.array(im.convert("L"))
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
def parse(n):
    p = os.path.basename(n).replace(".bmp", "").split("_")
    return dict(centre=p[1], pid=p[0] + "_" + p[1] + "_" + p[2], date=p[3], side=p[-1])
def crop(a, box, pad=PAD):
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + 2 * pad)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2)); s = max(int(round(s)), 2)
    H, W = a.shape
    big = np.zeros((s, s), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if xb > xa and yb > ya: big[ya - y0:yb - y0, xa - x0:xb - x0] = a[ya:yb, xa:xb]
    return np.array(Image.fromarray(big).resize((R, R), Image.BILINEAR))
rows, crops = [], []
cache = {}
for task, tag in (("SvdH_BE_Scoring", "BE"), ("SvdH_JSN_Scoring", "JSN")):
    for split in ("train", "val", "test"):
        d = f"data/H1200/SvdH_Scoring/{task}/{split}"
        det = glob.glob(d + "/*joint_detection*.json"); sc = glob.glob(d + "/*scores*.json")
        if not det or not sc: print("MISSING", d, det, sc, flush=True); continue
        coco = json.load(open(det[0])); scores = json.load(open(sc[0]))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        imgs = {i["id"]: i["file_name"] for i in coco["images"]}
        anns = {}
        for a in coco["annotations"]:
            k = (a["image_id"], a["category_id"])
            if k not in anns or a["bbox"][2] * a["bbox"][3] > anns[k][2] * anns[k][3]: anns[k] = a["bbox"]
        miss = 0
        for (iid, cid), box in anns.items():
            fn = os.path.basename(imgs[iid]); jname = cats[cid]
            s = scores.get(fn) or scores.get(fn.replace(".bmp", "")) or {}
            key = next((k for k in s if k == f"{tag}_{jname}" or k.endswith("_" + jname)), None)
            if key is None or fn not in paths: miss += 1; continue
            if SMOKE and len(cache) >= 40 and fn not in cache: continue
            if fn not in cache:
                if len(cache) > 300 and not SMOKE: cache.clear()
                cache[fn] = load(paths[fn])
            crops.append(crop(cache[fn], box))
            m = parse(fn)
            rows.append(dict(idx=len(rows), image=fn, task=tag, joint=jname, score=int(s[key]), split=split, box=json.dumps(box), **m))
        print(task, split, "crops so far", len(rows), "unmatched", miss, "cats", sorted(set(cats.values())), flush=True)
meta = pd.DataFrame(rows)
X = np.stack(crops); np.save(f"{OUT}/crops.npy", X); meta.to_csv(f"{OUT}/meta.csv", index=False)
print("crops", X.shape, meta.groupby(["task", "split"]).size().to_dict(), flush=True)
print("score distribution", meta.groupby("task").score.value_counts().sort_index().to_dict(), flush=True)
def phase_shift(a, b, lim=16 * R // 128):
    fa = np.fft.fft2(a - a.mean()); fb = np.fft.fft2(b - b.mean())
    c = fa * np.conj(fb); r = np.fft.ifft2(c / (np.abs(c) + 1e-6)).real
    dy, dx = np.unravel_index(np.argmax(r), r.shape)
    dy = dy - R if dy > R // 2 else dy; dx = dx - R if dx > R // 2 else dx
    return (int(dy), int(dx)) if abs(dy) <= lim and abs(dx) <= lim else (0, 0)
pairs, al = [], []
for (pid, side, task, joint), g in meta.groupby(["pid", "side", "task", "joint"]):
    g = g.sort_values("date")
    for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
        dd = (pd.Timestamp(str(b.date)) - pd.Timestamp(str(a.date))).days
        if dd <= 0: continue
        x0 = X[a.idx].astype(np.float32); x1 = X[b.idx].astype(np.float32)
        dy, dx = phase_shift(x0, x1)
        al.append(np.clip(ndimage.shift(x1, (dy, dx), mode="nearest", order=1), 0, 255).astype(np.uint8))
        pairs.append(dict(pidx=len(pairs), idx0=int(a.idx), idx1=int(b.idx), pid=pid, side=side, task=task, joint=joint, centre=a.centre,
                          split=a.split, s0=int(a.score), s1=int(b.score), delta=int(b.score - a.score), days=int(dd), shift_y=dy, shift_x=dx,
                          img0=a.image, img1=b.image))
P = pd.DataFrame(pairs); P.to_csv(f"{OUT}/pairs.csv", index=False)
np.save(f"{OUT}/aligned1.npy", np.stack(al) if al else np.zeros((0, R, R), np.uint8))
print("pairs", len(P), "by task", P.groupby("task").size().to_dict() if len(P) else {})
for t, g in P.groupby("task"):
    print(t, "delta>0", int((g.delta > 0).sum()), "delta<0", int((g.delta < 0).sum()), "zero", int((g.delta == 0).sum()),
          "hand-pairs", g.groupby(["img0", "img1"]).ngroups, "prog by centre", g[g.delta > 0].centre.value_counts().to_dict(), flush=True)
print("PREPARE_OK")
