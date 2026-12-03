"""Download RAM-W600 and RAM-H1200-v1 (gated; a Hugging Face read token for the gated datasets must be in ~/.cache/huggingface/token) and audit
the longitudinal structure. Writes results/audit.txt, results/h1200_pairs.csv."""
import os, sys, json, glob, collections, statistics, csv
from datetime import date
os.makedirs("results", exist_ok=True); os.makedirs("data", exist_ok=True)
tok = os.path.expanduser("~/.cache/huggingface/token")
if not os.path.exists(tok) and not os.environ.get("HF_TOKEN"):
    sys.exit("NO_TOKEN: put a read-only Hugging Face token in ~/.cache/huggingface/token first")
from huggingface_hub import snapshot_download
PAT = {"TokyoTechMagicYang/RAM-H1200-v1": ["Segmentation/*", "SvdH_Scoring/*/*/*.json", "Metadata.xlsx", "README.md"],
       "TokyoTechMagicYang/RAM-W600": ["JointLocationDetection/*", "SvdHBEScoreClassification/*.json", "BoneSegmentation/images/*", "Metadata.xlsx", "README.md"]}
for repo, d in (("TokyoTechMagicYang/RAM-H1200-v1", "data/H1200"), ("TokyoTechMagicYang/RAM-W600", "data/W600")):
    import time
    for attempt in range(40):  # HF free tier: 1000 API calls / 5 min; resume after a pause
        try:
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=d, max_workers=4, allow_patterns=PAT[repo]); break
        except Exception as e:
            print("attempt", attempt, type(e).__name__, str(e)[:120], flush=True); time.sleep(330)
    else:
        sys.exit("download failed after retries")
    print("downloaded", repo, flush=True)
out = []
def parse(n):
    p = os.path.basename(n).replace(".bmp", "").split("_")
    return dict(centre=p[0] + "_" + p[1], pid=p[0] + "_" + p[1] + "_" + p[2], date=p[3], img=p[4], side=p[5])
scores = {}
for task, key in (("SvdH_BE_Scoring", "be"), ("SvdH_JSN_Scoring", "jsn")):
    for f in glob.glob(f"data/H1200/SvdH_Scoring/{task}/*/_annotation_*_scores.json"):
        split = os.path.basename(os.path.dirname(f))
        for img, js in json.load(open(f)).items():
            s = scores.setdefault(img, {"split": split}); s[key] = js
out.append(f"H1200 scored images: {len(scores)}")
rows = []; by = collections.defaultdict(list)
for img in scores:
    m = parse(img); by[(m["pid"], m["side"])].append((m["date"], img))
dec = collections.Counter(); tot = collections.Counter()
for (pid, side), v in by.items():
    v.sort()
    for (d0, i0), (d1, i1) in zip(v, v[1:]):
        dd = (date(int(d1[:4]), int(d1[4:6]), int(d1[6:])) - date(int(d0[:4]), int(d0[4:6]), int(d0[6:]))).days
        a, b = scores[i0], scores[i1]
        for key in ("be", "jsn"):
            for j, s0 in a.get(key, {}).items():
                s1 = b.get(key, {}).get(j)
                if s1 is None: continue
                tot[key] += 1; dec[key] += s1 < s0
                rows.append(dict(pid=pid, side=side, centre=parse(i0)["centre"], split=a["split"], joint=j, kind=key, s0=s0, s1=s1, delta=s1 - s0, days=dd, img0=i0, img1=i1))
with open("results/h1200_pairs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for key in ("be", "jsn"):
    d = [r["delta"] for r in rows if r["kind"] == key]
    out.append(f"{key}: joint-pairs {tot[key]}, increases {sum(x > 0 for x in d)}, decreases {dec[key]} ({100*dec[key]/max(tot[key],1):.1f}%), zero {sum(x == 0 for x in d)}")
hp = collections.defaultdict(int)
for r in rows: hp[(r["img0"], r["img1"], r["kind"])] += r["delta"]
for key in ("be", "jsn"):
    v = [x for k, x in hp.items() if k[2] == key]
    out.append(f"{key}: hand-pairs {len(v)}, hand delta>0 {sum(x > 0 for x in v)}, <0 {sum(x < 0 for x in v)}, median {statistics.median(v) if v else None}")
out.append("BE joint-pairs by centre/split: " + str(dict(collections.Counter((r["centre"], r["split"]) for r in rows if r["kind"] == "be"))))
out.append(f"W600 bmp files: {len(glob.glob('data/W600/**/*.bmp', recursive=True))}; json: {glob.glob('data/W600/SvdHBEScoreClassification/*.json')}")
try:
    import pandas as pd
    for f in ("data/W600/Metadata.xlsx", "data/H1200/Metadata.xlsx"):
        for sh, df in pd.read_excel(f, sheet_name=None).items():
            out.append(f"{f} [{sh}] {df.shape} cols={list(df.columns)[:25]}")
except Exception as e:
    out.append(f"metadata read error {e}")
open("results/audit.txt", "w").write("\n".join(out)); print("\n".join(out))
