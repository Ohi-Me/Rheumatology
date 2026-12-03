"""Complete the RAM-H1200-v1 download file by file (bulk snapshot skipped some files after HF rate limits).
Lists the repo once, downloads every missing Segmentation/* file and SvdH_Scoring JSON, verifies 1200 hand images."""
import os, sys, time, glob
from huggingface_hub import hf_hub_download, HfApi
REPO = "TokyoTechMagicYang/RAM-H1200-v1"; D = "data/H1200"
files = HfApi().list_repo_files(REPO, repo_type="dataset")
need = [f for f in files if f.startswith("Segmentation/") or (f.startswith("SvdH_Scoring/") and f.endswith(".json"))]
miss = [f for f in need if not os.path.exists(os.path.join(D, f))]
print("needed", len(need), "missing", len(miss), flush=True)
for i, p in enumerate(miss):
    for k in range(12):
        try:
            hf_hub_download(REPO, p, repo_type="dataset", local_dir=D); break
        except Exception as e:
            print("retry", p, type(e).__name__, str(e)[:90], flush=True); time.sleep(min(60 * (k + 1), 330))
    else: sys.exit("FAILED " + p)
    if i % 50 == 0: print("fetched", i + 1, "/", len(miss), flush=True)
    time.sleep(0.4)  # stay under 1000 API calls / 5 min
n = len(glob.glob(D + "/Segmentation/*/*.bmp")); print("full hand images", n)
if n < 1200: sys.exit("missing images: %d" % n)
print("FETCH_OK")
