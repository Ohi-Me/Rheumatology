# Data

This repository does not redistribute any radiographs or original labels. The analyses use two public datasets.

| Dataset | Content used here | Source | Licence |
|---|---|---|---|
| RAM-H1200, version 1 | 1,200 hand radiographs from five Japanese sources; joint bounding boxes; consensus joint-level Sharp/van der Heijde scores for bone erosion (16 joints, grades 0–3 and 5) and joint space narrowing (15 joints, grades 0–4); anonymised patient identifier and per-patient shifted acquisition dates in the file names | https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1 | CC BY-NC-SA 4.0 |
| RAM-W600 | Consensus wrist erosion scores (six joints per hand), joint locations, metadata with study dates in days, institution and RA status | https://huggingface.co/datasets/TokyoTechMagicYang/RAM-W600 | CC BY-NC-SA 4.0 |

Both datasets are gated on Hugging Face. To reproduce the analyses:

1. Accept the terms of each dataset on its Hugging Face page.
2. Create a read-only access token in your Hugging Face account and store it in `~/.cache/huggingface/token` (or set `HF_TOKEN`).
3. Run `python scripts/03_download_audit.py` (the first step of `run_pipeline.sh`), which downloads only the files needed into `data/H1200` and `data/W600` and audits the longitudinal structure.

## Derived data in this repository

The files in `results/` and `results_probe/` are derived from these datasets and are shared under the same licence (CC BY-NC-SA 4.0).

| File | Content |
|---|---|
| `results/runs/<run>/crops_pred.csv` | Out-of-fold cross-sectional predictions per joint image (`idx`, `pred`) |
| `results/runs/<run>/pairs_pred.csv` | Paired-model predictions per joint pair (`pidx`, `pr_prog`, `pr_delta`, `pr_e0`, `pr_e1`) |
| `results_probe/runs/<run>_AS[_r224]/pairs_pred.csv` | Order-consistent model predictions (same columns; `pr_delta` is the antisymmetric change score) |
| `results_probe/*_probe.csv` | Order-reversal and identical-image probe outputs |
| `results/hmm_posterior.csv` | Posterior probability of true progression for every consecutive joint pair (`ds`, `task`, `pid`, `idx0`, `idx1`, `s0`, `s1`, `years`, `p_true_up`) |
| `results/sim_grid_*.csv` | Known-truth simulation grid (true progression rate × reading-error rate) |
| `results/metrics_*.csv` | Joint- and hand-level metrics |

Run names: `cv0`–`cv4` are the five patient-grouped cross-validation folds, `official` is the dataset's own split, and `loco_HMCRD` and `loco_other` are the two leave-centre-out directions. Suffixes mark ablations (`_noalign`, `_nointerval`, `_nomono`), robustness runs (`_a<encoder>_s<seed>`) and 224-pixel inputs (`_r224`).

Joint and pair indices (`idx`, `pidx`) refer to the files `proc/meta.csv` and `proc/pairs.csv` created by `scripts/04_prepare.py` from the downloaded data.
