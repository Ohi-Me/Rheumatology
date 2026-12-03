#!/usr/bin/env bash
# Runs the full analysis in order from the repository root:  bash run_pipeline.sh
# Requires the Python environment in requirements.txt and access to the datasets (see DATA.md).
set -euo pipefail
mkdir -p logs
run() { echo ">> $*"; "$@" 2>&1 | tee -a logs/pipeline.log; }

# 1. Data
run python scripts/03_download_audit.py
run python scripts/03b_fetch_json.py
run python scripts/04_prepare.py

# 2. Cross-sectional (CS) and paired (PR) models: all splits and ablations
run python scripts/05_train.py
run python scripts/05_train.py --probe --runs cv0,cv1,cv2,cv3,cv4 --ablations 0
run python scripts/08_probe.py
run python scripts/06_analyse.py

# 3. Label analyses and stress tests
run python scripts/07_noise_checks.py
run python scripts/10_sim_stats.py

# 4. Robustness: further seeds and EfficientNet-B0
R=cv0,cv1,cv2,cv3,cv4
run python scripts/05_train.py --runs $R --ablations 0 --seed 1
run python scripts/05_train.py --runs $R --ablations 0 --seed 2
run python scripts/05_train.py --runs $R --ablations 0 --arch efficientnet_b0
run python scripts/11_robust.py

# 5. Order-consistent (AS) model and label-free checks
run python scripts/05_train.py --probe --kinds AS --ablations 0 --runs cv0,cv1,cv2,cv3,cv4,official,loco_HMCRD,loco_other
run python scripts/12_as_eval.py

# 6. RAM-W600 replication, label instability, latent-trajectory model
run python scripts/09_inspect.py
run python scripts/13_w600_noise.py
run python scripts/14_instability.py
HMM_BOOT=40 run python scripts/15_hmm.py

# 7. Input resolution (224 px)
RA_RES=224 RA_PROC=proc224 run python scripts/04_prepare.py
RA_PROC=proc224 RA_TAG=_r224 run python scripts/05_train.py --kinds CS --ablations 0 --runs $R
RA_PROC=proc224 RA_TAG=_r224 run python scripts/05_train.py --kinds AS --probe --ablations 0 --runs $R
run python scripts/16_res_eval.py

# 8. Figures
run python scripts/17_figures.py

# 9. Sensitivity analysis: patients with RA only
run python scripts/21_ra_only.py
