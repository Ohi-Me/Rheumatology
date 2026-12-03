# Reader noise in longitudinal radiographic labels for rheumatoid arthritis

Code and results for a study of whether joint-level Sharp/van der Heijde (SvdH) labels in open longitudinal hand and wrist radiograph datasets (RAM-H1200 and RAM-W600) can serve as a reference standard for radiographic progression in rheumatoid arthritis, and how deep-learning progression models behave when they are evaluated against those labels.

## Main findings

- **Labelled change behaves like reader noise.** Decreases are almost as frequent as increases (RAM-H1200 erosion 10.9% vs 12.0%; RAM-W600 4.5% vs 4.7%), neither depends on follow-up time, and 65% of RAM-W600 increases revert at the next study.
- **A latent-trajectory (hidden Markov) model requires reader error.** Models without reader error fit far worse (BIC difference 170–994). Estimated reader misclassification is 6.5–13.2% of readings, and only 25–32% of labelled increases correspond to true progression.
- **A paired model looks better for the wrong reason.** It outperforms differencing of cross-sectional scores (AUROC +0.087 erosion, +0.123 narrowing) but ranks later decreases almost as highly as increases and barely reacts to image order. When order consistency is enforced, the advantage disappears.
- **Images carry a weak time signal that the labels lack.** The order-consistent change score rises with follow-up time (Spearman about 0.05); labelled change does not (0.001).

Full numerical results are in `results/*.md`; figures are in `results/fig/`.

## Repository layout

| Path | Content |
|---|---|
| `scripts/` | Analysis code, numbered in run order |
| `run_pipeline.sh` | Runs every step in order |
| `results/` | Reports (`*.md`), metrics, model predictions, simulation grids and figures |
| `results_probe/` | Order-reversal probes and order-consistent model predictions |
| `DATA.md` | How to obtain the datasets, and a description of the derived files |

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `03_download_audit.py`, `03b_fetch_json.py` | Download the gated datasets and audit the longitudinal structure |
| 2 | `04_prepare.py` | Joint crops (128 px, or 224 px with `RA_RES=224`), consecutive-visit pairs and phase-correlation alignment |
| 3 | `05_train.py` | Cross-sectional (CS), paired (PR) and order-consistent (AS, `--kinds AS`) models; CV, official and leave-centre-out runs; ablations, seeds, encoders and order probes |
| 4 | `06_analyse.py` | Metrics with patient-clustered bootstrap confidence intervals |
| 5 | `07_noise_checks.py`, `08_probe.py` | Stress tests: direction test, baseline residual, confirmed and time-consistent references, order probes |
| 6 | `09_inspect.py`, `10_sim_stats.py` | Label-file inspection; known-truth simulation and GEE statistics |
| 7 | `11_robust.py`, `12_as_eval.py` | Robustness summary; order-consistent model evaluation and label-free time checks |
| 8 | `13_w600_noise.py`, `14_instability.py` | External replication in RAM-W600; label-instability analysis |
| 9 | `15_hmm.py` | Latent-trajectory model, posterior progression reference and trial sample-size simulation |
| 10 | `16_res_eval.py`, `17_figures.py` | 128 vs 224 px comparison; figures |
| 11 | `21_ra_only.py` | Sensitivity analysis restricted to patients with RA |

## Running

```bash
conda create -n ra-progression python=3.11 && conda activate ra-progression
pip install -r requirements.txt
# accept the dataset terms and store a Hugging Face read token first (see DATA.md)
bash run_pipeline.sh
```

Each step can also be run on its own with the corresponding `python` line in `run_pipeline.sh`.

## Licence

Code: MIT (see `LICENSE`). Derived data in `results/` and `results_probe/`: CC BY-NC-SA 4.0, following the source datasets.

## Author

Rohit Kumar, Centre for Artificial Intelligence, Dr B R Ambedkar National Institute of Technology Jalandhar, India.
