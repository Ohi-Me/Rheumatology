# PROG-RA overnight results

Generated 2026-12-03 08:55. All numbers are from automated runs; check before use.

## 1. Data and reference-standard audit

| Task | Joint pairs | Δ>0 | Δ<0 (score decreased) | Δ=0 | Hand pairs | Patients |
|---|---|---|---|---|---|---|
| BE | 9760 | 1175 (12.0%) | 1066 (10.9%) | 7519 | 610 | 122 |
| JSN | 9150 | 759 (8.3%) | 712 (7.8%) | 7679 | 614 | 122 |

Score decreases by centre (share of joint pairs): HMCRD: 10.7% of 8029, HU2: 7.5% of 558, SARC: 8.4% of 8649, SCGH: 8.9% of 1674

Interval (days) median [IQR]: 342 [204-489]

## 2. Joint-level progression detection (Δ>0), AUROC [patient-clustered 95% bootstrap CI]

Scores compared: **CS-diff** = cross-sectional model, later minus earlier expected score (current practice); **PR-prog** = paired model progression probability; **PR-delta** = paired model predicted change; Time-only = interval length.

| Evaluation | Task | n pairs (events) | CS-diff | PR-prog | PR-delta | Time-only | PR-prog minus CS-diff |
|---|---|---|---|---|---|---|---|
| CV (5 folds pooled) | BE | 9760 (1175) | 0.536 [0.511, 0.560] | 0.623 [0.601, 0.647] | 0.565 [0.539, 0.591] | 0.514 [0.484, 0.543] | 0.087 [0.059, 0.120] |
| CV (5 folds pooled) | JSN | 9150 (759) | 0.595 [0.556, 0.631] | 0.717 [0.683, 0.747] | 0.589 [0.549, 0.626] | 0.510 [0.467, 0.546] | 0.123 [0.089, 0.154] |
| Official split | BE | 992 (152) | 0.542 [0.431, 0.603] | 0.573 [0.524, 0.657] | 0.482 [0.450, 0.565] | 0.555 [0.451, 0.638] | 0.031 [-0.020, 0.205] |
| Official split | JSN | 930 (83) | 0.623 [0.522, 0.680] | 0.783 [0.711, 0.798] | 0.588 [0.467, 0.695] | 0.634 [0.414, 0.675] | 0.160 [0.096, 0.251] |
| Leave-centre-out: train HMCRD | BE | 5616 (612) | 0.518 [0.480, 0.553] | 0.593 [0.562, 0.629] | 0.529 [0.500, 0.562] | 0.484 [0.443, 0.521] | 0.076 [0.042, 0.117] |
| Leave-centre-out: train HMCRD | JSN | 5265 (431) | 0.606 [0.564, 0.642] | 0.657 [0.621, 0.694] | 0.577 [0.533, 0.622] | 0.475 [0.429, 0.518] | 0.051 [0.014, 0.092] |
| Leave-centre-out: test HMCRD | BE | 4144 (563) | 0.552 [0.522, 0.582] | 0.607 [0.582, 0.634] | 0.546 [0.519, 0.574] | 0.523 [0.474, 0.568] | 0.055 [0.016, 0.095] |
| Leave-centre-out: test HMCRD | JSN | 3885 (328) | 0.620 [0.564, 0.676] | 0.714 [0.674, 0.758] | 0.565 [0.518, 0.613] | 0.554 [0.497, 0.606] | 0.093 [0.048, 0.136] |

Same comparison after removing pairs whose reference score decreased (likely reader noise): see `metrics_progression.csv` columns diff_nodecrease*.

## 3. Hand-level change (sum over joints)

| Evaluation | Task | Model | Hands | Spearman | MAE | Bias | 95% LoA ± | AUROC progressor |
|---|---|---|---|---|---|---|---|---|
| CV (5 folds pooled) | BE | cs | 610 | 0.096 | 2.45 | -0.27 | 7.40 | 0.531 |
| CV (5 folds pooled) | BE | pr | 610 | 0.049 | 2.38 | -0.11 | 7.00 | 0.540 |
| CV (5 folds pooled) | JSN | cs | 614 | 0.081 | 1.96 | -0.05 | 5.89 | 0.544 |
| CV (5 folds pooled) | JSN | pr | 614 | 0.096 | 1.86 | 0.19 | 5.42 | 0.565 |
| Official split | BE | cs | 62 | 0.354 | 2.26 | -0.68 | 6.19 | 0.645 |
| Official split | BE | pr | 62 | 0.427 | 2.21 | -0.29 | 5.78 | 0.677 |
| Official split | JSN | cs | 62 | 0.245 | 1.98 | -0.10 | 5.37 | 0.627 |
| Official split | JSN | pr | 62 | 0.152 | 2.00 | 0.29 | 5.26 | 0.601 |
| Leave-centre-out: train HMCRD | BE | cs | 351 | 0.062 | 2.15 | -0.18 | 6.27 | 0.534 |
| Leave-centre-out: train HMCRD | BE | pr | 351 | 0.044 | 2.19 | 0.74 | 5.68 | 0.516 |
| Leave-centre-out: train HMCRD | JSN | cs | 354 | 0.172 | 1.82 | -0.15 | 5.38 | 0.596 |
| Leave-centre-out: train HMCRD | JSN | pr | 354 | 0.099 | 1.92 | 0.64 | 4.95 | 0.554 |
| Leave-centre-out: test HMCRD | BE | cs | 259 | 0.065 | 2.95 | -0.14 | 8.78 | 0.514 |
| Leave-centre-out: test HMCRD | BE | pr | 259 | 0.073 | 2.94 | 0.27 | 8.55 | 0.513 |
| Leave-centre-out: test HMCRD | JSN | cs | 260 | 0.054 | 2.06 | 0.16 | 6.17 | 0.519 |
| Leave-centre-out: test HMCRD | JSN | pr | 260 | -0.056 | 2.22 | 0.35 | 6.62 | 0.453 |

## 4. Ablations of the paired model (CV pooled), joint-level AUROC

| Variant | Task | PR-prog AUROC |
|---|---|---|
| full | BE | 0.623 [0.600, 0.648] |
| full | JSN | 0.717 [0.685, 0.748] |
| noalign | BE | 0.620 [0.598, 0.645] |
| noalign | JSN | 0.711 [0.680, 0.740] |
| nointerval | BE | 0.633 [0.613, 0.657] |
| nointerval | JSN | 0.708 [0.678, 0.738] |
| nomono | BE | 0.626 [0.606, 0.649] |
| nomono | JSN | 0.715 [0.681, 0.748] |

## 5. Cross-sectional scoring agreement (CS model, CV pooled)

| Task | Crops | MAE | Quadratic κ | BE/JSN>0 AUROC |
|---|---|---|---|---|
| BE | 19200 | 0.398 | 0.424 | 0.731 |
| JSN | 18000 | 0.360 | 0.541 | 0.798 |

## 6. Reference-noise ceiling (rough)

- BE: decreases 10.9% vs increases 12.0%. If decreases are pure symmetric reader noise, about 91% of reference 'progressions' could be noise, which caps achievable AUROC well below 1.
- JSN: decreases 7.8% vs increases 8.3%. If decreases are pure symmetric reader noise, about 94% of reference 'progressions' could be noise, which caps achievable AUROC well below 1.

## 7. Run log

| Run | Minutes | Train crops | Test crops | Train pairs | Test pairs | Pretrained | Best val loss |
|---|---|---|---|---|---|---|---|
| cv0_CS | 1.4 | 27962 | 7068 | 14880 | 3317 | True | 0.8582 |
| cv0_PR | 2.8 | 27962 | 7068 | 14880 | 3317 | True | 0.7524 |
| cv0_PR_noalign | 2.8 | 27962 | 7068 | 14880 | 3317 | True | 0.7599 |
| cv0_PR_nointerval | 2.8 | 27962 | 7068 | 14880 | 3317 | True | 0.7685 |
| cv0_PR_nomono | 2.8 | 27962 | 7068 | 14880 | 3317 | True | 0.7625 |
| cv1_CS | 1.3 | 26815 | 8246 | 13609 | 4619 | True | 0.7713 |
| cv1_PR | 2.7 | 26815 | 8246 | 13609 | 4619 | True | 0.6890 |
| cv1_PR_noalign | 2.7 | 26815 | 8246 | 13609 | 4619 | True | 0.6713 |
| cv1_PR_nointerval | 2.7 | 26815 | 8246 | 13609 | 4619 | True | 0.6805 |
| cv1_PR_nomono | 2.6 | 26815 | 8246 | 13609 | 4619 | True | 0.6765 |
| cv2_CS | 1.3 | 26443 | 7781 | 13268 | 4061 | True | 0.9083 |
| cv2_PR | 2.7 | 26443 | 7781 | 13268 | 4061 | True | 0.7296 |
| cv2_PR_noalign | 2.7 | 26443 | 7781 | 13268 | 4061 | True | 0.7235 |
| cv2_PR_nointerval | 2.7 | 26443 | 7781 | 13268 | 4061 | True | 0.7206 |
| cv2_PR_nomono | 2.7 | 26443 | 7781 | 13268 | 4061 | True | 0.7297 |
| cv3_CS | 1.4 | 28365 | 5890 | 15066 | 2325 | True | 0.9563 |
| cv3_PR | 2.9 | 28365 | 5890 | 15066 | 2325 | True | 0.8191 |
| cv3_PR_noalign | 2.8 | 28365 | 5890 | 15066 | 2325 | True | 0.8149 |
| cv3_PR_nointerval | 2.8 | 28365 | 5890 | 15066 | 2325 | True | 0.8034 |
| cv3_PR_nomono | 2.8 | 28365 | 5890 | 15066 | 2325 | True | 0.8171 |
| cv4_CS | 1.3 | 26381 | 8215 | 13268 | 4588 | True | 0.7637 |
| cv4_PR | 2.7 | 26381 | 8215 | 13268 | 4588 | True | 0.6622 |
| cv4_PR_noalign | 2.6 | 26381 | 8215 | 13268 | 4588 | True | 0.6644 |
| cv4_PR_nointerval | 2.6 | 26381 | 8215 | 13268 | 4588 | True | 0.6572 |
| cv4_PR_nomono | 2.6 | 26381 | 8215 | 13268 | 4588 | True | 0.6536 |
| loco_HMCRD_CS | 1.0 | 19530 | 15872 | 7471 | 10881 | True | 0.8189 |
| loco_HMCRD_PR | 2.0 | 19530 | 15872 | 7471 | 10881 | True | 0.7850 |
| loco_other_CS | 0.8 | 14632 | 21328 | 10137 | 8029 | True | 0.7448 |
| loco_other_PR | 1.5 | 14632 | 21328 | 10137 | 8029 | True | 0.5767 |
| official_CS | 1.3 | 24583 | 8277 | 14973 | 1922 | True | 0.8456 |
| official_PR | 2.6 | 24583 | 8277 | 14973 | 1922 | True | 0.7028 |

Pre-registered decision rule (protocol): H1 met if PR-prog minus CS-diff AUROC ≥ 0.05 with CI excluding 0 (CV pooled). Otherwise report as a negative result.