# Antisymmetric noise-aware change model (AS) and label-free checks

AS: change score u(a,b) = m(a,b) - m(b,a) (reversal flips sign, identical images give 0), trained on decrease/same/increase plus re-augmented identical pairs as 'no change'. Patient-clustered bootstrap 95% CI.

## 1. 5-fold CV: AUROC for labelled increase and for labelled decrease (lower decrease-AUROC = less reader-noise mimicry)

| Task | Method | AUROC increase | AUROC decrease (reversed score) |
|---|---|---|---|
| BE | CS-diff | 0.536 [0.511, 0.561] | 0.514 [0.491, 0.537] |
| BE | PR-prog | 0.623 [0.599, 0.648] | 0.397 [0.375, 0.418] |
| BE | AS-prog | 0.520 [0.501, 0.542] | 0.520 [0.502, 0.541] |
| BE | Baseline residual | 0.672 [0.648, 0.695] | 0.915 [0.899, 0.931] |
| JSN | CS-diff | 0.595 [0.557, 0.628] | 0.554 [0.526, 0.582] |
| JSN | PR-prog | 0.717 [0.685, 0.745] | 0.362 [0.334, 0.392] |
| JSN | AS-prog | 0.590 [0.557, 0.623] | 0.558 [0.532, 0.583] |
| JSN | Baseline residual | 0.654 [0.615, 0.692] | 0.876 [0.845, 0.909] |

## 2. Paired difference AS-prog minus CS-diff and AS-prog minus PR-prog (AUROC increase)

| Task | AS - CS | AS - PR |
|---|---|---|
| BE | -0.015 [-0.037, 0.008] | -0.103 [-0.125, -0.081] |
| JSN | -0.004 [-0.039, 0.026] | -0.127 [-0.157, -0.095] |

## 3. Information beyond the baseline-label residual (patient-grouped logistic, out-of-fold AUROC for increase)

| Task | resid0 | resid0 + PR-prog | resid0 + AS-prog | resid0 + AS-u + PR-prog |
|---|---|---|---|---|
| BE | 0.670 [0.646, 0.695] | 0.698 [0.675, 0.724] | 0.675 [0.651, 0.698] | 0.698 [0.672, 0.723] |
| JSN | 0.648 [0.609, 0.685] | 0.735 [0.700, 0.769] | 0.677 [0.638, 0.715] | 0.732 [0.694, 0.764] |

## 4. Confirmed progression (s1 > s0 and s2 >= s1 vs s0 = s1 = s2)

| Task | n (pos) | CS-diff | PR-prog | AS-prog |
|---|---|---|---|---|
| BE | 4254 (331) | 0.538 [0.498, 0.575] | 0.661 [0.628, 0.697] | 0.480 [0.444, 0.513] |
| JSN | 4585 (230) | 0.581 [0.506, 0.649] | 0.755 [0.690, 0.812] | 0.592 [0.519, 0.659] |

## 5. AS probes

| Task | mean P(prog) fwd | reversed | identical | AUROC fwd u: increase vs decrease |
|---|---|---|---|---|
| BE | 0.305 | 0.303 | 0.300 | 0.533 |
| JSN | 0.308 | 0.304 | 0.300 | 0.624 |

## 6. Official split and leave-centre-out (AUROC increase)

| Run | Task | n pairs | CS-diff | PR-prog | AS-prog |
|---|---|---|---|---|---|
| official | BE | 992 | 0.542 [0.431, 0.605] | 0.573 [0.524, 0.653] | 0.508 [0.428, 0.614] |
| official | JSN | 930 | 0.623 [0.520, 0.678] | 0.783 [0.711, 0.798] | 0.653 [0.503, 0.706] |
| loco_HMCRD | BE | 5616 | 0.518 [0.485, 0.551] | 0.593 [0.562, 0.631] | 0.511 [0.488, 0.541] |
| loco_HMCRD | JSN | 5265 | 0.606 [0.561, 0.644] | 0.657 [0.621, 0.693] | 0.556 [0.523, 0.596] |
| loco_other | BE | 4144 | 0.552 [0.522, 0.582] | 0.607 [0.583, 0.634] | 0.530 [0.504, 0.562] |
| loco_other | JSN | 3885 | 0.620 [0.564, 0.682] | 0.714 [0.677, 0.751] | 0.584 [0.536, 0.633] |

## 7. Label-free check: image-derived change vs follow-up time

If disease progresses, image-derived change should rise with follow-up even if labels are noisy. Spearman rho with years; mean change in the shortest vs longest follow-up tertile.

| Task | Quantity | Spearman rho (95% CI) | Mean, shortest tertile | Mean, longest tertile |
|---|---|---|---|---|
| BE | Labelled change (s1 - s0) | 0.001 [-0.029, 0.029] | +0.023 | +0.027 |
| BE | CS predicted change (e1 - e0) | 0.037 [0.011, 0.065] | -0.007 | +0.012 |
| BE | AS change score u | 0.057 [0.033, 0.080] | -0.008 | +0.020 |
| JSN | Labelled change (s1 - s0) | 0.001 [-0.026, 0.026] | +0.017 | +0.018 |
| JSN | CS predicted change (e1 - e0) | 0.038 [0.001, 0.069] | -0.009 | +0.020 |
| JSN | AS change score u | 0.050 [0.020, 0.076] | -0.000 | +0.036 |

## 8. Label-free check: aligned pixel change magnitude

Mean absolute difference of intensity-normalised aligned crops. If labelled increases reflect visible change and decreases are noise, pixel change should separate increases from no-change better than decreases from no-change.

| Task | AUROC pixel change: increase vs none | decrease vs none | Spearman(pixel change, years) |
|---|---|---|---|
| BE | 0.497 | 0.497 | -0.042 |
| JSN | 0.571 | 0.563 | -0.021 |