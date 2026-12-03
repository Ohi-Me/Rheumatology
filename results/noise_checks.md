# Noise stress tests (CV out-of-fold, joint pairs)

## 1. Does reference change depend on follow-up interval?

True progression should rise with follow-up time; reader noise should not.

| Task | Interval tertile (days) | n | % increased | % decreased |
|---|---|---|---|---|
| BE | (56.999, 232.0] | 3280 | 12.1 | 10.9 |
| BE | (232.0, 413.0] | 3280 | 10.5 | 9.6 |
| BE | (413.0, 3930.0] | 3200 | 13.6 | 12.2 |
| BE | AUROC of interval for increase / decrease | | 0.514 [0.485, 0.544] | 0.514 [0.482, 0.544] |
| JSN | (56.999, 232.0] | 3075 | 9.0 | 7.7 |
| JSN | (232.0, 413.0] | 3075 | 6.3 | 7.8 |
| JSN | (413.0, 3930.0] | 3000 | 9.6 | 7.8 |
| JSN | AUROC of interval for increase / decrease | | 0.510 [0.468, 0.551] | 0.509 [0.477, 0.536] |

## 2. Do the models predict decreases as well as increases?

If a method predicts score decreases (biologically implausible) about as well as increases, it is modelling reader inconsistency rather than progression.

| Task | Method | AUROC for increase | AUROC for decrease (reversed score) |
|---|---|---|---|
| BE | CS-diff | 0.536 [0.509, 0.559] | 0.514 [0.492, 0.538] |
| BE | PR-delta | 0.565 [0.540, 0.593] | 0.482 [0.462, 0.503] |
| BE | PR-prog | 0.623 [0.601, 0.646] | 0.397 [0.376, 0.418] |
| BE | Baseline label residual (cs_e0 - s0) | 0.672 [0.647, 0.695] | 0.915 [0.899, 0.932] |
| JSN | CS-diff | 0.595 [0.556, 0.631] | 0.554 [0.523, 0.583] |
| JSN | PR-delta | 0.589 [0.553, 0.624] | 0.551 [0.520, 0.581] |
| JSN | PR-prog | 0.717 [0.678, 0.748] | 0.362 [0.333, 0.391] |
| JSN | Baseline label residual (cs_e0 - s0) | 0.654 [0.617, 0.689] | 0.876 [0.841, 0.909] |

## 3. Does PR-prog add information beyond the baseline-label residual?

Patient-grouped 5-fold logistic regression, out-of-fold AUROC for increase.

| Task | resid0 only | PR-prog only | resid0 + PR-prog | CS-diff + resid0 |
|---|---|---|---|---|
| BE | 0.670 [0.647, 0.694] | 0.622 [0.602, 0.645] | 0.698 [0.673, 0.722] | 0.692 [0.667, 0.717] |
| JSN | 0.648 [0.610, 0.684] | 0.715 [0.681, 0.745] | 0.735 [0.698, 0.766] | 0.693 [0.658, 0.727] |

## 4. Confirmed progression (change persists at the next visit)

Positives: s1 > s0 and the following visit keeps s2 >= s1. Negatives: s0 = s1 = s2. Pairs without a following visit are excluded.

| Task | n (confirmed positives) | CS-diff | PR-prog | PR-delta | resid0 |
|---|---|---|---|---|---|
| BE | 4254 (331) | 0.538 [0.500, 0.575] | 0.661 [0.628, 0.698] | 0.563 [0.524, 0.607] | 0.660 [0.619, 0.709] |
| JSN | 4585 (230) | 0.581 [0.503, 0.654] | 0.755 [0.689, 0.809] | 0.561 [0.498, 0.629] | 0.673 [0.604, 0.745] |

## 5. How much labelled change could be real?

Under symmetric reader noise and non-decreasing true damage, true progression share is about (% increased - % decreased).

| Task | % increased | % decreased | Excess (estimated true progression) | Share of labelled increases that may be noise |
|---|---|---|---|---|
| BE | 12.0 | 10.9 | 1.1 | 91% |
| JSN | 8.3 | 7.8 | 0.5 | 94% |

## 6. Evaluation against a time-consistent (isotonic, non-decreasing) reference

Joints with >= 3 visits; reference progression = isotonic-smoothed score rises by >= 0.5 between the two visits.

| Task | n (events) | CS-diff | PR-prog | PR-delta | resid0 |
|---|---|---|---|---|---|
| BE | 8128 (604) | 0.547 [0.516, 0.583] | 0.616 [0.585, 0.648] | 0.565 [0.526, 0.599] | 0.675 [0.649, 0.700] |
| JSN | 7620 (382) | 0.593 [0.538, 0.638] | 0.701 [0.654, 0.745] | 0.588 [0.532, 0.641] | 0.641 [0.593, 0.688] |