# Latent-trajectory (hidden Markov) model: true progression vs reader noise vs repair

Continuous-time Markov chain over true grades (up-rate = progression, down-rate = repair, per joint-year) observed through a reader misclassification matrix. M1: progression + reader noise. M2: progression + repair, no reader noise. M3: all three. Misclassification = expected share of labelled visits whose label differs from the true grade. 95% CI from patient-bootstrap refits.

## H1200 BE: 3728 joint sequences, 13488 labelled visits, grades [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(5)]

| Model | log-likelihood | parameters | BIC | progression rate (/joint-year) | repair rate | misclassification |
|---|---|---|---|---|---|---|
| M1 progression + noise | -8234.7 | 25 | 16707.1 | 0.0213 | 0.0000 | 16.4% |
| M2 progression + repair, no noise | -8762.1 | 6 | 17581.3 | 0.2521 | 0.8837 | 0.0% |
| M3 progression + repair + noise | -8170.2 | 26 | 16587.7 | 0.0349 | 0.0721 | 13.2% |

M3 misclassification matrix (rows = true grade, columns = label):

| true \ label | 0 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|
| 0 | 0.948 | 0.049 | 0.002 | 0.000 | 0.001 |
| 1 | 0.295 | 0.628 | 0.075 | 0.003 | 0.000 |
| 2 | 0.099 | 0.127 | 0.774 | 0.000 | 0.000 |
| 3 | 0.061 | 0.113 | 0.235 | 0.591 | 0.000 |
| 5 | 0.092 | 0.028 | 0.014 | 0.012 | 0.854 |

M3 bootstrap (200 refits): progression rate 0.0349 (0.0229-0.0455); repair rate 0.0721 (0.0318-0.1043); misclassification 13.2% (11.7-17.2%).

Posterior probability of true progression (M3): labelled increases 0.217, labelled decreases 0.012, unchanged 0.014. Expected true progression events 372 vs 1172 labelled increases (32%). Spearman(p_true_up, years) 0.432.

## H1200 JSN: 3495 joint sequences, 12645 labelled visits, grades [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(4)]

| Model | log-likelihood | parameters | BIC | progression rate (/joint-year) | repair rate | misclassification |
|---|---|---|---|---|---|---|
| M1 progression + noise | -6961.1 | 25 | 14158.4 | 0.0105 | 0.0000 | 10.5% |
| M2 progression + repair, no noise | -7470.5 | 6 | 14997.6 | 0.1285 | 0.4907 | 0.0% |
| M3 progression + repair + noise | -6884.0 | 26 | 14013.5 | 0.0178 | 0.0578 | 9.0% |

M3 misclassification matrix (rows = true grade, columns = label):

| true \ label | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 0.978 | 0.021 | 0.001 | 0.000 | 0.000 |
| 1 | 0.227 | 0.705 | 0.067 | 0.000 | 0.002 |
| 2 | 0.032 | 0.138 | 0.778 | 0.050 | 0.002 |
| 3 | 0.052 | 0.032 | 0.158 | 0.695 | 0.064 |
| 4 | 0.014 | 0.000 | 0.000 | 0.005 | 0.981 |

M3 bootstrap (200 refits): progression rate 0.0178 (0.0106-0.0263); repair rate 0.0578 (0.0212-0.0908); misclassification 9.0% (7.6-11.1%).

Posterior probability of true progression (M3): labelled increases 0.192, labelled decreases 0.004, unchanged 0.005. Expected true progression events 186 vs 759 labelled increases (25%). Spearman(p_true_up, years) 0.416.

## W600 BE: 1062 joint sequences, 3462 labelled visits, grades [np.int64(0), np.int64(1), np.int64(2), np.int64(3), np.int64(5)]

| Model | log-likelihood | parameters | BIC | progression rate (/joint-year) | repair rate | misclassification |
|---|---|---|---|---|---|---|
| M1 progression + noise | -1040.6 | 25 | 2285.0 | 0.0062 | 0.0000 | 6.9% |
| M2 progression + repair, no noise | -1201.9 | 6 | 2452.7 | 0.0869 | 0.7734 | 0.0% |
| M3 progression + repair + noise | -1035.3 | 26 | 2282.4 | 0.0115 | 0.0792 | 6.5% |

M3 misclassification matrix (rows = true grade, columns = label):

| true \ label | 0 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|
| 0 | 0.990 | 0.003 | 0.006 | 0.000 | 0.000 |
| 1 | 0.361 | 0.430 | 0.209 | 0.000 | 0.000 |
| 2 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 3 | 0.216 | 0.000 | 0.267 | 0.518 | 0.000 |
| 5 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

M3 bootstrap (200 refits): progression rate 0.0115 (0.0024-0.0219); repair rate 0.0792 (0.0000-0.1914); misclassification 6.5% (4.5-9.5%).

Posterior probability of true progression (M3): labelled increases 0.196, labelled decreases 0.003, unchanged 0.006. Expected true progression events 35 vs 112 labelled increases (31%). Spearman(p_true_up, years) 0.398.

## Models scored against the latent-trajectory reference (H1200, 5-fold CV out-of-fold)

Reference event: posterior P(true progression) > 0.5. Also Spearman correlation with the posterior probability. The labelled increase itself is scored too, to show how good the single-read label is as a reference.

| Task | n (events) | Labelled increase | CS-diff | PR-prog | AS-prog | Spearman: CS / PR / AS |
|---|---|---|---|---|---|---|
| BE | 9712 (138) | 0.939 | 0.609 | 0.622 | 0.570 | 0.018 / 0.126 / 0.050 |
| JSN | 9105 (74) | 0.955 | 0.698 | 0.826 | 0.694 | 0.063 / 0.178 / 0.071 |

## Consequence for a two-arm trial (illustrative)

Patients simulated from the fitted H1200 M3 model (true-grade distribution, progression and repair rates, misclassification), 1-year interval, both hands, all BE and JSN joints. Treatment halves the progression rate. Sample size per arm for 80% power (two-sided alpha 0.05) on mean change of the summed score: error-free reading vs independent single-image reading at the fitted noise, for control progression rates 1x, 3x and 10x the fitted rate.

| Control progression rate | n per arm, error-free | n per arm, fitted reader noise | Inflation |
|---|---|---|---|
| 1x (0.035 BE per joint-year) | 59 | 729 | 12.3x |
| 3x (0.105 BE per joint-year) | 13 | 89 | 6.8x |
| 10x (0.349 BE per joint-year) | 3 | 11 | 3.3x |