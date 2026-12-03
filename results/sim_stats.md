# Simulation and formal statistics for reference noise

## 1. Patient-clustered logistic models (GEE, exchangeable): odds ratio per year of follow-up

| Task | Outcome | OR per year | 95% CI | p |
|---|---|---|---|---|
| BE | increase | 1.044 | 0.958-1.137 | 0.324 |
| BE | decrease | 1.069 | 0.995-1.149 | 0.0665 |
| JSN | increase | 1.072 | 1.009-1.139 | 0.0235 |
| JSN | decrease | 1.003 | 0.932-1.079 | 0.942 |

## 2. Hand-level change (sum over joints, BE+JSN combined and separately)

| Score | Hand pairs | dSvdH >= +2 | <= -2 | >= +3 | <= -3 | Spearman(d, years) |
|---|---|---|---|---|---|---|
| BE | 610 | 26.9% | 23.6% | 18.2% | 13.0% | 0.009 |
| JSN | 614 | 20.8% | 19.5% | 13.2% | 10.9% | 0.019 |
| BE+JSN | 618 | 34.1% | 27.2% | 23.9% | 18.8% | 0.004 |

## 3. If some decreases are genuine repair

| Task | r = share of decreases that are real | Estimated true progression (% joint pairs) | Share of labelled increases that may be noise |
|---|---|---|---|
| BE | 0.0 | 1.1 | 91% |
| BE | 0.1 | 2.2 | 82% |
| BE | 0.2 | 3.3 | 73% |
| BE | 0.3 | 4.4 | 64% |
| BE | 0.5 | 6.6 | 45% |
| JSN | 0.0 | 0.5 | 94% |
| JSN | 0.1 | 1.3 | 84% |
| JSN | 0.2 | 2.1 | 75% |
| JSN | 0.3 | 2.8 | 66% |
| JSN | 0.5 | 4.4 | 47% |

## 4. Simulation with known truth on the real joint/visit structure

### BE: observed increase 12.0%, decrease 10.9%, interval AUROC 0.514

Best-fitting (true progression rate p per joint-year, reader noise e) combinations:

| p | e | sim % up | sim % down | sim interval AUROC | oracle AUROC increase | oracle AUROC decrease |
|---|---|---|---|---|---|---|
| 0.010 | 0.20 | 11.7 | 10.9 | 0.515 | 0.638 | 0.903 |
| 0.020 | 0.18 | 12.1 | 10.3 | 0.530 | 0.633 | 0.902 |
| 0.020 | 0.20 | 12.7 | 10.9 | 0.528 | 0.637 | 0.899 |
| 0.005 | 0.22 | 12.1 | 11.7 | 0.502 | 0.640 | 0.909 |
| 0.005 | 0.20 | 11.2 | 10.7 | 0.509 | 0.635 | 0.916 |
| 0.000 | 0.22 | 11.8 | 11.8 | 0.491 | 0.644 | 0.911 |

At the fitted noise e = 0.20:
- **zero true progression** (p = 0): labelled increases 10.7%, decreases 10.7%, interval AUROC 0.495; an oracle discordance detector 'predicts progression' with AUROC 0.639 (and decreases 0.912).
- **substantial progression** (p = 0.05 per joint-year): increases 15.5%, decreases 10.6%, interval AUROC 0.567.

### JSN: observed increase 8.3%, decrease 7.8%, interval AUROC 0.510

Best-fitting (true progression rate p per joint-year, reader noise e) combinations:

| p | e | sim % up | sim % down | sim interval AUROC | oracle AUROC increase | oracle AUROC decrease |
|---|---|---|---|---|---|---|
| 0.005 | 0.14 | 8.5 | 7.9 | 0.508 | 0.612 | 0.915 |
| 0.010 | 0.14 | 8.8 | 7.7 | 0.516 | 0.613 | 0.913 |
| 0.000 | 0.14 | 7.6 | 7.7 | 0.503 | 0.614 | 0.918 |
| 0.020 | 0.12 | 8.8 | 7.0 | 0.563 | 0.601 | 0.911 |
| 0.000 | 0.16 | 8.4 | 8.8 | 0.504 | 0.622 | 0.917 |
| 0.005 | 0.16 | 9.1 | 8.5 | 0.514 | 0.623 | 0.911 |

At the fitted noise e = 0.14:
- **zero true progression** (p = 0): labelled increases 7.6%, decreases 7.8%, interval AUROC 0.491; an oracle discordance detector 'predicts progression' with AUROC 0.617 (and decreases 0.917).
- **substantial progression** (p = 0.05 per joint-year): increases 13.0%, decreases 7.7%, interval AUROC 0.586.
