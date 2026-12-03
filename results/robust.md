# Robustness across seeds and backbones (5-fold CV pooled, joint-level AUROC for score increase)

| Config | Task | CS-diff | PR-prog | PR-prog minus CS-diff | PR-prog AUROC for decrease (higher = flags decreases) |
|---|---|---|---|---|---|
| resnet18 seed0 | BE | 0.536 | 0.623 | +0.087 | 0.603 |
| resnet18 seed0 | JSN | 0.595 | 0.717 | +0.123 | 0.638 |
| resnet18 seed1 | BE | 0.528 | 0.621 | +0.093 | 0.590 |
| resnet18 seed1 | JSN | 0.608 | 0.711 | +0.103 | 0.625 |
| resnet18 seed2 | BE | 0.531 | 0.620 | +0.089 | 0.587 |
| resnet18 seed2 | JSN | 0.584 | 0.727 | +0.143 | 0.664 |
| efficientnet_b0 seed0 | BE | 0.510 | 0.627 | +0.118 | 0.607 |
| efficientnet_b0 seed0 | JSN | 0.548 | 0.692 | +0.144 | 0.649 |