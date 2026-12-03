# Paired-model probes (CV out-of-fold)

A true progression detector should give low progression for reversed order (later->earlier) and for identical images, and its forward-minus-reversed asymmetry should rank increases above decreases.

| Task | mean P(prog) forward | reversed | identical (earlier) | identical (later) | AUROC fwd for increase | AUROC fwd for decrease | AUROC asymmetry: increase vs decrease |
|---|---|---|---|---|---|---|---|
| BE | 0.112 | 0.106 | 0.098 | 0.100 | 0.638 | 0.613 | 0.534 |
| JSN | 0.101 | 0.096 | 0.087 | 0.088 | 0.712 | 0.609 | 0.622 |

Correlation of forward and reversed progression probability: BE: 0.27, JSN: 0.23