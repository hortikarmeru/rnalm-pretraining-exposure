**Supplementary Table S7. a, Dose response.**

| Quantity | RiNALMo micro | RiNALMo mega | RNA-FM | ERNIE-RNA |
|---|---|---|---|---|
| Primary dose scale | times seen | times seen | homolog count | homolog count |
| Gain per unit dose, epoch 1 | +0.010 [0.002, 0.019] | +0.039 [0.020, 0.063] | +0.003 [−0.000, 0.008] | −0.004 [−0.007, 0.001] |
| Gain per unit dose, epoch 8 | +0.026 [0.014, 0.041] | +0.084 [0.048, 0.128] | +0.030 [0.020, 0.041] | −0.016 [−0.023, −0.009] |
| Observational slope per ln unit (fit) | +0.0053 (cluster count) | +0.0062 (cluster count) | +0.0131 (main) | +0.0114 (main) |
| Ratio to observational slope, epoch 1 | 1.85 [0.42, 5.15] | 6.23 [2.02, 34.80] | 0.26 [−0.01, 0.62] | −0.31 [−0.67, 0.07] |
| Ratio to observational slope, epoch 8 | 4.93 [2.30, 12.25] | 13.55 [4.82, 75.30] | 2.29 [1.41, 3.52] | −1.41 [−2.24, −0.73] |
| Ratio, times-seen scale, epoch 8 (1 / 5 / 20 assumed epochs) |  |  | 0.83 / 1.72 / 3.86 | −0.51 / −1.06 / −2.38 |
| Pooled through-origin slope, times seen | +0.0199 [0.0107, 0.0321] | +0.0671 [0.0378, 0.1065] | +0.0096 / +0.0198 / +0.0444 (1 / 5 / 20 epochs) | −0.0051 / −0.0111 / −0.0259 (1 / 5 / 20 epochs) |
| Quadratic term, times seen | −0.0027 [−0.0097, 0.0098] | −0.0056 [−0.0323, 0.0227] | +0.0041 / +0.0082 / +0.0177 (1 / 5 / 20 epochs) | −0.0037 / −0.0082 / −0.0181 (1 / 5 / 20 epochs) |
| Trend per doubling of passes (P) | +0.013 [0.008, 0.020] (0.0002) | +0.042 [0.024, 0.063] (0.0003) | +0.007 [0.004, 0.011] (0.0002) | −0.003 [−0.005, −0.002] (0.0003) |
| Within-family slope, epoch 8, times seen | +0.001 [−0.004, 0.008] | +0.012 [−0.008, 0.023] | +0.001 [−0.003, 0.006] (1 assumed epoch) | 0.000 [−0.003, 0.001] (1 assumed epoch) |
| Within-family slope, epoch 8, homolog count | +0.003 [−0.005, 0.014] | −0.007 [−0.024, 0.022] | +0.002 [−0.005, 0.012] | −0.001 [−0.005, 0.002] |
| Within-family slope, epoch 8, dose from homologs ≥ 95% identical | not run | not run | +0.015 [−0.003, 0.038] | +0.002 [−0.004, 0.008] |
| Within-family share of dose variance | 0.604 (times seen, epoch 8: 0.639) | 0.604 (times seen, epoch 8: 0.639) | 0.514 | 0.487 |

Pair-balanced quantities with 95% pair-bootstrap intervals (Supplementary Methods, definitions a-e). Doses in natural-log units. Observational slope: the cluster-count fit for RiNALMo (rescaled to ln(1 + 6c)) and the main fit otherwise; ratios pair each bootstrap draw with a normal draw of the observational slope. Continued training at a constant learning rate after the original schedule differs from pretraining.
