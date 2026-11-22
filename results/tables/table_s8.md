**Supplementary Table S8. ERNIE-RNA diagnostics: own set minus other set by injected epoch.**

| Measure | Epoch 1 | Epoch 2 | Epoch 4 | Epoch 8 [95% CI] | P | Released model, mean over the 37 evaluation families of family means | Replay-only model, epoch 8 |
|---|---|---|---|---|---|---|---|
| F1, frozen head, primary | −0.003 | −0.002 | −0.007 | −0.013 [−0.020, −0.006] | 0.0036 | 0.274 | 0.279 |
| F1, frozen head, APC off | −0.003 | −0.005 | −0.008 | −0.011 [−0.019, −0.003] | 0.027 | 0.523 | 0.518 |
| Precision, primary | −0.002 | −0.001 | −0.004 | −0.010 [−0.016, −0.005] | 0.0038 | 0.171 | 0.175 |
| Recall, primary | 0.000 | +0.001 | +0.003 | +0.008 [0.002, 0.014] | 0.023 | 0.885 | 0.876 |
| Precision, APC off | −0.005 | −0.008 | −0.012 | −0.017 [−0.028, −0.007] | 0.0085 | 0.402 | 0.400 |
| Recall, APC off | +0.003 | +0.007 | +0.008 | +0.011 [0.004, 0.019] | 0.015 | 0.827 | 0.822 |
| F1, head re-selected per checkpoint, primary | −0.003 | −0.002 | −0.007 | −0.013 [−0.020, −0.006] | 0.0036 | 0.274 | 0.279 |
| F1, head re-selected per checkpoint, APC off | −0.003 | −0.005 | −0.008 | −0.011 [−0.019, −0.003] | 0.027 | 0.523 | 0.518 |
| F1, top-K pairs (K = reference pairs) | −0.002 | +0.001 | +0.003 | +0.004 [−0.003, 0.012] | 0.31 | 0.685 | 0.675 |
| Correlation of the frozen map with the pairing score | +0.0001 | −0.0002 | −0.0010 | −0.0025 [−0.0046, −0.0005] | 0.038 | 0.2881 | 0.2330 |
| F1 cost of zeroing the pairing score, primary | −0.0004 | +0.0007 | +0.0005 | −0.0003 [−0.0020, 0.0018] | 0.80 | 0.0101 | 0.0112 |
| F1 cost of zeroing the pairing score, APC off | +0.0008 | −0.0001 | 0.0000 | 0.0000 [−0.0038, 0.0038] | 1.0 | 0.0138 | 0.0149 |

Pair-balanced estimates as in Table 3, with 95% pair-bootstrap CI and sign-flip P at the last epoch. Levels (last two columns) are the mean over the 37 evaluation families of each family's mean, not the mean over the 562 sequences. Head selection repeated on all 21 checkpoints chose primary: map 11 head 5, threshold 1.0 (21 of 21); APC off: map 11 head 5, threshold 1.0 (21 of 21).
