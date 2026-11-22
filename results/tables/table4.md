**Table 4. Evidence of a within-family exposure effect, by how each model sampled its corpus.**

| Measure | RiNALMo micro | RiNALMo mega | RiNALMo giga | RNA-km | RNA-FM | AIDO.RNA 650M | AIDO.RNA 1.6B | ERNIE-RNA |
|---|---|---|---|---|---|---|---|---|
| Pretraining sampling | one sequence per 70% cluster per epoch | one sequence per 70% cluster per epoch | one sequence per 70% cluster per epoch | 80% clusters with equal probability | single sequences | single sequences | single sequences | single sequences (records of the file) |
| Within-family permutation P (main fit) | 0.040 | 0.428 | 0.477 | 0.707 | 0.004 | 0.043 | 0.037 | 0.004 |
| Held-out-family boosting, within-family permutation P | 0.022 | 0.520 | 0.083 | 0.060 | 0.100 | 0.001 | 0.001 | 0.003 |
| Masked-letter loss gap, unseen − seen (nats) | −0.004 [−0.010, 0.003] | −0.007 [−0.016, 0.001] | −0.008 [−0.017, 0.001] | not run | +0.033 [0.020, 0.047] | +0.028 [0.013, 0.044] | +0.046 [0.028, 0.064] | not run |
| Continued training: within-family dose slope at epoch 8 | +0.001 [−0.004, 0.008] | +0.012 [−0.008, 0.023] | not trained | not run | +0.002 [−0.005, 0.012] | not trained | not trained | −0.001 [−0.005, 0.002] |

Boosting: gradient boosting on ViennaRNA F1, log length and test set with and without exposure, fivefold cross-validation grouped by family; P from 999 within-family shuffles of exposure. Loss gap: family-bootstrap 95% CI over 2,000 matched pairs. Within-family dose slope: per-sequence gain on dose, both centred within family, with 95% pair-bootstrap CI; times-seen dose for RiNALMo, homolog-count dose for RNA-FM and ERNIE-RNA. RNA-km's released code defines no training loss.
