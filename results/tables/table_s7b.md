**Supplementary Table S7. b, Readouts beyond the frozen head (own set minus other set).**

| Readout | RiNALMo micro | RiNALMo mega | RNA-FM | ERNIE-RNA |
|---|---|---|---|---|
| Frozen head, epoch 1 | +0.005 [0.001, 0.009] | +0.020 [0.011, 0.030] | +0.003 [−0.000, 0.006] | −0.003 [−0.006, 0.001] |
| Probe refitted at each checkpoint, epoch 1 | +0.007 [0.003, 0.011] | +0.023 [0.013, 0.036] | +0.007 [0.002, 0.012] | −0.004 [−0.008, 0.002] |
| Released model's probe, epoch 1 | +0.006 [0.002, 0.010] | +0.024 [0.014, 0.036] | +0.006 [0.002, 0.011] | −0.005 [−0.013, 0.003] |
| Frozen head, epoch 8 | +0.045 [0.025, 0.067] | +0.145 [0.085, 0.213] | +0.024 [0.015, 0.036] | −0.013 [−0.020, −0.006] |
| Probe refitted at each checkpoint, epoch 8 | +0.060 [0.032, 0.090] | +0.160 [0.094, 0.236] | +0.036 [0.021, 0.054] | +0.002 [−0.010, 0.014] |
| Released model's probe, epoch 8 | +0.058 [0.032, 0.086] | +0.165 [0.098, 0.242] | +0.036 [0.022, 0.053] | +0.005 [−0.005, 0.014] |
| Released model, evaluation mean F1: probe / frozen head | 0.222 / 0.195 | 0.358 / 0.346 | 0.330 / 0.289 | 0.236 / 0.244 |
| Head re-selected at each checkpoint, epoch 1 | +0.006 [0.002, 0.009] | +0.022 [0.008, 0.036] | 0.000 [−0.006, 0.006] | −0.003 [−0.006, 0.001] |
| Head re-selected at each checkpoint, epoch 8 | +0.048 [0.026, 0.072] | +0.133 [0.080, 0.195] | +0.023 [0.011, 0.038] | −0.013 [−0.020, −0.006] |
| Heads chosen over the 21 checkpoints | L11 H3 (21) | L28 H10 (11), L29 H12 (10) | L5 H11 (21) | map 11 H5 (21) |

Probe: L1 logistic regression (C = 0.15) on every head's contact score, trained on 100 structures from 100 families outside the experiment. Re-selected head: the frozen head's selection rule rerun on each checkpoint. The 21 checkpoints are the released model, the replay-only model at four epochs and models A and B at both seeds and four epochs.
