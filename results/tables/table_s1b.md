**Supplementary Table S1. b, Reproduction of Wang et al. (2026).**

| Model | Layer, head, threshold (chosen on VL1) | Median F1 (Wang) | Mean F1 (Wang) | Median MCC (Wang) |
|---|---|---|---|---|
| RNA-FM | 5, 11, 0.556 | 0.182 (0.180) | 0.266 (0.267) | 0.189 (0.186) |
| RiNALMo micro | 11, 3, 0.601 | 0.250 (0.256) | 0.267 (0.268) | 0.261 (0.268) |
| RiNALMo mega | 29, 12, 0.631 | 0.300 (0.315) | 0.334 (0.342) | 0.324 (0.317) |
| RiNALMo giga | 31, 1, 0.669 | 0.404 (0.404) | 0.412 (0.414) | 0.407 (0.416) |
| AIDO.RNA 650M | 30, 9, 0.627 | 0.438 (0.438) | 0.402 (0.402) | 0.469 (0.469) |
| AIDO.RNA 1.6B | 30, 30, 0.658 | 0.588 (0.579) | 0.508 (0.508) | 0.595 (0.595) |
| RNA-km | 9, 13, 0.694 | 0.473 (0.473) | 0.492 (0.492) | 0.489 (0.489) |
| ERNIE-RNA | 10, 5, 1.000 | 0.259 (0.259) | 0.299 (0.300) | 0.347 (0.356) |
| RNA-MSM (single sequence) | 1, 1, 0.505 | 0.000 (0.631) | 0.041 (0.582) | 0.000 (0.634) |

70 TS structures. Wang et al.'s values from their Supplementary Table 4 in parentheses; RNA-MSM's are with multiple sequence alignments, ours with single sequences. ERNIE-RNA's layer is its map index.
