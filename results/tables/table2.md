**Table 2. Exposure slopes from the main mixed model.**

| Model | n | Family groups | Median test F1 | Slope per 10× homologs [95% CI] | P (Satterthwaite) | Permutation P (k) | Singular refits (of 999) |
|---|---|---|---|---|---|---|---|
| RNA-FM | 10,063 | 1,221 | 0.286 | +0.030 [0.022, 0.038] | 1.0 × 10⁻¹² | 0.004 (3) | 183 |
| RiNALMo micro | 10,063 | 1,221 | 0.213 | +0.007 [0.002, 0.012] | 0.0081 | 0.040 (39) | 105 |
| RiNALMo mega | 10,063 | 1,221 | 0.297 | +0.007 [−0.002, 0.015] | 0.15 | 0.428 (427) | 346 |
| RiNALMo giga | 10,063 | 1,221 | 0.453 | +0.021 [0.011, 0.031] | 8.8 × 10⁻⁵ | 0.477 (476) | 450 |
| AIDO.RNA 650M | 10,063 | 1,221 | 0.526 | +0.045 [0.036, 0.054] | 2.3 × 10⁻¹⁸ | 0.043 (42) | 305 |
| AIDO.RNA 1.6B | 10,063 | 1,221 | 0.638 | +0.064 [0.053, 0.076] | 3.9 × 10⁻²⁴ | 0.037 (36) | 273 |
| RNA-km (up to 512 nt) | 9,982 | 1,218 | 0.524 | +0.014 [0.003, 0.024] | 0.010 | 0.707 (706) | 788 |
| ERNIE-RNA | 10,063 | 1,221 | 0.284 | +0.026 [0.020, 0.033] | 2.6 × 10⁻¹³ | 0.004 (3) | 355 |
| RNA-km, all lengths | 10,063 | 1,221 | 0.524 | +0.013 [0.003, 0.023] | 0.015 | not run | n/a |
| ERNIE-RNA, APC off | 10,063 | 1,221 | 0.557 | +0.049 [0.039, 0.059] | 5.4 × 10⁻¹⁷ | not run | n/a |
| ERNIE-RNA pairing prior only (floor) | 10,063 | 1,221 | 0.000 | −0.003 [−0.004, −0.001] | 0.00067 | 0.002 (1) | 13 |
| AIDO.DNA-300M (floor) | 10,063 | n/a | 0.154 | not fitted | n/a | n/a | n/a |

Model: F1 ~ log homologs + ViennaRNA F1 + log length + test set + (1 + log homologs | family), REML. P: two-sided Satterthwaite t test. Permutation P: exposure shuffled within families, 999 refits, p = (k + 1)/1,000, with k the refits whose |t| reached the observed value. Median test F1 is over all 10,063 test sequences with the frozen head of the row's readout. The APC-off and all-length fits are sensitivity fits and received no permutation test.
