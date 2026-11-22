**Supplementary Table S6. a, Shape of the exposure effect.**

| Model | GAMM edf | AIC, smooth − linear | GAMM gain at 999 homologs | GAMM gain at 99,999 homologs | Beta model, F1 per 10× (P) | Boosting held-out R² gain | Within-family P | Global P |
|---|---|---|---|---|---|---|---|---|
| RNA-FM | 5.40 | −104.7 | +0.136 | +0.087 | +0.041 (7.0 × 10⁻¹²) | +0.146 | 0.100 | 0.001 |
| RiNALMo micro | 6.44 | −51.5 | +0.051 | +0.073 | +0.018 (4.4 × 10⁻⁵) | +0.066 | 0.022 | 0.001 |
| RiNALMo mega | 6.83 | −450.5 | +0.067 | −0.255 | +0.008 (0.22) | +0.050 | 0.520 | 0.001 |
| RiNALMo giga | 6.59 | −306.7 | +0.083 | −0.188 | +0.031 (3.5 × 10⁻⁵) | +0.040 | 0.083 | 0.001 |
| AIDO.RNA 650M | 6.53 | −106.1 | +0.136 | +0.066 | +0.056 (3.9 × 10⁻¹⁴) | +0.114 | 0.001 | 0.001 |
| AIDO.RNA 1.6B | 6.95 | −890.1 | +0.167 | −0.328 | +0.077 (7.1 × 10⁻²⁰) | +0.094 | 0.001 | 0.001 |
| RNA-km | 1.36 | +1.6 | +0.062 | +0.098 | +0.019 (0.010) | +0.058 | 0.060 | 0.001 |
| ERNIE-RNA | 6.77 | −163.0 | +0.094 | +0.189 | +0.041 (1.0 × 10⁻¹⁸) | +0.127 | 0.003 | 0.001 |
| ERNIE-RNA pairing prior only (floor) | 2.67 | −0.6 | −0.007 | −0.008 | −0.002 (0.00025) | +0.047 | 0.001 | 0.001 |

GAMM: mgcv bam with s(log homologs, k = 8), the main covariates, a family random intercept and a centred family random slope; gains relative to zero homologs. Beta mixed model (glmmTMB): slope converted to F1 per 10× at the mean. Boosting: mean gain in held-out R² from adding exposure, fivefold GroupKFold by family, with within-family and global permutation nulls (999 each).
