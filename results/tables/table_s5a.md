**Supplementary Table S5. a, Family-level exposure measures.**

| Model | n | Family groups | Random effects | Same-family slope per 10× [95% CI] | P | r with log homologs | Cluster-count slope per 10× [95% CI] | P |
|---|---|---|---|---|---|---|---|---|
| RNA-FM | 9,864 | 1,080 | full | +0.041 [0.031, 0.051] | 7.2 × 10⁻¹⁵ | 0.76 | n/a |  |
| RiNALMo micro | 9,861 | 1,077 | full | +0.015 [0.008, 0.022] | 5.9 × 10⁻⁵ | 0.78 | +0.015 [0.006, 0.023] | 0.00074 |
| RiNALMo mega | 9,861 | 1,077 | full | +0.044 [0.031, 0.058] | 2.5 × 10⁻¹⁰ | 0.78 | +0.017 [0.001, 0.033] | 0.036 |
| RiNALMo giga | 9,861 | 1,077 | full | +0.072 [0.058, 0.087] | 3.2 × 10⁻²¹ | 0.78 | +0.049 [0.032, 0.066] | 3.6 × 10⁻⁸ |
| AIDO.RNA 650M | 9,867 | 1,084 | random intercept | +0.089 [0.079, 0.100] | 8.5 × 10⁻⁵⁵ | 0.78 | n/a |  |
| AIDO.RNA 1.6B | 9,867 | 1,084 | full | +0.090 [0.077, 0.103] | 1.1 × 10⁻²⁶ | 0.78 | n/a |  |
| RNA-km | 9,782 | 1,076 | full | +0.034 [0.020, 0.048] | 4.3 × 10⁻⁶ | 0.77 | n/a |  |
| ERNIE-RNA | 9,865 | 1,081 | full | +0.036 [0.028, 0.043] | 1.4 × 10⁻¹⁸ | 0.77 | n/a |  |
| ERNIE-RNA pairing prior only (floor) | 9,865 | 1,081 | full | −0.003 [−0.004, −0.002] | 1.1 × 10⁻⁵ | 0.77 | n/a |  |

Same-family count: corpus sequences RNAcentral's Rfam scan assigns to the query's family (releases 19.0, 21.0, 22.0 and 24.0), ln(1 + count), on the sequences with a value. Cluster count: distinct 70% linclust clusters among a query's homologs (RiNALMo corpus). Random effects 'full' = correlated intercept and slope; otherwise the step the fallback reached.
