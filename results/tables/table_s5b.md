**Supplementary Table S5. b, Joint size models.**

| Joint model | Specification | Rows | Term | Estimate [95% CI] | P | Permutation P |
|---|---|---|---|---|---|---|
| RiNALMo (micro, mega, giga) | without by-family size slopes | 30,189 | exposure × size | +0.0061 [0.0052, 0.0070] | 1.5 × 10⁻⁴⁰ | 1.0 |
| RiNALMo (micro, mega, giga) | with by-family size slopes | 30,189 | exposure × size | +0.0095 [0.0059, 0.0130] | 2.4 × 10⁻⁷ | not run |
| RiNALMo (micro, mega, giga) | size as three categories | 30,189 | exposure × mega | +0.0194 [0.0183, 0.0205] | 9.1 × 10⁻²⁴⁴ | not run |
| RiNALMo (micro, mega, giga) | size as three categories | 30,189 | exposure × giga | +0.0078 [0.0067, 0.0090] | 3.2 × 10⁻⁴² | not run |
| AIDO.RNA (650M, 1.6B) | without by-family size slopes | 20,126 | exposure × size | −0.0201 [−0.0226, −0.0177] | 1.4 × 10⁻⁵⁸ | 0.001 |
| AIDO.RNA (650M, 1.6B) | with by-family size slopes | 20,126 | exposure × size | +0.0291 [0.0205, 0.0377] | 9.3 × 10⁻¹¹ | not run |

Stacked sizes with f1 ~ log homologs × size + ViennaRNA F1 + log length + test set + (1 + log homologs | family) + (1 | sequence); size = centred log10 parameter count, so the interaction is per natural-log homolog per log10 parameter. 'With by-family size slopes' adds family slopes for size and the interaction. Size categories: interaction of exposure with mega and giga against micro. Permutation: 999 within-family shuffles, each sequence keeping one shuffled value across sizes.
