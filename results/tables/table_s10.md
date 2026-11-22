**Supplementary Table S10. Frozen heads and thresholds.**

| Model | Primary: head, threshold | One pair per base | APC off | Selection structures | Pooled F1 (primary) | Runner-up pooled F1 | Head chosen on the high-exposure half |
|---|---|---|---|---|---|---|---|
| RNA-FM | L5 H11, 0.536 | L5 H11, 0.522 | L5 H11, 0.541 | 51 (low-exposure half) | 0.225 | 0.041 | L5 H11, 0.565 |
| RiNALMo micro | L11 H3, 0.555 | L11 H3, 0.533 | L11 H3, 0.564 | 48 (low-exposure half) | 0.236 | 0.197 | L11 H3, 0.643 |
| RiNALMo mega | L29 H12, 0.632 | L29 H12, 0.568 | L29 H12, 0.628 | 48 (low-exposure half) | 0.309 | 0.301 | L28 H10, 0.622 |
| RiNALMo giga | L31 H1, 0.681 | L31 H1, 0.665 | L31 H1, 0.673 | 48 (low-exposure half) | 0.409 | 0.354 | L31 H13, 0.668 |
| AIDO.RNA 650M | L30 H9, 0.574 | L30 H9, 0.553 | L30 H9, 0.575 | 48 (low-exposure half) | 0.335 | 0.333 | L30 H9, 0.620 |
| AIDO.RNA 1.6B | L30 H2, 0.677 | L30 H2, 0.631 | L30 H2, 0.694 | 48 (low-exposure half) | 0.471 | 0.461 | L30 H30, 0.663 |
| RNA-km | L9 H13, 0.685 | L9 H13, 0.669 | L9 H13, 0.689 | 50 (low-exposure half) | 0.453 | 0.423 | L9 H13, 0.725 |
| ERNIE-RNA | map 11 H5, 1.000 | map 10 H5, 0.999 | map 11 H5, 1.000 | 54 (low-exposure half) | 0.289 | 0.274 | map 10 H5, 1.000 |
| ERNIE-RNA pairing prior only (floor) | map 0 H5, 0.552 | map 0 H4, 0.501 | map 0 H0, 0.382 | 54 (low-exposure half) | 0.047 | 0.045 | map 0 H7, 0.767 |
| AIDO.DNA-300M (floor) | L23 H6, 0.561 | L23 H6, 0.552 | L23 H6, 0.569 | 96 (whole pool) | 0.189 | 0.172 | n/a |

Heads chosen on the structures of the 96-structure pool whose exposure in the model's corpus is at or below the model's median over the pool, and frozen before any test sequence was scored (commit c802567; RNA-km and ERNIE-RNA, 9dc6c84). Threshold grid 0 to 1 in steps of 0.001; pooled F1 over the subset. ERNIE-RNA's heads come from maps 1-12; its map 0 (the pairing prior) is the floor. The DNA model has no RNA corpus, so its head came from the whole pool.
