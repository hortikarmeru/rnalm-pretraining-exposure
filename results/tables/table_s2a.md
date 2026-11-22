**Supplementary Table S2. a, Test-set filtering.**

| Test set | Files | Non-ACGU | Over 1,022 nt | No reference pairs | Within-set duplicates | Conflicting copies | Shared with an earlier set | Kept | With Rfam family | Rfam families | ViennaRNA mean F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ArchiveII | 3,975 | 0 | 25 | 5 | 468 | 70 | 0 | 3,407 | 3,386 | 30 | 0.577 |
| bpRNA-TS0 | 1,305 | 17 | 0 | 0 | 0 | 0 | 103 | 1,185 | 1,181 | 617 | 0.488 |
| bpRNA-new | 5,401 | 13 | 0 | 0 | 0 | 0 | 0 | 5,388 | 5,388 | 492 | 0.617 |
| Archive-NoFam | 89 | 0 | 0 | 0 | 2 | 4 | 0 | 83 | 14 | 12 | 0.731 |
| All | 10,770 |  |  |  |  |  |  | 10,063 | 9,969 |  |  |

Removed counts are files. Filters ran in the order of the columns. Families: lowest-E-value cmscan hit at E ≤ 1 (Infernal 1.1.4, Rfam 15.0).
