**Table 1. Models, reconstructed corpora and reproduction of Wang et al. (2026).**

| Model | Parameters | Exposure corpus | Deduplication | Sequences (rebuilt) | Sequences (published) | Pretraining sampling | Median F1, ours (Wang et al.) |
|---|---|---|---|---|---|---|---|
| RNA-FM | 99,521,920 | RNAcentral 19.0 active | containment | 23,739,369 | 23,735,169 | single sequences | 0.182 (0.180) |
| RiNALMo micro | 33,482,412 | RNAcentral 22.0 active + Rfam 14.9 + RefSeq 216 NR_/XR_ | exact | 35,286,793 (16,543,944 clusters) | 36,000,000 (17,000,000 clusters) | one sequence per 70% cluster per epoch | 0.250 (0.256) |
| RiNALMo mega | 148,045,430 | RNAcentral 22.0 active + Rfam 14.9 + RefSeq 216 NR_/XR_ | exact | 35,286,793 (16,543,944 clusters) | 36,000,000 (17,000,000 clusters) | one sequence per 70% cluster per epoch | 0.300 (0.315) |
| RiNALMo giga | 650,878,731 | RNAcentral 22.0 active + Rfam 14.9 + RefSeq 216 NR_/XR_ | exact | 35,286,793 (16,543,944 clusters) | 36,000,000 (17,000,000 clusters) | one sequence per 70% cluster per epoch | 0.404 (0.404) |
| AIDO.RNA 650M | 646,730,112 | RNAcentral 24.0 active + inactive | exact | 41,560,889 | 42,000,000 | single sequences | 0.438 (0.438) |
| AIDO.RNA 1.6B | 1,607,393,280 | RNAcentral 24.0 active + inactive | exact | 41,560,889 | 42,000,000 | single sequences | 0.588 (0.579) |
| RNA-km | 151,114,752 (encoder) | RNAcentral 22.0 active (approximation) | containment | 26,353,434 | 23,000,000 (8,900,000 clusters) | 80% clusters with equal probability | 0.473 (0.473) |
| ERNIE-RNA | 85,669,728 | authors' pretraining file (Figshare dataset0) | containment | 20,865,374 | 20,400,000 | single sequences (records of the file) | 0.259 (0.259) |

Containment: 100% identity by exact containment on both strands (the rule of CD-HIT-EST -c 1.0 -r 1); exact: identical sequences removed (SeqKit rmdup -s). Published sizes are the round numbers the model papers give (RNA-km: 512-nt fragments). Median F1 on Wang et al.'s 70 TS structures with heads chosen on VL1, as they chose them; Wang et al.'s values in parentheses. RiNALMo micro, mega and giga share one corpus, and AIDO.RNA 650M and 1.6B share another.
