# Literature search log (Candidate A)

All searches via the arXiv API (export.arxiv.org) on 2026-12-07; results
cached in the work folder (`.cache_candA_search.json`, 70+ records).
"Read" = full text read; "abs" = abstract only.  Only arXiv was searched for
this checkpoint; IEEE Xplore / ACM / Scopus were not searched, so absence of
a competitor is not established beyond arXiv.

## Queries (relevance-sorted, ≤40 results each)

1. abs:distillation AND abs:backdoor AND abs:natural
2. abs:distillation AND abs:backdoor AND abs:semantic
3. abs:distillation AND abs:backdoor AND (abs:removal OR abs:purification OR abs:erase)
4. abs:"knowledge distillation" AND abs:backdoor AND abs:survive
5. abs:backdoor AND abs:"feature space" AND abs:"trigger inversion"
6. abs:backdoor AND abs:"latent separability"
7. abs:backdoor AND abs:"natural trigger"
8. abs:backdoor AND abs:"clean data" AND abs:distillation AND abs:defense
9. abs:backdoor AND abs:transplant
10. abs:backdoor AND (abs:"patch swap" OR abs:"region transplant" OR abs:"patch transplant")
11. abs:backdoor AND abs:portability
12. abs:SentiNet
13. abs:Februus AND abs:backdoor
14. abs:backdoor AND abs:distillation AND abs:"support-persistent"
15. abs:backdoor AND abs:"model reuse" AND abs:defense
16. abs:backdoor AND abs:"shortcut" AND abs:distillation
17. abs:backdoor AND abs:"counterfactual" AND abs:distillation
18. abs:backdoor AND abs:"clean-data" AND abs:"knowledge distillation" AND abs:defense
19. abs:backdoor AND abs:"feature shift tuning"
20. abs:backdoor AND abs:"shared adversarial unlearning"
21. abs:"DAR" AND abs:backdoor AND abs:distillation
22. abs:backdoor AND abs:"frequency" AND abs:"distillation" AND abs:"defense"
23. abs:backdoor AND abs:"cutmix" AND abs:defense
24. abs:backdoor AND abs:"superimpos" AND abs:detection

## Closest works found

| arXiv | Title | Read? | Relevance |
|---|---|---|---|
| 2610.21208 | Clean Data Can Still Carry Backdoors: Support-Persistent Backdoors for Model Reuse (NeurIPS 2026) | read (HTML) | defines the threat; no defense |
| 2304.10985 | INK: Inheritable Natural Backdoor Attack Against Model Distillation | abs | natural trigger surviving KD |
| 2610.26311 | Selective Transfer through Sequence Distillation | abs | KD channel decides transfer |
| 2610.10657 | Beyond Owls: Subliminal Learning Can Transfer ... Backdoors | abs | transfer through unrelated data |
| 2101.05930 | NAD | read for implementation | baseline |
| 2204.09975 | ARGD | abs | KD removal |
| 2211.12044 | BCU (CVPR 2023) | abs | unlabelled KD removal |
| 2406.10846 | NBA | abs | KD removal |
| 2306.08009 | DHBE (AsiaCCS) | abs | data-free adversarial distillation |
| 2508.01595 | BeDKD | abs | adversarial KD (NLP) |
| 2403.03846 | Distillation vs. backdoored SSL encoders | abs | KD removal |
| 1812.00292 | SentiNet | abs | inference-time region transplant detection |
| 1908.03369 | Februus | abs | inference-time trigger removal |
| 2011.09527 | Strong data augmentation sanitizes poisoning | abs | CutMix baseline |
| 2307.10562 | SAU | abs | removal baseline (not implemented at CPU scale) |
| 2310.01875 | FST (NeurIPS 2023) | abs | removal baseline (not implemented at CPU scale) |
| 2205.13613 | Circumventing latent-separability defenses | abs | adaptive-attack methodology |

Not found on arXiv: a distillation objective that removes a backdoor whose
trigger rule is satisfied by clean distillation data.  This is a statement
about the search above, not a priority claim.
