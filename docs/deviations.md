# Deviations from the CP1 design (append-only)

| Date | Change | Reason | Effect on claims |
|---|---|---|---|
| 2026-12-07 | DAR teacher training uses **online relabelling** (rule re-evaluated on each augmented batch) instead of DAR's one-off relabelling | Pilot v1 (offline relabelling, crop+flip augmentation, 15 epochs): teacher CA 75.96 %, trigger ASR only 15.26 %, natural-satisfier ASR 45.63 % — random crop/flip move the 4×4 corner patch, decoupling label from pattern at 32×32 resolution. The attacker controls teacher training in our threat model, so this strengthens the attack, not the defense. Raw logs kept in `runs_pilot/_superseded/` | Our DAR teachers are stronger than an offline-relabelled teacher at this scale; `--offline-relabel` reproduces the published procedure |
| 2026-12-07 | Teacher epochs 15 → 20 in the pilot | teacher loss still decreasing at epoch 15 | none |
