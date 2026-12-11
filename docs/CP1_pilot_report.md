# CP1 pilot validation report (2026-12-07)

**Scope:** one attack (DAR-S), one architecture (ResNet-S w=16), **one seed**,
CPU, 20 teacher epochs and 10 student epochs.  The pilot checks the pipeline
and the main phenomenon.  The numbers are **not final results**: there are no
confidence intervals and no significance tests, and the baselines are
incomplete.

Raw data: `runs_pilot/dar_s_rn16_s0/{log.jsonl,results.jsonl}`.  The
superseded run (offline relabelling) is in `runs_pilot/_superseded/`.

## Teacher (attacker)

| | CA | ASR (p* written) | NS-ASR (natural satisfiers) | target rate on natural D_KD samples |
|---|---|---|---|---|
| DAR-S teacher, online relabel | 76.06 | 93.02 | 88.06 | 89.73 |
| DAR-S teacher, offline relabel (superseded v1, 15 ep) | 75.96 | 15.26 | 45.63 | 50.65 |

D_KD holds 768 rule-satisfying images (691 of them non-target), 5.1 % of 15,000.

## Students (15k unlabelled D_KD unless noted; %)

| Method | Labels? | CA | ASR | NS-ASR | RA | wall-clock (s) |
|---|---|---|---|---|---|---|
| Standard KD (τ=4) | no | 72.37 | **78.20** | 78.89 | 18.39 | 231 |
| KD + CE (α=0.3) | yes | 73.05 | 61.23 | 66.10 | 32.21 | 217 |
| CutMix-KD | no | 68.00 | 85.43 | 86.57 | 12.41 | 188 |
| Label-filter KD (drops 3,502 samples where teacher ≠ label) | yes | 72.98 | 4.90 | 14.71 | 72.04 | 160 |
| **TCD** (θ=0.5, Π=85 ops) | no | **73.15** | **2.92** | 7.89 | 73.14 | 483 + audit 912 |

Audit: 2,412 flagged samples (16.1 % of D_KD); precision against the rule
0.25; recall of non-target rule satisfiers 0.873; 32 of 85 operators retained.
The true operator (sp4@28,28) and its covering window (sp8@24,24) had the
most spatial hits.  The low-frequency operators had many hits as well (76–183):
these are false flags, consistent with genuinely portable low-frequency
colour evidence.

## What the pilot shows (single seed)

1. **RQ1/RQ2 – persistence reproduced at small scale.**  Standard clean-data
   KD transfers the DAR-S backdoor: student ASR is 78.2 % when the teacher's is 93.0 %.
   Adding CE on true labels reduces ASR only partly (61.2 %).  CutMix-KD makes it worse
   (85.4 %).  The BadNets control (trigger absent from D_KD) has **not yet been run**.
2. **RQ4 – TCD reduces ASR from 78.2 % to 2.9 % with no clean-accuracy loss**
   (73.15 vs 72.37) in the unlabelled setting.
3. **Skeptical finding: with labels, a trivial baseline matches TCD.**
   Label-filter KD discards samples whose teacher prediction disagrees with
   the label.  It reaches ASR 4.9 % at CA 73.0 %.  TCD's contribution is therefore
   limited to the setting where D_KD is unlabelled (standard KD, and DAR's
   proxy-data setting such as COCO→ImageNet).  It is also limited to cases
   where the target class is the satisfiers' true class.  The manuscript must
   say this, and label-filter KD must appear in every table.
4. **The audit is imprecise** (precision 0.25).  TCD tolerates this here
   (no CA loss), but the cost of false flags must be measured on a clean
   teacher.  So must the sensitivity to θ and m_min.
5. **Cost:** the audit took 15 min, longer than training a student.  It
   dominates on CPU.  Stage B scored all 15k samples under 32 operators; a
   precision fix (e.g., requiring class concentration of the flipped
   predictions) would also cut cost.

## Required before CP2 (in this order)

* Controls: clean teacher (false-flag cost), BadNets (KD should remove it).
* DAR-F, then DAR-S-off / DAR-Fmid with restricted Π (unseen operators), DAR-AP (adaptive), SEM.
* Seeds 1–2 for every cell; TCD ablations (no-CF, no-TC, no-mining, θ sweep).
* Repair baselines FT/NAD/CLP/FP; ViT family; cross-architecture student.
* At the measured cost (~50 min per cell on this CPU), the reduced grid
  (≈ 8 attacks × 2 archs × 3 seeds) needs ≈ 40–60 CPU-hours.  That is not
  feasible in-session, because jobs stop after each reply.  A GPU, or many
  continued sessions, is needed.
