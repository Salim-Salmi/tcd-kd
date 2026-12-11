# Skeptical reviewer assessment — "Support Is the Weak Point: Label-Free Transplant-Counterfactual Distillation"

Written as a critical IEEE TIFS / TDSC-style reviewer would, after the final runs.  Numbers refer to `results/summary.csv` and Table II of the manuscript.

## Verdict

**Major revision in its current form; not yet ready for a Q1 security journal.**

* **Idea:** clear, well-motivated and, as far as an arXiv-only search shows, not previously published. This is the activation–support duality used to audit the teacher with the distillation set's own fragments.
* **Effect:** large and consistent at small scale. Across three DAR-S seeds, student ASR falls from about 80–90 % under standard KD to under 5 % with TCD, without labels.
* **Weak point:** the evidence base is the problem, not the idea.

A strong workshop paper or a short conference paper is realistic now. A Q1 journal needs the scale-up listed under "Minimum to reach a Q1 submission".

## Strengths

1. **A real gap.** DAR (NeurIPS 2026) shows that clean-data KD transfers support-persistent backdoors and proposes no defense. The paper addresses exactly this setting.
2. **A principled mechanism.** The method is not a recombination of KD, pruning and augmentation. The audit follows from the threat definition, and Proposition 1 makes the link explicit, under stated assumptions.
3. **Honest baselines.**
   * Label-filter KD, the obvious "cheap" defense, is included and shown to be competitive when labels exist.
   * CutMix-KD is shown to *worsen* transfer.
   * The clean-teacher accuracy cost of TCD is measured and reported.
4. **Informative ablation.** The ablation identifies the counterfactual targets as the active component.
5. **Reproducibility.** Every table and figure is regenerated from raw JSONL logs by one script, with fixed splits and seeds and logged environment details.

## Major weaknesses (each would be raised by a reviewer)

1. **Scale and realism.**
   * The setup is a 0.31 M-parameter CNN, CIFAR-10 at 32×32, 20/10 epochs and a JPEG-mirrored dataset. The teachers reach only 76–81 % clean accuracy.
   * DAR's own evidence is ImageNet/ResNet-50 and CLIP prompt tuning, so no claim about DAR at scale is supported.
   * The ViT family is implemented but not evaluated, so there is a single architecture.
2. **Attacker re-implementation.** Online relabelling was needed for the attack to work at this resolution. It strengthens the attacker, but it means our "DAR" is not exactly the published procedure.
3. **The operator family contains the attack's subspace.** The default Π includes the exact DAR-S 4×4 window and the DAR-F 5×5 low-frequency block. The off-grid test (DAR-S-off, one seed) is the only evidence beyond that, and it is still a spatial square window. A reviewer will ask for:
   * frequency rings outside Π (`dar_fmid` is implemented but not run);
   * colour-statistic rules;
   * learned-feature-direction rules.
4. **Statistical power.** There are three seeds for DAR-S and one seed elsewhere. The paired tests on three seeds have little power. The effect sizes are large, so the main DAR-S conclusion is unlikely to flip, but every DAR-F, off-grid and clean-control statement rests on one run.
5. **Audit precision and cost.**
   * Precision is 0.11–0.28: most flagged samples are clean.
   * On a clean teacher, TCD costs about 3 points of clean accuracy (one seed).
   * The audit takes longer than training a student (~12–16 min against ~4 min on 2 CPU cores).

   A practitioner would pay this cost for every teacher, including benign ones. The paper offers no remedy yet.
6. **No adaptive-attack evaluation.**
   * The anti-portability attacker (`dar_s_ap`) is implemented but not run.
   * An attacker who keeps the teacher's transplanted-target probability below θ is discussed but not evaluated.

   Security venues will require at least one adaptive experiment.
7. **Missing repair baselines.** FT, NAD, CLP and FP are implemented but not run. SAU and FST are not implemented. "TCD vs repair defenses" is therefore asserted only through DAR's own reported failures, not measured.
8. **The theory is modest.** Proposition 1 is a direct consequence of a Lipschitz assumption plus Hoeffding. Proposition 2 is Pinsker plus Jensen, and it does not reach the prototype p* without a student-smoothness assumption. Both are honest, but they are not a contribution by themselves.

## Minor issues

* The IEEEtran class is not installed in the build environment. The PDF uses an article fallback, so it must be recompiled with IEEEtran before submission.
* The abstract and intro mention "label-free" many times. Tighten them once the final story is fixed.
* The corruption-robustness and representation metrics from the CP1 protocol were dropped under the speed decision. Remove them from any claims, or run them.

## Minimum to reach a Q1 submission (in order of value per GPU-hour)

1. **Adaptive attacks.** Run DAR-AP and a θ-aware attacker (3 seeds).
2. **Operators outside Π.** Run DAR-Fmid and a colour-statistic rule, and restrict Π in both directions.
3. **More seeds.** Use 3 seeds for DAR-F, DAR-S-off and the clean control.
4. **Precision fix.** Add a precision criterion to the audit (for example, concentration of flipped predictions on one class), with θ and m chosen on a held-out clean teacher. Then report the clean-teacher cost again.
5. **Repair baselines.** Run FT, NAD, CLP and FP, and repair→KD.
6. **Scale.** Run one larger setting on GPU, either ResNet-18 on CIFAR-10 with 100+ epochs or a Tiny-ImageNet / ImageNet-subset proxy-KD experiment. Add a ViT student.

## Claims that the current evidence supports

* Clean, unlabelled KD transfers a natural-feature (support-persistent) backdoor at small scale; CutMix-KD does not prevent it.
* TCD removes most of the transferred ASR on spatial DAR (3 seeds) and frequency DAR (1 seed) without labels, at clean accuracy comparable to standard KD.
* With labels, label-filter KD is a strong, cheap alternative.
* TCD has a measurable clean-accuracy cost on clean teachers and a high audit cost.

## Claims it does not support

* Superiority over label-based filtering or over repair defenses.
* Robustness to adaptive attackers or to operators outside Π.
* Any statement about DAR at ImageNet scale.
* "First defense" priority: the novelty search covered arXiv only.
