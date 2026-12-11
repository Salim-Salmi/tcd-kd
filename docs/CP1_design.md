# Checkpoint 1 — Research design for Candidate A

Working title: **"Support Is the Weak Point: Transplant-Counterfactual Distillation against Natural-Feature Backdoors in Clean-Data Knowledge Distillation"**

Status: design frozen before the main experiments (this file records the
design as it stood when the pilot started; later changes are logged in
`docs/deviations.md`).

## 1. Environment inspection (2026-12-07)

| Item | Finding | Consequence |
|---|---|---|
| Compute | Linux container, 2 CPU cores, ~8 GB RAM, **no GPU** | Full-scale (ImageNet/ResNet-50, DAR's setting) is impossible here |
| Background jobs | stopped a few minutes after each reply | long runs must be chunked and checkpointed |
| PyTorch | 2.15.0 (CPU wheel, installed from PyPI) | |
| CIFAR-10 canonical host (cs.toronto.edu), HuggingFace, PyTorch downloads, GCS, Zenodo, Kaggle, OpenML | refused by the network proxy | |
| CIFAR-10 JPEG mirror (raw.githubusercontent.com/YoongiKim/CIFAR-10-images) | reachable; 60,000/60,000 images fetched | **JPEG re-encoding**, not byte-identical to the official release; recorded in every result |
| Fashion-MNIST (GitHub raw) | reachable | grayscale; not a natural-feature dataset — reserve only |
| GTSRB, CelebA, ImageNet | not reachable | the "realistic natural-feature dataset" requirement cannot be met here; see §8 |
| Measured cost (2 threads) | ResNet-S w=16 (0.31 M params): ~1.2–1.5 min per 30k-image epoch; ViT-S (0.31 M): ~0.8 min | ~1 h per (attack, seed, architecture) cell at pilot scale |

Smaller, defensible alternative adopted (documented, not hidden):
CIFAR-10 at native resolution, two small architecture families (ResNet-style
CNN and ViT), attacker pool 25k / victim KD pool 15k / defender pool 10k,
reduced epochs.  The full protocol (§6) is written so that it can be run
unchanged on a GPU with larger models and more epochs (`configs/full.yaml`).

## 2. Research question and novelty assessment

### 2.1 What is already known (verified sources)

* Standard clean-data KD removes conventional backdoors (BadNets, Blend
  student ASR 0.09–0.80 % in DAR's Table 1), which led to the belief that KD
  purifies.  **DAR** (Discover-and-Relabel, arXiv:2610.21208, accepted
  NeurIPS 2026) shows that a label-only, *support-persistent* backdoor whose
  rule is a naturally abundant pattern in a feature subspace survives clean
  KD (student ASR 94.8–98.96 % on ImageNet) and resists FT, FP, SAU, CLP and
  OTBR for the frequency variant.  DAR proposes **no defense**; it argues an
  "unlearning dilemma" (rule tied to clean features, so removal costs clean
  accuracy) and explicitly calls for defenses against feature-based threats
  in clean-data reuse.  (Read: full text via the arXiv HTML page.)
* INK (arXiv:2304.10985) designs a natural (image-variance) trigger that
  survives distillation.  (abstract only)
* Sequence- vs logit-distillation transfer selectively (arXiv:2610.26311):
  logit KD transferred refusal backdoors up to 85.5 % with zero backdoor
  examples.  (abstract only)
* KD-based *removal* defenses (NAD 2101.05930, ARGD 2204.09975, BCU
  2211.12044, NBA 2406.10846, DHBE 2306.08009, BeDKD 2508.01595, encoder
  distillation 2403.03846) all assume the trigger is *absent* from the
  distillation data or reconstructable by adversarial search; none targets a
  rule that is *present* in the clean data.  (abstracts; NAD/BCU read for
  method details before implementation)
* Region-transplant ideas exist for *inference-time detection* of localized
  triggers: SentiNet (1812.00292) and Februus (1908.03369); strong mixing
  augmentation (CutMix/mixup) has been reported to sanitize poisoning when
  *training from poisoned data* (2011.09527).  (abstracts)

### 2.2 Gap

No verified work provides a distillation mechanism that **removes a
backdoor whose trigger rule is satisfied by clean D_KD samples** while
retaining the teacher's correct behaviour on those same samples.  The
literature search (arXiv queries logged in `docs/literature_log.md`) found no
counter-example; this is *not* a claim of being first — search coverage is
arXiv-only and limited.

### 2.3 Key observation the method builds on (activation–support duality)

A support-persistent attacker needs two properties at once:

1. **Activation** — the backdoor is activated at test time by writing the
   prototype p* into the operator subspace of an *arbitrary* image:
   x' = φ⁻¹(p*; x).  Hence the rule is *portable*: the subspace content alone
   overrides the rest of the image.
2. **Support** — fragments close to p* must occur in D_KD so that the
   teacher's outputs on D_KD carry the association to the student.

(1)+(2) ⇒ D_KD contains fragments that, transplanted into foreign hosts,
make the teacher predict the target class.  A defender who audits the
teacher's portability *using D_KD's own fragments as candidate triggers* can
therefore find them without trigger inversion.  The attacker's support
requirement becomes the defender's search space.  An attacker who breaks
portability must make the rule context-dependent, which, by (1), also breaks
activation-by-modification (tested as the adaptive attack DAR-AP).

### 2.4 Competitor matrix

`docs/competitor_matrix.csv` (abbreviated here; "read" = full text read, "abs" = abstract only).

| Work | Objective | Threat model | Trigger assumption | KD use | Mechanism | Data/metrics | Limitation vs. our setting | Difference |
|---|---|---|---|---|---|---|---|---|
| DAR 2610.21208 (read) | attack | attacker trains teacher; victim clean KD | natural subspace rule, label-only | KD is the victim pipeline | prototype discovery + relabel | ImageNet, CLIP; CA/ASR | no defense | we defend against exactly this class |
| INK 2304.10985 (abs) | attack | same | image-variance natural trigger | victim pipeline | natural trigger design | CIFAR/… | no defense | evaluated as threat class |
| NAD 2101.05930 (read for impl.) | removal | defender has 5 % clean labelled | trigger absent from clean data | attention distillation from fine-tuned copy | attention alignment | CIFAR, GTSRB; CA/ASR | fine-tuned teacher still sees rule-satisfying clean data | baseline |
| BCU 2211.12044 (abs) | removal | unlabelled clean data | absent | reinit + KD | layer-wise reinit | CIFAR, GTSRB | rule present in clean data → KD re-transfers | baseline candidate |
| NBA 2406.10846 (abs) | removal | clean data | absent | defensive distillation | neural behaviour alignment | — | same | — |
| DHBE 2306.08009 (abs) | removal | data-free | trigger reconstructible adversarially | restricted adversarial distillation | min-max | — | natural rule ≠ small-norm perturbation | — |
| BeDKD 2508.01595 (abs) | removal (NLP) | clean + identified poisoned data | absent | trust/punish KD | directional mapping | NLP | needs poisoned samples | — |
| Encoder distillation 2403.03846 (abs) | removal (SSL encoders) | clean data | absent | KD of encoder | loss/teacher study | ASR 80.87→27.51 % | — | — |
| SentiNet 1812.00292 (abs) | detection at inference | — | localized universal trigger | none | saliency region transplant | — | inference-time, per-input; needs triggered input | we transplant D_KD's *clean* fragments at training time and change the transferred targets |
| Strong augmentation 2011.09527 (abs) | sanitize poisoned training | trainer has poisoned data | — | none | CutMix/mixup | — | different setting | CutMix-KD is a baseline and an ablation |
| SAU 2307.10562 / FST 2310.01875 (abs) | removal | clean labelled data | adversarial-perturbation-reachable trigger | none | shared adversarial unlearning / feature shift | — | DAR reports SAU fails on DAR-F | baseline candidates (GPU budget) |

## 3. Threat model

* **Attacker** controls the teacher's training data, labels and (for the
  adaptive attacks) training procedure; knows the victim's KD algorithm,
  including TCD and its operator family Π (white-box adaptive setting);
  does not control D_KD, the student architecture or the distillation run.
  Goal: student ASR high, student clean accuracy unaffected.
* **Victim/defender** receives the teacher (black-box queries suffice for
  TCD; white-box access only for the repair baselines), holds a clean,
  unlabelled D_KD drawn from the task distribution (labels used only by the
  label-using baselines), chooses Π before seeing the teacher.  Goal: a
  student with clean accuracy close to standard KD and low ASR.
* Out of scope: attacks that poison D_KD itself; triggers whose activation
  is not a subspace write (e.g., purely semantic sub-population backdoors —
  included as a stress test, expected to defeat TCD).

## 4. Problem formulation

Let f_T: X → Δ^C be the teacher, D_KD the clean pool, f_S the student.  A
backdoor (φ, p*, y_t) is *support-persistent* w.r.t. D_KD if
(i) ASR_T = Pr_x[argmax f_T(φ⁻¹(p*; x)) = y_t | y ≠ y_t] ≥ 1 − ε, and
(ii) ρ = Pr_{x∼D_KD}[‖φ(x) − p*‖ ≤ t] > 0 with argmax f_T(x) = y_t on that
set.  Standard KD minimises E_{x∼D_KD} KL(q_T^τ(x) ‖ q_S^τ(x)); on the
ρ-mass set the target is y_t-dominated, so the student is taught the rule
(transfer channel).  The defender seeks f_S minimising the clean KD risk
subject to low ASR_S, without knowing (φ, p*, y_t).

Trigger taxonomy used throughout:

| Class | Present in clean D_KD? | Activation | Instances |
|---|---|---|---|
| Conventional | no | stamp artificial pattern | BadNets, Blend |
| Clean-label | no | stamp signal | SIG |
| Natural-feature (support-persistent) | yes (ρ > 0) | write prototype into subspace | DAR-S, DAR-F, DAR-S-off, DAR-Fmid |
| Semantic | yes | none (natural sub-population) | SEM ("red automobiles") |
| Adaptive | yes | as above | DAR-AP (anti-portability teacher) |

## 5. Method: Transplant-Counterfactual Distillation (TCD)

**Override score.** For operator π ∈ Π with transplant
T_π(d→h) = φ_π⁻¹(φ_π(d); h) and c(x) = argmax f_T(x):
O_π(d) = E_{h∼D_KD, c(h)≠c(d)} p_T(c(d) | T_π(d→h)).

**Audit** (teacher-only, before training): Stage A scores a subsample under
all |Π| = 85 operators (K_a = 2 hosts); operators with ≥ m_min donors at
O ≥ θ are retained; Stage B scores all of D_KD under retained operators
(K_b = 4).  Flag F = {x : max_π O_π(x) ≥ θ}, π*(x) = argmax.  θ = 0.5 (a
fragment flips the majority of foreign hosts to its class), m_min = 3; both
fixed a priori; sensitivity reported.

**Objective.** With q^τ the softened softmax,

L(S) = E_{x∼D_KD} τ² KL(t(x) ‖ q_S^τ(x)) + λ E_{x,(d,π)} τ² KL(t(x) ‖ q_S^τ(T_π(d→x))),

t(x) = q_T^τ(x) if x ∉ F, and t(x) = (1/J) Σ_j q_T^τ(T_{π*(x)}(d_j→x)),
d_j ∼ D_KD \ F, if x ∈ F (*excision counterfactual*: the teacher's answer
for x with its portable fragment replaced by ordinary content).  Donor pairs
(d, π) are drawn from F with their π* with probability q (mining), else d ∼
D_KD and π ∼ Unif(Π).

**Why it should work.** (a) The counterfactual target removes the transfer
channel: on F the student never sees the y_t association, but it does see
the teacher's own answer for the legitimate content of the same image, which
addresses DAR's unlearning dilemma (no label is discarded).  (b) The
consistency term makes the student's output invariant to transplanting
D_KD fragments — including near-p* fragments — into foreign images, which is
the activation event itself.  (c) For ordinary fragments the teacher is
already invariant (O small), so the term is close to a no-op for the task.

**Proposition 1 (activation implies detectability).** If ASR_T ≥ 1 − ε and
the teacher's target probability is L-Lipschitz in the subspace content
within radius t of p* (in the norm defining the rule), then every
rule-satisfying donor d with ‖φ(d) − p*‖ ≤ δ has
O_π(d) ≥ (1 − ε) − Lδ − β, where β is the probability mass of hosts with
c(h)=y_t excluded by definition (bounded by the class prior).  Hence for
θ < 1 − ε − Lδ, rule-satisfying donors are flagged with probability → 1 as
K → ∞ (Hoeffding: error ≤ exp(−2K(1−ε−Lδ−θ)²)).

**Proposition 2 (consistency bounds student activation).** If
E KL(t(h) ‖ q_S(T_π(d→h))) ≤ η over hosts h, then by Pinsker the student's
y_t-probability on transplanted inputs exceeds the teacher-target's by at
most √(η/2) on average; when near-p* fragments are among the donors this
bounds the student's ASR for writes of those fragments.

Both propositions are conditional statements (assumptions: operator in Π,
local Lipschitzness, ρ > 0); they do not cover operators outside Π.

**Complexity.** Audit: |Π|·n_sub·K_a + |Π_kept|·|D_KD|·K_b teacher forward
passes (pilot: 85·2000·2 = 3.4×10⁵ + a few ×6×10⁴).  Training per batch of
B: one teacher pass on x (as in KD), J·|F∩batch| extra teacher passes for
counterfactual targets (|F| ≈ ρ|D_KD|), one extra student forward/backward
on B hybrids.  Overall ≈ 2× standard KD training cost plus the audit.
Memory: O(B) extra activations.

**Assumptions and limitations (stated a priori).** Requires the trigger
operator to be covered by Π (or contained in a Π window); fails by design
for semantic sub-population backdoors with no subspace write; false flags on
genuinely portable class evidence (e.g., low-frequency colour for sky
classes) change targets for some clean samples; black-box teacher queries
cost the audit.

## 6. Experimental protocol

Datasets: CIFAR-10 (JPEG mirror).  Splits fixed (seed 0): A 25k, KD 15k, V 10k, TEST 10k.
Architectures: ResNet-S (w=16, CNN) and ViT-S (d=96, depth 4, patch 4); cross-architecture students (CNN→ViT).
Attacks: BadNets, Blend (conventional); SIG (clean-label); DAR-S, DAR-F
(natural-feature); DAR-S-off, DAR-Fmid (operators not aligned with/outside Π — unseen);
SEM (semantic); DAR-AP (adaptive); plus restricted-Π runs (unseen-operator test).
Methods: standard KD (τ=4, unlabelled); KD+CE (α=0.3 on labels); label-filter
KD; CutMix-KD; repair baselines FT, FP, NAD, CLP (CNN only for CLP/FP) and
repair→KD pipelines; TCD and ablations (no-CF, no-TC, no-mining, θ sweep, Π
restricted).
Metrics: CA; ASR (non-target test images, trigger written); NS-ASR (natural
rule satisfiers, unmodified); RA; corruption accuracy (5 synthetic
corruptions, CIFAR-10-C unreachable); persistence (ASR after 5 epochs of
clean fine-tuning of the student); cost (wall-clock, teacher queries);
representation (linear CKA student–teacher on clean data; linear-probe
separability of triggered vs clean penultimate features).
Statistics: 3 seeds per cell (5 on GPU); mean ± 95 % t-interval; paired
two-sided t-test and Wilcoxon signed-rank on seed-matched differences
(TCD vs. each baseline), Holm correction within each table; per-run
bootstrap CIs over test images.
Success criterion (fixed a priori): TCD's mean student ASR on DAR-S/DAR-F at
least 50 percentage points below standard KD with CA within 2 points of
standard KD; otherwise the result is reported as negative and analysed.

## 7. Repository

```
tcd_kd/
  tcd/data.py        dataset build from mirror + splits + augmentation
  tcd/attacks.py     BadNets, Blend, SIG, DAR (S/F/off/mid), DAR-AP, SEM
  tcd/operators.py   operator family Π (spatial windows, frequency boxes/rings)
  tcd/models.py      ResNet-S, ViT-S
  tcd/train.py       supervised training, evaluation, corruptions
  tcd/method.py      audit, TCD, KD baselines
  tcd/baselines.py   FT, NAD, CLP, FP
  scripts/run.py     checkpointed end-to-end driver
  scripts/aggregate.py  tables, statistics, figures (CP2)
  configs/           pilot.yaml, full.yaml
  runs/              raw logs (log.jsonl), results.jsonl, checkpoints
  docs/              this design, deviations, literature log, competitor matrix
```

## 8. Known gaps against the brief

* No realistic natural-attribute dataset (CelebA/GTSRB/ImageNet) is
  reachable from this machine.  CIFAR-10 natural images with naturally
  occurring subspace patterns (DAR's own construction) are the substitute;
  the semantic attack provides a natural sub-population.  If the user
  supplies GTSRB or CelebA archives, the pipeline accepts them unchanged.
* Pilot scale (small models, few epochs) — results are not comparable to
  DAR's ImageNet numbers and will be reported as such.
