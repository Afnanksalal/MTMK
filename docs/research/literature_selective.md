# Selective classification beyond max-softmax: literature for CCD v2

> **Historical review (2026-12-12).** This is one of four independent reviews written before CCD v2 was frozen (see [`CCD_V2_PLAN.md`](CCD_V2_PLAN.md)). The ranked designs in section 4 are proposals. Statements about "our" results refer to CCD v1. The method that was tested is in [`PREREGISTRATION_CCD2.md`](../PREREGISTRATION_CCD2.md) and its results are in [`RESULTS_CCD2.md`](../RESULTS_CCD2.md). Citations were not re-checked after this date.

Scope: post-hoc and trained confidence scores, learning to defer, and failure prediction, read against our setting: causal TCNs under 100k parameters, simulated missingness, E2 validation sets of 76 to 139 windows with 3 to 10 percent errors, AURC on held-out subjects, paired subject bootstrap, Holm correction ([`docs/RESULTS.md`](../RESULTS.md), [`docs/METHODS.md`](../METHODS.md) sections 7 to 9).

## 0. Two facts that shape everything

1. **AURC only uses the ranking.** Temperature, Platt or isotonic scaling of one score cannot change AURC. A new selector helps only if it reorders windows relative to MSP.
2. **Four of our eight classification tasks are binary** (E2, E2act, E3, ECG12; `configs/tasks.json`). With two classes, max probability, margin and normalised entropy are monotone in the same logit difference. CCD's three output features are one signal there, and every reordering CCD made on those tasks came from the coverage coefficients, the part fitted on a handful of errors. On binary tasks the raw-logit margin, centred p-norm MaxLogit and DOCTOR also rank exactly like MSP. Gains there must come from outside the logit difference: raw logit scale, hidden features, extra forward passes, or input metadata.

## 1. MSP is hard to beat

- **Hendrycks and Gimpel, ICLR 2017** ([arXiv:1610.02136](https://arxiv.org/abs/1610.02136)) introduced the MSP baseline.
- **Jaeger et al., "A call to reflect on evaluation practices for failure detection", ICLR 2023 oral** ([arXiv:2211.15259](https://arxiv.org/abs/2211.15259)). Across in-distribution failures and shifted inputs, plain softmax response was the best method overall. ConfidNet, Deep Gamblers and OOD scores (energy, Mahalanobis) did not beat it reliably; the OOD scores were often worse. Ensembles and MC dropout with a softmax-based score were the most consistent gains. This matches our result.
- **Feng et al., "Towards better selective classification", ICLR 2023** ([arXiv:2206.09034](https://arxiv.org/abs/2206.09034)). SelectiveNet, Deep Gamblers and Self-Adaptive Training gain by training a better classifier. Softmax response on that classifier beats their selection heads. This explains our CCD-SN result (worse than C in 50 of 56 pairs).
- **Galil, Dabbah and El-Yaniv, ICLR 2023** ([arXiv:2302.11874](https://arxiv.org/abs/2302.11874)). Across 523 ImageNet models, the training recipe (for example distillation) matters more than the score read from the model.
- **Cattelan and Silva, UAI 2024** ([arXiv:2305.15508](https://arxiv.org/abs/2305.15508)). After a good post-hoc fix, selective performance is almost entirely set by accuracy. A selector that "wins" AURC often wins through a more accurate predictor, so report E-AURC or AUROC of correctness next to AURC.
- **Zhu et al., ECCV 2022** ([arXiv:2303.02970](https://arxiv.org/abs/2303.02970)) and **Xia et al., ICLR 2025** ([arXiv:2403.14715](https://arxiv.org/abs/2403.14715)). Calibration-oriented training such as label smoothing can worsen the ranking of right against wrong predictions. This is consistent with temperature scaling not helping us.

In short, beating MSP from the same network's outputs with few labels is rare. Reliable wins come from a more diverse or better predictor (ensembles) or from information MSP cannot see.

## 2. Candidates

Each entry covers mechanism, data, cost, evidence against MSP, and fit to our pipeline.

### 2.1 Post-hoc scores from one network

- **MaxLogit-pNorm** (Cattelan and Silva 2024; builds on LogitNorm, Wei et al., ICML 2022, [arXiv:2205.09310](https://arxiv.org/abs/2205.09310)).
  - Mechanism: centre the logits, divide by their p-norm, take the maximum.
  - Data and cost: one scalar p tuned on validation, or fixed in advance. No runtime cost.
  - Evidence: large gains on ImageNet models whose MSP ranking is "broken"; small gains on well-behaved models.
  - Fit: constant on binary tasks, so useless there. A low-risk swap on E1, E1eeg, E2cap and ECG1, but our C is already well ranked.
- **Raw-logit margin, RL-conf-M** (Liang, Peng and Sun, TMLR 2024, [arXiv:2405.05160](https://arxiv.org/abs/2405.05160)). More reliable than MSP under label and covariate shift. It equals MSP on binary tasks; worth one secondary test on the four-class tasks.
- **MaxLogit and energy** (Hendrycks et al., ICML 2022, [arXiv:1911.11132](https://arxiv.org/abs/1911.11132); Liu et al., NeurIPS 2020, [arXiv:2010.03759](https://arxiv.org/abs/2010.03759)). Built for OOD detection; worse than MSP at ranking errors (Jaeger et al.). They are the only logit scores that differ from MSP on binary tasks. Use them as an out-of-support signal (section 2.4), not as the ranking score.
- **DOCTOR** (Granese et al., NeurIPS 2021, [arXiv:2106.02395](https://arxiv.org/abs/2106.02395)). Its gains come mainly from the input-perturbation variant. The black-box score, 1 minus the sum of squared probabilities, ranks like MSP on binary tasks. Skip it.

### 2.2 Trained confidence heads and learning to defer

- **ConfidNet** (Corbière et al., NeurIPS 2019, [arXiv:1910.04851](https://arxiv.org/abs/1910.04851)). A head regresses the true-class probability, trained on training-set predictions where errors are rare. The authors note this weakness.
- **SelectiveNet** (Geifman and El-Yaniv, ICML 2019, [arXiv:1901.09192](https://arxiv.org/abs/1901.09192)), **Deep Gamblers** (Liu et al., NeurIPS 2019, [arXiv:1907.00208](https://arxiv.org/abs/1907.00208)) and **Self-Adaptive Training** (Huang et al., NeurIPS 2020, [arXiv:2002.10319](https://arxiv.org/abs/2002.10319)). Feng et al. show their selection heads add nothing over softmax response; our CCD-SN confirms it.
- **CRL** (Moon et al., ICML 2020, [arXiv:2007.01458](https://arxiv.org/abs/2007.01458)) and flat-minima training (SWA or SAM; Zhu et al. 2022). Cheap training-time regularisers with reported gains over MSP on CIFAR. They help only by changing C itself, which re-opens every model comparison.
- **Learning to defer** (Madras et al., NeurIPS 2018, [arXiv:1711.06664](https://arxiv.org/abs/1711.06664); Mozannar and Sontag, ICML 2020, [arXiv:2006.01862](https://arxiv.org/abs/2006.01862)). These assume a human expert with labelled decisions. The part that transfers is deferring to another model (section 4, design 5).
- **DEGRE** (Hong et al., AAAI 2026, [proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/42473)). A small gate on an ensemble's mean confidence and member disagreement, with large reported AURC gains on medical imaging. Its calibration sets are far larger than ours, so the lesson is to keep any learned layer to very few inputs.

### 2.3 Feature-space density

Mahalanobis (Lee et al., NeurIPS 2018, [arXiv:1807.03888](https://arxiv.org/abs/1807.03888)), DDU (Mukhoti et al., CVPR 2023, [arXiv:2102.11582](https://arxiv.org/abs/2102.11582)) and the trust score (Jiang et al., NeurIPS 2018, [arXiv:1805.11783](https://arxiv.org/abs/1805.11783)) fit class-conditional statistics on *training* features.
- Data and cost: no validation errors needed. Class means and covariances of our 32-unit hidden layer are tiny.
- Evidence: strong for OOD detection, weak for ranking misclassifications (Jaeger et al.). The trust score reports gains on small tabular models.
- Fit: a detector for unseen layouts and stale inputs, not a replacement for MSP.

### 2.4 Input quality, missing modalities and shift

- **Conformal prediction with missing values** (Zaffran et al., ICML 2023, [arXiv:2306.02732](https://arxiv.org/abs/2306.02732); extension [arXiv:2405.15641](https://arxiv.org/abs/2405.15641); Fan et al., PMLR 300, 2026, [arXiv:2512.14221](https://arxiv.org/abs/2512.14221)).
  - Finding: marginal calibration hides under-coverage on some missingness patterns.
  - Fix: missing-data augmentation, which re-masks the calibration points with the test point's mask.
  - Relevance: this is the most direct theory for coverage-conditioned confidence. It measures the model's real behaviour under each mask instead of learning coverage coefficients from errors.
- **Quality-aware fusion** (QMF, Zhang et al., ICML 2023, [arXiv:2306.02050](https://arxiv.org/abs/2306.02050)) and **trusted multi-view classification** (Han et al., ICLR 2021, [arXiv:2102.02051](https://arxiv.org/abs/2102.02051)) weight each modality by its uncertainty. They are training-time architectures, too heavy for CCD v2, but they support using confidence from re-masked passes as a quality signal.
- **Plug-in SCOD** (Narasimhan et al., ICLR 2024, [arXiv:2301.12386](https://arxiv.org/abs/2301.12386)). When test inputs mix hard in-distribution and OOD cases, the optimal rejector combines MSP with an OOD density ratio; either score alone is suboptimal. This is the right framing for lead I and stale inputs.
- **Likelihood-ratio selection** (Heng and Soh, ICLR 2026, [arXiv:2505.15008](https://arxiv.org/abs/2505.15008)). Under covariate shift the Neyman-Pearson-optimal score is a likelihood ratio. Combining softmax and feature-distance scores beat either alone on vision and language tasks.
- **Calibrated selective classification** (Fisch et al., TMLR 2022, [arXiv:2208.12084](https://arxiv.org/abs/2208.12084)) trains a selector on many simulated shifts. It is CCD-like, but uses a large synthetic pool and a robust objective.
- **Failing loudly** (Rabanser et al., NeurIPS 2019, [arXiv:1810.11953](https://arxiv.org/abs/1810.11953)). Detect shift before trusting the model. This supports an explicit staleness or layout check.
- **ECG and wearables.** Applied work finds ensembles reject more robustly than single networks or MC dropout, and that rejection rates rise sharply on external data (Barandas et al. 2022, [PMC9707930](https://pmc.ncbi.nlm.nih.gov/articles/PMC9707930); Vranken et al., Eur. Heart J. Digital Health 2021). I found no paper combining missing leads with selective prediction.

### 2.5 Ensembles and cheap alternatives within 100k parameters on CPU

- **Deep ensembles** (Lakshminarayanan et al., NeurIPS 2017, [arXiv:1612.01474](https://arxiv.org/abs/1612.01474); Ovadia et al., NeurIPS 2019, [arXiv:1906.02530](https://arxiv.org/abs/1906.02530)). The best selector under shift in most benchmarks and in ours. Three half-width members fit 100k parameters at about 3 times the latency, still well inside 10 ms.
- **SPTD, selective prediction via training dynamics** (Rabanser et al., TMLR 2025, [arXiv:2205.13532](https://arxiv.org/abs/2205.13532)).
  - Mechanism: score by how much saved checkpoints disagree with the final prediction, with later checkpoints weighted more.
  - Data and cost: no labels and no extra training; checkpoints come free from our 25 to 40 epoch runs. Inference costs K passes.
  - Evidence: state of the art on standard benchmarks; covers regression and time series.
- **Snapshot ensembles** (Huang et al., ICLR 2017, [arXiv:1704.00109](https://arxiv.org/abs/1704.00109)), **FGE** (Garipov et al., NeurIPS 2018, [arXiv:1802.10026](https://arxiv.org/abs/1802.10026)) and **SWAG** (Maddox et al., NeurIPS 2019, [arXiv:1902.02476](https://arxiv.org/abs/1902.02476)). Members from one training run. They fall between a single model and a deep ensemble (Ashukha et al., ICLR 2020, [arXiv:2002.06470](https://arxiv.org/abs/2002.06470)).
- **Weight-sharing ensembles**: BatchEnsemble (Wen et al., ICLR 2020, [arXiv:2002.06715](https://arxiv.org/abs/2002.06715)) adds rank-1 vectors per layer, under 5 percent more parameters. Packed-Ensembles (Laurent et al., ICLR 2023, [arXiv:2210.09184](https://arxiv.org/abs/2210.09184)) uses grouped convolutions under a fixed budget. Masksembles (Durasov et al., CVPR 2021, [arXiv:2012.08334](https://arxiv.org/abs/2012.08334)) is a structured-dropout middle ground. MIMO (Havasi et al., ICLR 2021, [arXiv:2010.06610](https://arxiv.org/abs/2010.06610)) needs spare capacity, so it is risky at width 32.
- **Test-time augmentation** (Wang et al., Neurocomputing 2019, [arXiv:1807.07356](https://arxiv.org/abs/1807.07356)).
  - Evidence: Ashukha et al. find TTA helps both single models and ensembles. Shanmugam et al. (ICCV 2021) show naive TTA can hurt, so the choice of augmentation matters.
  - Our natural augmentation is extra masking from the *training* scenarios: drop one more channel, or add a short gap. The spread of predictions then measures "this prediction rests on a fragile channel". CCD tried to learn that from coverage statistics; TTA measures it.
- **MC dropout** (Gal and Ghahramani, ICML 2016, [arXiv:1506.02142](https://arxiv.org/abs/1506.02142)). About equal to MSP for us: at dropout 0.1 the passes are too similar.
- **Distillation** (Hydra, Tran et al. 2020, [arXiv:2001.04694](https://arxiv.org/abs/2001.04694)) compresses an ensemble into one network when the ensemble does not fit on the device.

## 3. Small calibration sets

- With tens of errors, do not fit free coefficients on top of MSP. Use one of:
  - scores with no fitted parameters;
  - one or two scalars chosen on validation data;
  - models that fix the MSP term and shrink everything else towards zero.
- Learn then Test (Angelopoulos et al. 2021, [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)) and conformal risk control (ICLR 2024, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)) choose a *threshold* with finite-sample guarantees. They do not change the *ranking*, so they cannot lower AURC. They are the right tool for the deployed reject threshold and for E4. On selective regression see also Zaoui et al. (NeurIPS 2020, [arXiv:2006.16597](https://arxiv.org/abs/2006.16597)) and Geifman and El-Yaniv (NeurIPS 2017, [arXiv:1705.08500](https://arxiv.org/abs/1705.08500)).
- **Cross-fitting gives more errors.** Following stacking (Wolpert 1992), inner K-fold models over the training subjects produce out-of-fold predictions for every training subject. That is 5 to 10 times more errors than the validation split, at the cost of K extra small trainings. ConfidNet failed by learning from in-sample predictions, which are almost all correct.
- **Repeated mask draws are not independent errors.** Our 4 draws per validation subject inflate the apparent sample size about 4 times, which makes the coverage coefficients look more certain than they are. Cross-validate any tuning grouped by subject.

## 4. Ranked shortlist: CCD v2 designs

Ranked by my estimate of the chance of beating MSP under our protocol.

**1. Mask-resampling ensemble (TTA over training missingness), optionally plus SPTD checkpoints.**
- Score: the mean max probability over K = 8 to 16 passes of C. Each pass adds an extra mask drawn from the training scenarios; optionally add 3 to 5 saved checkpoints.
- Data: no labels and no fitting. Pre-register the augmentation strength.
- Why: ensembling is the one approach that beat MSP here and in the literature, and this aims its diversity at channel dependence.
- Cost: K times the latency, under 1 ms for most tasks. Check ECG12 at p95.
- Limit: it cannot simulate staleness or lead I.

**2. Parameter-matched small ensemble.**
- Design: 3 half-width TCNs, or Packed-Ensembles or BatchEnsemble, matched to C's parameter count.
- Why: tests whether the C-ens gains survive a fair budget.
- Caveat: it changes accuracy too, so report E-AURC.

**3. Shrunk residual CCD on cross-fitted errors.**
- Model: logit P(correct) = a + b·logit(MSP) + Σ γ_j·coverage_j.
- Constraints: b fixed at 1 or given a strong prior, γ under an L2 penalty chosen by subject-grouped CV, and monotone in coverage.
- Training data: inner-fold out-of-fold predictions plus validation, with each subject weighted once.
- Why: it fixes the diagnosed failure and reduces to MSP when coverage carries no signal. Expect gains only where coverage really shifts reliability (E4, perhaps E1).

**4. Mask-matched recalibration (after Zaffran et al.).**
- Design: for each channel layout in the training scenarios, re-mask all validation windows to that layout and fit a temperature and an offset per layout, shrunk towards the pooled fit. At test time, rank by the calibrated P(correct) for the window's layout.
- Why: within a layout it is monotone in MSP, so it reorders only *across* layouts, which is exactly the coverage question, using measured model behaviour.
- Risk: per-layout offsets still rest on few errors.

**5. Out-of-support gate with fallback to A (SCOD-style).**
- Design: a fixed rule flags stale channels (constant or repeated runs) and mask patterns not seen in training, optionally backed by an energy or Mahalanobis score on the hidden layer.
- Action: rank flagged windows last, or route them to zero-fill model A. A held up where C broke: 74 against 64 percent accuracy on lead I, 72 against 47 percent on stale ECG1.
- Why: it targets the scenarios where no reranking of C can help.
- Caveat: it is partly routing, not pure selection, so pre-register it as a separate hypothesis. Set the thresholds on training data only.

## 5. Pitfalls

- **Calibration is not selection.** Temperature, Platt or isotonic scaling cannot change AURC.
- **Binary tasks.** Output-only rescoring equals MSP on E2, E2act, E3 and ECG12. Drop the margin and entropy features there; they are collinear with MSP.
- **Accuracy confound.** Ensembles and TTA change the prediction as well as the score. Report E-AURC or AUROC of correctness alongside AURC.
- **Pseudo-replication.** Mask draws of the same subject are correlated. Tune with subject-grouped CV and weight each subject once.
- **Power and multiplicity.** Effects are around 0.001 to 0.003 AURC, and 47 Holm-corrected tests had little power. Pre-register fewer primary tests (for example one per design, pooled across tasks with a stratified bootstrap) and fix all hyperparameters before scoring any test fold, as D18 did.
- **Scenario leakage.** TTA masks, gates and layouts come from the training scenarios only. Lead I and stale values must stay unseen.
- **Fair budgets.** Compare at equal parameters and latency. C-ens currently exists only for E2, E2act and ECG12.
- **Regression (E4).** The literature on selective regression is thin. Rank by predicted or ensemble variance; use conformal risk control only to set the threshold.
