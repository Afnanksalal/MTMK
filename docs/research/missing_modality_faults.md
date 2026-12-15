# Missing modalities, sensor faults and deferral: literature for the next CCD round

> **Historical review (2026-12-12).** This is one of four independent reviews written before CCD v2 was frozen (see [`CCD_V2_PLAN.md`](CCD_V2_PLAN.md)). Its expected gains are hypotheses. The frozen method is in [`PREREGISTRATION_CCD2.md`](../PREREGISTRATION_CCD2.md); the measured effect of fault-to-mask, routing and the masking ensemble is in [`RESULTS_CCD2.md`](../RESULTS_CCD2.md) sections 2 and 3. Citations were not re-checked after this date.

Scope: why our mask-aware model C breaks on unseen layouts (ECG lead I only) and on stale values reported as observed, and what the literature says about fixing that and about deferring on it. Read against [RESULTS.md](../RESULTS.md) and [DESIGN.md](../DESIGN.md). Selective-prediction scores (MSP, ensembles, SPTD, SCOD theory) are covered in [literature_selective.md](literature_selective.md) and only referenced here.

Source status: I read abstracts of the 2025 and 2026 preprints cited (not peer reviewed) and search summaries for older papers. I ran no code; statements about our pipeline are hypotheses.

## 0. Findings that matter most

1. The stale scenario uses the same spans as `block` ([DESIGN.md](../DESIGN.md) section 7). C scores AURC 0.149 on ECG1 block and 0.453 on ECG1 stale. If a detector turns stale spans into ordinary missing spans, C should return to roughly its block performance. That is the largest and cheapest gain on the table (hypothesis, to be tested).
2. Lead I is outside the training mask range. Training keeps at least ceil(0.25 x 12) = 3 leads; lead I is 1 of 12. A published benchmark finds that dropout training protects only up to the highest dropout rate seen in training (MuteBench, below). Extending the training range is a direct test.
3. I found no paper that shows a signal-quality index improving AURC of a deep classifier over max-softmax. The evidence for quality indices is as detectors of unusable input, which is what we need for stale and lead-off faults, not for ranking ordinary errors.

## 1. Robustness to missing modalities and channels

### 1.1 Methods

| Method | Mechanism | Cost | Evidence | Fit to our pipeline |
|---|---|---|---|---|
| Modality dropout (ModDrop, Neverova et al., TPAMI 2016, [arXiv:1501.00102](https://arxiv.org/abs/1501.00102); Parthasarathy and Sundaram, ICMI 2020, [arXiv:2010.00734](https://arxiv.org/abs/2010.00734)) | Zero whole modalities at random during training | No extra parameters; same training time | Gains up to 17 percent on frame-level ablations in audio-visual emotion recognition | Already in use (our channel and block augmentation). The open question is the range of the mask distribution, not the idea. |
| Random lead masking (Oh et al., CHIL 2022, [arXiv:2203.06889](https://arxiv.org/abs/2203.06889)) | Mask random ECG leads during self-supervised pretraining so the encoder works with any lead set | Pretraining on unlabelled ECG | Authors report robustness to arbitrary lead subsets | Closest published analogue to ECG12 and lead I. Our training masks stop at 3 leads. |
| Adaptive and inherited masking (LSM-2, Xu et al., [arXiv:2506.05321](https://arxiv.org/abs/2506.05321), 2025) | Learnable mask tokens cover both real and artificial gaps during masked pretraining on 40M hours of wearable data | Far beyond our CPU budget | Holds up under targeted missingness | Idea only: train with real gaps present, not just synthetic ones. |
| Knowledge distillation (Wang et al., KDD 2020, [doi:10.1145/3394486.3403234](https://dl.acm.org/doi/10.1145/3394486.3403234)) | Train on all modalities, distil into students that see fewer | One extra training stage | Gains over imputation baselines in the paper | Cheap variant: C at full coverage is the teacher; the student is the same TCN fed randomly masked input. |
| SMIL (Ma et al., AAAI 2021, [arXiv:2103.05677](https://arxiv.org/abs/2103.05677)) | Bayesian meta-learning to reconstruct a missing modality's features when training data are also incomplete | Meta-learning loop, 2 to 3 modalities | MM-IMDb, CMU-MOSI, avMNIST | Poor fit: it targets few, large modalities. Our channels are scalar series. |
| ShaSpec (Wang et al., CVPR 2023, [arXiv:2307.14126](https://arxiv.org/abs/2307.14126)) | Shared and modality-specific encoders; shared features are aligned and fused | One encoder per modality | State of the art on BraTS2018 and image benchmarks | Needs per-modality encoders; 12 leads at 100k parameters is too heavy. A per-channel shared encoder is the cheap relative. |
| Missingness-shift methods: StableMiss ([arXiv:2305.11197](https://arxiv.org/abs/2305.11197), 2023); MIRRAMS ([arXiv:2507.08280](https://arxiv.org/abs/2507.08280), 2025) | Train so predictions depend only on label-relevant information, not on the mask pattern | Extra loss terms; evaluated on tabular data | Robust to mask distribution shift in tabular benchmarks | Directly about our failure, but untested on time series. |
| GRU-D (Che et al., Scientific Reports 2018, [arXiv:1606.01865](https://arxiv.org/abs/1606.01865)) | Feeds the mask and the time since last observation; decays toward the mean | One extra input channel per variable | Better than imputation on MIMIC-III and PhysioNet | The "time since last change" idea is the missing piece for stale values. |

### 1.2 Why mask-aware models fail on unseen patterns

- **The mask is an input the network can exploit.** StableMiss argues that a predictor trained on a fixed mask distribution can lean on correlations between features and masks, and it adds a decorrelation step to stop this. This predicts a mask-aware C failing on layouts it never saw, while zero-fill A, which has no mask input, sees only a different set of zeros.
- **There is one optimal predictor per mask, and there are exponentially many masks.** Generalisation to a new mask depends on parameter sharing. A single lead out of 12 is one of 4,095 non-empty layouts and sits outside the 3-lead floor.
- **Dropout protects only inside its training range.** MuteBench ([arXiv:2605.15235](https://arxiv.org/abs/2605.15235), 2026) covers 9 clinical datasets, 6 fusion architectures and two failure types. It reports that curriculum modality dropout protects reliably only up to the highest rate used in training, that architecture family predicts robustness better than parameter count, and that channel-independent models tolerate missing whole modalities but suffer under within-modality gaps on short sequences.
- **Fusion design matters.** Ma et al. (CVPR 2022, [arXiv:2204.05454](https://arxiv.org/abs/2204.05454)) found multimodal transformers sensitive to missing modalities, with fusion strategy changing the degradation.
- **Stale values break the mask's meaning.** A mask of 1 says "this value is a real measurement". A repeated value with mask 1 breaks that contract, and there is no input from which C can tell. GRU-D's time-since-last-observation channel carries the information, but only if the pipeline records when a value last changed, not just when one arrived.
- **Validation must match deployment.** A controlled study over 64 UCR datasets ([arXiv:2610.05368](https://arxiv.org/abs/2610.05368), 2026 preprint) found that picking a classifier on validation data with a different missingness pattern lowered test balanced accuracy by 1.14 points on average, and by 2.46 at 30 percent missingness. Our validation set uses the training scenarios, so it cannot flag a model that fails on lead I.
- **Conformal methods measure the mask-specific behaviour.** Zaffran et al. (ICML 2023, [arXiv:2306.02732](https://arxiv.org/abs/2306.02732)) re-mask calibration points to match the test mask. This is the principled version of coverage-conditioned confidence, and it needs no fitted coverage coefficients.

## 2. Sensor faults, stale data and signal quality

### 2.1 Detectors

| Detector | Mechanism | Cost | Evidence | Fit |
|---|---|---|---|---|
| Flatline and stale-value run length (standard practice; wearable pipelines list flatline, out-of-range, sudden jump and saturation as artefact types, for example the open-source [rust-wearables](https://github.com/novasyne/rust-wearables) library) | Count consecutive identical or near-identical samples; compare with a per-channel threshold | One compare per sample | No benchmark found; trivially exact for exact repeats | Directly addresses `stale`. Caveat: quantised channels (rhr, 5 bpm steps) repeat naturally, so the threshold must come from clean training data per channel. |
| bSQI (Li, Mark and Clifford, Physiol Meas 2008, [PMC2259026](https://pmc.ncbi.nlm.nih.gov/articles/PMC2259026/)) | Agreement (F1) between the beats found by two independent QRS detectors | A second detector | Used in Clifford's CinC 2011 challenge entry | We already have Pan-Tompkins; a second simple detector gives bSQI. |
| kSQI, sSQI, pSQI, basSQI and fusion (Clifford et al., Physiol Meas 2012, [PubMed 22902749](https://pubmed.ncbi.nlm.nih.gov/22902749/); challenge overview Silva et al., CinC 2011, [PDF](https://puerta.csail.mit.edu/pdf/SilvaCinC11.pdf)) | Kurtosis, skewness, QRS-band power fraction, baseline power, plus lead and detector agreement, fused by a classifier | A few statistics per window | Challenge entries reached 89 to 93 percent accuracy at labelling acceptable ECGs | Cheap, but the fusion classifier needs quality labels; use single indices with fixed thresholds. |
| Data-loss index (Charbonnier and Campagne, Sensors 2021, [MDPI](https://www.mdpi.com/1424-8220/21/16/5357/pdf)) | Fraction of missing samples in a heart-rate window, tested on Empatica E4 against a chest ECG | One count | Keeping windows with little loss cut HRV error substantially | Our pipeline already requires 80 percent valid IBIs; the same fraction is a free quality score. |
| EDA Explorer (Taylor et al., EMBC 2015, [MIT DSpace](https://dspace.mit.edu/bitstream/handle/1721.1/103781/Picard_Automatic%20identification.pdf?sequence=1)) | Supervised EDA artefact classifier using EDA and accelerometer features | Small classifier | MIT Media Lab reports 95 percent accuracy for binary noise detection; a University of Twente thesis concluded the multiclass version should not be used ambulatory ([PDF](https://essay.utwente.nl/fileshare/file/76114/Hemmelmann_MA_HFE.pdf)) | We have no EDA channel; the lesson is that accelerometry is the standard motion-artefact covariate. |
| Task- and metric-specific SQI, pSQI ([arXiv:2602.12478](https://arxiv.org/abs/2602.12478), 2026 preprint) | Worst-case downstream metric under bounded added noise | Several perturbed forward passes | Beat feature and deep SQIs at flagging unreliable windows for R-peak detection and AF classification | Closest to "quality index for deferral". Cost is K passes of a 0.03 to 0.7 ms model, affordable. |

### 2.2 Do quality indices improve selective prediction?

- The evidence is thin. The pSQI preprint shows an SQI predicting where a downstream algorithm fails, which is the right target. An SQI-gated test-time adaptation preprint ([arXiv:2608.23347](https://arxiv.org/abs/2608.23347), abstract only) uses SQI to filter unreliable ECG. Applied ECG rejection studies cited in [literature_selective.md](literature_selective.md) find ensembles reject more robustly than single networks.
- For CinC 2017 (ECG1), noisy recordings are one of the four labels, so an SQI is partly the label. Report ECG1 deferral with and without the noisy class to avoid crediting an SQI with label leakage.
- My reading: a quality index helps a deferral rule when the fault is something the classifier cannot see (stale, lead off). It adds little for ordinary errors, where MSP already works.

## 3. Out-of-distribution detection cheap enough for the device

| Method | Mechanism | Cost | Evidence | Fit |
|---|---|---|---|---|
| Mask-layout novelty (my proposal; no paper) | Training frequency of the window's channel set; defer when a layout was never seen | A hash lookup | None directly; follows from the mask-shift argument above | Exactly what flags lead I. Coverage alone cannot tell lead I from three random leads. |
| Raw-input statistics (run length, zero-variance, out-of-range counts, jump rate) | Compare simple statistics to the clean training distribution | O(T x C) integer operations | Standard in sensor fault practice | Flags stale, flatline, saturation. |
| Mahalanobis on the hidden layer (Lee et al., NeurIPS 2018, [arXiv:1807.03888](https://arxiv.org/abs/1807.03888)); health models: Park et al., NeurIPS 2021, [arXiv:2110.14019](https://arxiv.org/abs/2110.14019)) | Distance to class means in feature space | Means and a 32 x 32 covariance, no extra passes | Park et al. report high detection accuracy on health models across modalities, including shifted data | Fit on training windows under the training mask distribution. One caveat: a CNN study ([arXiv:2110.07043](https://arxiv.org/abs/2110.07043)) finds Mahalanobis weak in early layers; use the last hidden layer. |
| Disagreement between A and C (my proposal) | Two already-trained models differ more when inputs are off-support | Second forward pass, no training | Ensemble diversity helps OOD detection (Xia and Bouganis, [arXiv:2207.07517](https://arxiv.org/abs/2207.07517), 2022) | A holds 74 percent on lead I where C falls to 64 percent, so their disagreement is plausibly large there. Hypothesis. |

OOD scores rank errors worse than MSP (Jaeger et al., ICLR 2023, in [literature_selective.md](literature_selective.md)), so use them as a gate on novel inputs, not as the main ranking score. TinyML-specific detectors (TinyOOD, IEEE 2023; SNAP-UQ, [arXiv:2508.12907](https://arxiv.org/abs/2508.12907)) are unnecessary at our 0.03 to 0.7 ms latency.

## 4. Evaluating deferral on realistic mixed streams

- **Selective classification with OOD data (SCOD).** Xia and Bouganis (ACCV 2022, [arXiv:2207.07506](https://arxiv.org/abs/2207.07506)) define the task as rejecting both misclassified in-distribution inputs and OOD inputs, and show that methods rank differently here than in plain OOD detection. Their SIRC rule multiplies a softmax score by a second, feature-agnostic score and sets its constants from in-distribution statistics, not from errors. As I read it, this is what suits our few-error validation sets.
- **Theory.** Narasimhan et al. (ICLR 2024, [arXiv:2301.12386](https://arxiv.org/abs/2301.12386)) and Camara Gomes et al. (ECCV 2024, [arXiv:2403.16916](https://arxiv.org/abs/2403.16916)) show the optimal rejector is a linear rule in two scores: the in-distribution conditional risk and the OOD likelihood ratio. A fixed two-input rule has two parameters, not a fitted model of coverage.
- **Streams, not shuffled pools.** Wild-Time (Yao et al., NeurIPS 2022, [arXiv:2211.14238](https://arxiv.org/abs/2211.14238)) contrasts a fixed evaluation with a streaming one that is closer to deployment. Faults in wearables arrive in episodes (a strap loose for an hour), not independently per window.
- **Practical protocol for us.**
  1. Build per-subject streams with persistent regimes: for example 70 percent full, 15 percent random channel loss, 10 percent block, 5 percent fault episodes with geometric duration. Report results across several mixtures, not one.
  2. Report AURC on the whole mixture, risk at 80 percent coverage per regime, and the share of fault windows deferred.
  3. Hold out fault types the rule was not designed for: flatline at zero, clipping, linear ramp across a gap, repeated value plus small noise, lead swap, ECG polarity inversion.
  4. Match the validation missingness to the intended deployment mixture (the mismatch study above), and keep subject-level bootstrap and Holm correction with the mixture as the single primary test.
  5. Report AUROC of correctness and E-AURC next to AURC, since AURC alone can reward a more accurate predictor (Cattelan and Silva, UAI 2024, in [literature_selective.md](literature_selective.md)).

## 5. Recommendations, ranked by expected gain per CPU-hour

**1. Fault-to-mask front end. Cost: minutes of CPU, no training.**
Add a per-channel run-length detector (consecutive identical values above a threshold taken from the 99.9th percentile of clean training runs, plus zero-variance spans). Set mask to 0 for detected spans before the model sees the window. Expect stale results to move toward block results (ECG1 AURC 0.453 toward 0.149), since the spans are the same. Check: the false-positive rate on natural runs in quantised channels, and the held-out fault types from section 4. Because this detector is built against `stale`, `stale` stops being an unseen test, so report the held-out fault types as the real test.

**2. Fixed-form deferral rule with a novelty and quality factor. Cost: no training, 2x inference at most.**
Replace the fitted CCD with `score = confidence(C) x q`, where q combines two or three cheap factors with constants set from in-distribution statistics (SIRC-style): training frequency of the channel layout, stale-run fraction, and A-versus-C disagreement. Route to A when layout novelty is high, since A beat C on lead I (AURC 0.124 against 0.186) and on stale. This keeps MSP's ranking where nothing is wrong, so it cannot lose on in-distribution scenarios by more than the factor's noise, and it can only gain where C breaks. It should pass the primary test only if the primary test is the mixed stream, not per-scenario full-coverage cases where it ties by construction.

**3. Wider mask curriculum with leave-layout-out validation. Cost: one retraining per task.**
Extend training masks to keep a single channel with non-trivial probability (up to 11 of 12 leads dropped), sample layouts per window, and hold out specific layouts (lead I, a limb-only set) from training to validate on. Add a short fault-dropout term only if recommendation 1 is dropped. MuteBench suggests the gain is limited to the trained range, so the held-out layout is the honest measure.

**4. Distillation from full-coverage teacher plus cross-mask consistency. Cost: 1 to 2 extra training runs.**
Student input is masked, teacher input is the full window; loss is cross-entropy plus a KL term, and optionally a consistency term between two random masks of the same window. Cheap in parameters and the evidence is moderate. Run only after 3, since both change C and would confound each other.

**5. Hidden-layer Mahalanobis as an extra factor in q, then channel-independent encoder if still needed. Cost: Mahalanobis is minutes; the encoder is a redesign.**
Fit class means and covariance of the 32-unit last hidden layer on training windows under the training mask mix. Add the distance only if it improves held-out-fault detection beyond recommendations 1 and 2. A shared per-channel encoder with mask-weighted pooling is the architectural answer to unseen layouts, but MuteBench warns that channel-independent designs suffer under within-channel gaps on short sequences, so test it on `block` before adopting.

Ensembling remains the best known selector in our results and should stay as the reference to beat, with SPTD (free checkpoints) as the cheapest extension, as noted in [literature_selective.md](literature_selective.md).
