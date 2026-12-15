# Reading list

Starting points, grouped by the question they answer. Details (venue, exact DOI) should be verified before citation; this list is for orientation, not a bibliography.

## Selective prediction and abstention

- Geifman and El-Yaniv, Selective Classification for Deep Neural Networks, NeurIPS 2017.
- Geifman and El-Yaniv, SelectiveNet: A Deep Neural Network with an Integrated Reject Option, ICML 2019.
- Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification, arXiv 2021.
- Guo et al., On Calibration of Modern Neural Networks, ICML 2017.
- Lakshminarayanan et al., Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles, NeurIPS 2017.

Read for: risk-coverage curves, selective accuracy, calibration metrics, and the difference between aleatoric and epistemic uncertainty.

## Missing modalities and missing data

- Little and Rubin, Statistical Analysis with Missing Data. The MCAR, MAR, MNAR distinction is the vocabulary reviewers expect.
- Neverova et al., ModDrop: Adaptive Multi-Modal Gesture Recognition, IEEE TPAMI 2016.
- Ma et al., SMIL: Multimodal Learning with Severely Missing Modality, AAAI 2021.
- Zhao et al., Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities, ACL 2021.

Read for: how missing-modality work is evaluated, and why most of it assumes random missingness rather than device failure.

## Temporal backbones

- Bai et al., An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling, arXiv 2018. The TCN reference.
- Any recent survey of wearables deep learning, for the baseline table.

## Datasets

- Schmidt et al., Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection, ICMI 2018.
- Reiss et al., Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks, Sensors 2019. PPG-DaLiA.
- Kemp et al., Analysis of a sleep-dependent neuronal feedback loop, IEEE TBME 2000. Sleep-EDF.
- Wagner et al., PTB-XL, a large publicly available electrocardiography dataset, Scientific Data 2020.
- Goldberger et al., PhysioBank, PhysioToolkit, and PhysioNet, Circulation 2000.

## Adjacent work worth knowing

- Wearable HRV artifact detection and signal quality indices.
- Sleep staging from wrist-only signals, to position SleepAccel against EEG-based work.
- Selective classification in healthcare, to see how others justify abstention clinically.

## Gap this project targets

Most missing-modality papers simulate random dropout at training time. Device failure is blocky, stale, and correlated with the very physiology being measured. When this list was written, no paper had been found that evaluates deferral under that pattern with an edge parameter budget. The December 2026 literature notes in [`research/literature_selective.md`](research/literature_selective.md) and [`research/missing_modality_faults.md`](research/missing_modality_faults.md) reached the same conclusion; they are literature surveys, not evidence for this project's results.

This list states the motivating gap. The project's evidence is in [`RESULTS.md`](RESULTS.md) (v1), [`RESULTS_CCD2.md`](RESULTS_CCD2.md) and [`RESULTS_CCD2_REAL.md`](RESULTS_CCD2_REAL.md) (CCD v2), and [`RESULTS_V2.md`](RESULTS_V2.md) (v2 models).
