# Recognition and counting of upper-limb functional primitives after stroke

## 1. Research Objective and Scope

Estimate how accurately a model can recover a sequence of annotated actions for an unseen participant. Compare frame classification followed by decoding, temporal action segmentation and direct sequence generation. The primary outcome is participant-average action error rate (AER). Total count error and non-idle count error are practical secondary outcomes. The analysis is retrospective, offline and restricted to sensor signals.

Three questions motivate the additional experiments. Can a model count events despite ordering errors? Does retaining temporal detail reduce deletions of brief movements? Does training on a reduced sensor array change error differently from masking channels at inference?

## 2. Data Sources, Cohort and Target Definitions

[Kaku and colleagues, NeurIPS 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC10530637/) report 51 stroke participants, 20 healthy people and 3,372 trials in StrokeRehab. These figures describe the publication. Inclusion counts for the current analysis require an authorised release and a reviewed registry. See the [data description](https://strokerehabdata.github.io/dataset.html), [repository for the original sequence approach](https://github.com/aakashrkaku/seq2seq_hrar) and [SimTK](https://simtk.org/projects/primseq).

The published protocol reserved eight of 43 mild/moderate cases, eight severe cases as a challenge cohort, and four of 20 healthy participants. The package reads the assigned roles supplied in the private manifest. It cannot verify their provenance. The study’s all-stroke endpoint includes the severe challenge cases when present. Compare the mild/moderate subset separately and keep healthy results distinct.

![Sensor regions and example event labelling](images/sensor.svg)

Idle, reach, reposition, stabilise and transport use codes 0–4 in that order. The term event refers to one uninterrupted run of one label. Repeated same-class events separated only by an unrecorded boundary cannot be recovered. A change in stream or trial always resets the sequence. Idle remains part of the sequence and is excluded only from the explicitly active count.

## 3. Data Preparation and Representations

Review nine IMU locations, acquisition at 100 Hz, channel names, units and one-hot target order. The [source loader](https://github.com/aakashrkaku/seq2seq_hrar/blob/49a9908e2694fb8763c14fae9177e0e857f9a016/imu_data/main_seq2seq_train.py) uses column positions and source-specific removals. This study instead reads an explicit allow-list. Confirm whether 76 kinematic variables and a separate side indicator are available. The side sensitivity experiment uses a binary indicator for verified affected side. It is omitted when side is incomplete.

A missing predictor, ambiguous label or non-finite sample stops conversion. Check gaps against timestamps before use. Record any exclusions and reasons outside the model-selection step. Use zero-based start and exclusive stop indices. A contiguous run of length L lasts 10L milliseconds. Development plots include a filter illustration, spectrum, transition proportions and example correlations. The main models use the supplied unfiltered features. Resampling is a separate stress test.

Classical models use centred windows, with nearest-centre interpolation back to the sample grid. Features include channel moments, absolute amplitude, energy, spectral descriptors and correlation of neighbouring channels in the reviewed column order. Cap training at approximately 60,000 centres using equal per-trial limits and a fixed seed, retaining at least one centre per trial. The SVM uses at most 10,000 stratified centres. Validation and Test retain the full grid. Neural standardisation uses incremental Train statistics. A transferred model retains the source scaling.

## 4. Experimental Design and Evaluation

Assign roles by person before generating windows. The first sorted supplied development fold is Validation. Without fold IDs use the first split from up to four GroupKFold groups. The primary ranking uses a fixed Validation group. Inner grouped resampling checks logistic decoding and generates out-of-fold segmentation inputs for Seg2Seq. For every inner prediction, a separate subset of the inner training people monitors checkpoint selection. Test labels supply no gradients, decoding settings or model choices.

For reference tokens G and prediction P, AER equals the minimum number of substitutions, insertions and deletions divided by the number of reference tokens. Edit score is 100 × (1 − distance / max(|G|, |P|)). The implementation gives diagonal operations first priority in edit ties. Operation-specific counts can depend on the alignment even where total distance is unique.

![Equal event counts and an incorrect sequence](images/alignment.svg)

Compute each score per trial, average trials per person and weight people equally. RMSE is the average of the participant-specific root mean squared count errors. Choose the lowest Validation AER, breaking ties by count MAE and then method name. Preserve the winner of each family. The global winner is primary. The saved model weights come from the training stage. No Test refitting takes place.

For frame methods report accuracy, balanced accuracy, fixed-five-class macro precision, recall and F1, and Matthews correlation. Macro classes absent from a trial receive zero under the stated F1 convention. Balanced accuracy uses represented reference classes. Match predicted segments in temporal order to the best unused same-class reference by temporal intersection over union. F1 is twice the match count divided by the sum of predicted and reference counts. Report 10%, 25% and 50% thresholds. Timing errors use the 50% matches. Class-independent transition F1 uses one-to-one temporal matching at 20, 50 and 100 ms. A trial with no transitions on either side has undefined transition F1.

## 5. Methods, Models and Configurations

| Family | Implemented methods | Key choices |
|---|---|---|
| Classical | Modal prior, logistic regression, shrinkage LDA, RBF SVM, random forest, XGBoost | 50 samples by default, stride 10. Compare raw decisions, local votes and Viterbi decoding in the inner analysis. |
| Local and recurrent | CNN, BiLSTM, BiGRU, CNN-BiLSTM | Width-three convolution blocks and/or recurrent directions with half-width hidden states |
| Dilated and boundary-aware | TCN, two-stage MS-TCN, ASRF-style network | Dilations 1–16, intermediate probabilities or a separate change head with interval pooling |
| Attention | Transformer, HRTR-style and MMTA-style models | Four heads. HRTR-style local embedding with no pooling. MMTA-style shared short, medium and global contexts. |
| Sequence | Raw2Seq, Seg2Seq, CNN-BiGRU-CTC, Transformer encoder–decoder | Symbol generation with causal decoding or blank-aware CTC collapse. Merge an identical token across each seam. |

The networks are compact implementations for a common study. They do not reproduce every architecture setting, training schedule or split used in the source papers. Relevant methods include [wearable classification](https://arxiv.org/abs/1902.08697), [upper-body motion learning](https://proceedings.mlr.press/v126/kaku20a.html), [MS-TCN](https://arxiv.org/abs/1903.01945), [HRTR](https://arxiv.org/abs/2506.02472), [MMTA](https://arxiv.org/abs/2603.00878), [sequence identification](https://arxiv.org/abs/2111.02538) and [PrimSeq](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681023/).

Default neural training uses 200-sample windows with stride 100, width 64, seed 42, AdamW at 0.001, batches of 32, gradient clipping at norm 1, learning-rate reduction on plateau and a maximum of 25 epochs. Stop after five unimproved epochs. Segmentation averages overlapping probabilities at native resolution. Token inference uses adjacent windows. The default decoder is greedy. Separate tests examine beam width three, a log-transition prior and mixed decoder inputs.

## 6. Results and Comparative Analysis

No real-data scores have been recorded. When results become available, start with the frozen primary and its paired AER differences in 06_paired.csv. Reconcile every participant denominator with 01_registry.csv. Inspect each class bias and absolute count error, then stratify errors by task and duration. A correct count can conceal substituted labels. A high overlap score can coexist with missed short events. Class confusion is pooled by sample for visual review, whereas the primary ranking is participant-balanced.

## 7. Robustness, Uncertainty and Additional Analyses

- Resample participant means with replacement 2,000 times using seed 42. Report percentile limits at 2.5% and 97.5%. Paired intervals resample within-person differences. Do not estimate an interval from a single person. These intervals condition on the fitted models.
- Compare the AER and F1 checkpoints, four loss settings and weighted TCN seeds 42, 43 and 44. Thresholds for boundary scoring vary the permitted timing discrepancy. They do not inject errors into training labels.
- Refit forests using available feature families and direct sensor configurations. Require all nine region mappings for the reduction analysis. Affected-arm configurations require verified side. Check matching channel order and axis conventions before comparing sides. Test masking separately.
- Evaluate resampling, additive noise, random missing frames and inference windows on the segmentation leader. These simulations do not reproduce all device artefacts.
- Explain the forest and the segmentation leader separately. Use a fixed predicted class mask for [KernelSHAP](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html), [integrated gradients](https://arxiv.org/abs/1703.01365), within-window permutation and ten-frame occlusion. Inspired by [ADL-motorprint](https://pubmed.ncbi.nlm.nih.gov/43118503/), the stage analysis samples one window per person for up to eight Validation people. Its spread describes this sample, not full attribution reproducibility.
- Healthy training and transfer require a separate healthy development cohort. Few-shot logistic calibration uses distinct labelled and evaluation trials per Validation person. No budget above the available trial count is used. Compare identical people at different budgets.
- Use [descriptive limits of agreement](https://doi.org/10.1016/S0140-6736(86)90837-8) for participant-average counts. Exploratory FMA-UE correlations with AER and count MAE require verified, variable scores for at least three people. Small samples and multiple comparisons limit inference.

## 8. Current Outputs and Reproducibility

The [run guide](README.md) documents the input contract, execution order and outputs. Record the release version, exclusions, chosen columns, official fold provenance and runtime. The template permits a different eligible cohort, which must be documented. Synthetic CPU checks used generated signals, artificial labels and one-epoch models with reduced widths. The checks cover model state, cross-fitting, sequence metrics, transfer, explanation code and the held-out path. They cannot verify compatibility with every SimTK export, full-scale memory use, GPU execution or model validity.

## 9. Discussion, Limitations and Future Work

Sequence error measures agreement with the recorded annotation scheme. Movement quality, impairment, training intensity and recovery are distinct constructs. Camera labels, hidden movement boundaries, device placement, task mix and cohort differences can affect performance. Investigate missing and spurious events in context before interpreting any group contrast. Further work could validate the final configuration on a separately acquired cohort. Do not infer treatment effectiveness or prescribe exercise doses from this study.
