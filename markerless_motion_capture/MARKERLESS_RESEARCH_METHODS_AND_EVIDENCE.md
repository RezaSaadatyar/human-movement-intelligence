# Measurement validity of markerless motion capture

## 1. Research Objective and Scope

Does temporal refinement reduce participant-balanced 2D localisation error relative to unfiltered video estimates? Assess whether the answer depends on motion, camera and availability of observations. The primary unit for inference is the participant. The study implements an offline evaluation of a single person in a fixed-camera recording.

## 2. Data Sources, Cohort and Target Definitions

Use [Ghorbani et al., MoVi](https://doi.org/10.1371/journal.pone.0253157), [the data release](https://doi.org/10.5683/SP2/JRHDRN) and the [authors’ file conventions and calibrations](https://github.com/saeed1262/MoVi-Toolbox). Round F participants require V3D flags, [AMASS](https://amass.is.tue.mpg.de/) fitted joints and at least one usable PG recording. Target walking, sitting and vertical jumping. Inspect source descriptions, including any compound movement, before accepting these categories. No cohort size or balanced task distribution is presumed.

Both sides contribute shoulder, elbow, wrist, hip, knee and ankle. The anatomical mapping is recorded in 01_joint_mapping.csv. The target is a model-derived centre fitted to optical measurements. Landmark definitions can produce systematic residuals even under perfect synchronisation.

## 3. Data Preparation and Representations

![Transforming motion-capture centres into image coordinates](images/projection.svg)

Use native 800 × 600 frames at 30 Hz. Convert one-based inclusive flag pairs to zero-based half-open intervals. Match AMASS movements to V3D order. The loader rejects invalid boundaries, a 120 Hz length discrepancy above three samples or a decimated length discrepancy above one frame. It keeps the common prefix of accepted pairs. Decimation takes every fourth sample starting with the first. Inspect early, middle and late overlays for persistent offsets or drift. Compatible lengths alone cannot verify phase.

The loader transposes MATLAB rotation and intrinsic matrices, uses the supplied translation and radial distortion, and assumes consistent world units. [OpenCV projection](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) produces reference pixels. Exclude non-finite, behind-camera and off-image reference points. A point inside the frame may still be occluded.

The angle at the middle of three landmarks is the arccosine of the normalised dot product of the two adjacent vectors. Report shoulder–elbow–wrist, shoulder–hip–knee and hip–knee–ankle angles in degrees. A zero-length segment gives an undefined angle.

## 4. Experimental Design and Evaluation

Shuffle participant identifiers with seed 42. Allocate the larger of one and the rounded 20% count to each of Test and Validation, with the remainder assigned to Train. Construct windows after assigning people. Preserve both cameras and all repeated movements in one role.

For each trial, take the median Euclidean distance across shared finite frame–joint pairs. Average trial medians within each participant, then average participant estimates equally. Report pixels and 100 times distance divided by image diagonal. At this resolution 10 pixels corresponds to 1% of the diagonal. This is image normalisation and retains perspective effects.

Validation uses common detections across both engines. Empty shared trials block ranking. Lowest error wins, followed by higher coverage and deterministic engine and method order. Freeze the leading raw, classical and neural pipelines plus the raw input of each selected engine. The first overall candidate is primary. Test support is shared across the frozen comparison. Inspect empty trials and missing participants before interpreting any means. Changing the comparator set can change the support.

## 5. Methods, Models and Configurations

| Stage | Configuration and purpose |
|---|---|
| Detectors | [MediaPipe Pose Landmarker Full](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python) in image mode and [RTMPose](https://arxiv.org/abs/2303.07399) through [RTMLib](https://github.com/Tau-J/rtmlib) balanced Body. Retain raw confidence and failures. |
| Classical methods | Five-frame mean and median, fourth-order zero-phase 6 Hz Butterworth, five-frame quadratic [Savitzky–Golay](https://doi.org/10.1021/ac60214a047) and a [Kalman](https://doi.org/10.1115/1.3662552) filter. Process finite runs separately and preserve short segments. |
| Learned methods | Temporal MLP, 1D CNN, dilated [TCN](https://arxiv.org/abs/1803.01271), bidirectional [GRU](https://arxiv.org/abs/1406.1078) and [Transformer](https://arxiv.org/abs/1706.03762). These are study-specific residual models inspired by temporal refinement research including [SmoothNet](https://arxiv.org/abs/2112.13715). |
| Optimisation | AdamW, initial learning rate 0.001, batch size 32, hidden width 64, gradient norm limit 1, up to 30 epochs. Reduce learning rate on plateau and stop after six non-improving epochs. Select the best Validation participant score for each run. |

![Residual learning from normalised video tracks](images/residual.svg)

Each joint contributes width- and height-normalised coordinates and a bounded score. Missing inputs use (−1, −1, 0). Use 30-frame windows with stride 15 and an endpoint window. Mask invalid pairs in Smooth L1 loss with beta 0.01. Merge overlapping predictions and preserve detection failures. Several methods use future frames, which precludes interpreting offline throughput as live latency.

## 6. Results and Comparative Analysis

No empirical ranking is available. Once generated, compare 05_ranking.csv with 06_participants.csv and 06_paired.csv. Distinguish each pipeline’s available-point error from the matched comparison. Report coverage, mean distance, RMSE, P90, P95, angle MAE and PCK alongside the primary endpoint. PCK counts detections within 5% of the diagonal over all eligible references, so missing detections count as failures. Review the highest- and lowest-error examples for plausible mechanisms, without inferring prevalence from those examples.

## 7. Robustness, Uncertainty and Additional Analyses

- Compare three-, five- and seven-frame means. For the highest-ranked neural pipeline, change seeds to 43 and 44, window lengths to 15 and 45, and add first-difference loss with weight 0.25 alone or with second-difference loss weighted 0.10. These six sensitivity runs cannot replace the primary candidate.
- Interpret velocity and acceleration errors alongside trajectory roughness. A stationary prediction can have zero jitter and substantial localisation error.
- Inspect task, joint, camera and confidence strata. For independent annotations supply data/raw/occlusion.csv with unique key, frame, joint and occluded columns. Use the registry key, zero-based full-video frame, mapped joint name and binary 0 or 1 label. Detector confidence is not a visibility annotation.
- For paired Test differences subtract each comparator from the primary within participant. Negative values favour the primary. Resample paired participants 2,000 times with seed 42. Use the 2.5th and 97.5th percentiles. Intervals are omitted below two paired people and are unstable in small cohorts. They condition on the fitted models.
- Inspect left-knee mean differences and descriptive [limits of agreement](https://doi.org/10.1016/S0140-6736(86)90837-8). Repeated movements, small samples and projection effects limit interpretation. No clinical equivalence margin has been established.

## 8. Current Outputs and Reproducibility

The [run guide](README.md) maps each notebook to its dependencies. Retain the environment record, source release, inventory, exclusions, registry, run histories, frozen weights and selection together. Note hardware and the actual detector weights used. A technical check ran the six stages with generated MAT files, artificial video, simulated detections and one epoch per training run. The supplied notebooks have empty outputs. Original MoVi files, actual pose extraction, Colab installation and full training remain unverified.

## 9. Discussion, Limitations and Future Work

If errors cluster on one side across both estimators, inspect landmark correspondence and camera geometry first. Errors concentrated at movement peaks may reflect timing or excessive smoothing. View differences can reflect unequal participant or task composition. Restrict a follow-up view comparison to paired movements before attributing a difference to viewpoint. External cameras, new cohorts and real-time inference require separate evaluation.
