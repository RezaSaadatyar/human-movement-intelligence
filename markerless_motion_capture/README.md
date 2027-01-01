# Markerless Motion Capture | MoVi

How closely do camera-based joint trajectories follow projected motion-capture measurements during walking, sitting and jumping? This study compares two pose estimators, five classical filters and five learned refiners. The notebooks are ready for a private data pilot. Real-data results are pending.

![Study design](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

Use [MoVi round F](https://doi.org/10.5683/SP2/JRHDRN). Follow the [authors’ access instructions](https://github.com/saeed1262/MoVi-Toolbox) and [AMASS conditions](https://amass.is.tue.mpg.de/) before obtaining data. Use the original fixed-camera recordings. Keep all recordings, calibration files, overlays, model weights and derived measurements private.

For each participant, pair the continuous video with V3D timing flags and per-movement joint arrays. The reference is a fitted skeleton projected into the camera. All views and movements of one person share a single role. See the [research methods](MARKERLESS_RESEARCH_METHODS_AND_EVIDENCE.md) for assumptions.

## 2. Experimental Programme

Run the notebooks from top to bottom in the order below. Each reads the saved outputs of earlier stages.

| Notebook | Work | Check before continuing |
|---|---|---|
| [01 · Data and calibration](code/notebooks/01_dataset_calibration_and_reference_preparation.ipynb) | Pair files, project centres, assign participants | Check labels, timing and overlays across views |
| [02 · Pose and kinematics](code/notebooks/02_human_pose_estimation_and_joint_kinematics.ipynb) | Extract both detector streams for development | Inspect left and right sides, failures and coverage |
| [03 · Signal processing](code/notebooks/03_signal_processing_and_classical_trajectory_refinement.ipynb) | Compare five filters and window sensitivity | Check peaks as well as residual movement |
| [04 · Deep learning](code/notebooks/04_deep_learning_for_temporal_pose_refinement.ipynb) | Fit five refiners per detector | Inspect loss curves, Validation error and checkpoints |
| [05 · Validity and robustness](code/notebooks/05_measurement_validity_and_robustness.ipynb) | Rank 22 candidates, run sensitivity analyses and freeze the comparison | Review shared support, controls and selected weights |
| [06 · Independent Test](code/notebooks/06_frozen_participant_independent_test.ipynb) | Apply the frozen comparison to unseen people | Report paired differences, coverage and uncertainty |

## 3. Main Results

No MoVi measurements have been produced. A synthetic integration check exercises data flow. It cannot establish accuracy, speed or generalisation. Report the Test participant count, common-support distance, native coverage and paired differences together. A lower error with poor coverage needs investigation.

## 4. Running and Reviewing the Study

**Colab.** Copy the study directory from the repository into MyDrive so that the path is `MyDrive/markerless_motion_capture/code/notebooks`. Open 01 in Colab. The first cell mounts Drive and installs dependencies. Allow network access for packages and first-use detector weights. Keep the same folder across sessions. A GPU is useful for 04 and 05. RTMLib is configured for CPU.

**Local.** From the extracted study directory, use a fresh Python 3.11 environment. PowerShell users can activate the environment with `.venv\Scripts\Activate.ps1` in place of the shell activation below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab
```

**Private inputs.** Extract archives under `data/raw/`. The loader searches recursively for the participant files. For participant 1 the expected names are

- `F_amass_Subject_1.mat` and `F_v3d_Subject_1.mat`
- `F_PG1_Subject_1_L.avi` and, for a two-view analysis, `F_PG2_Subject_1_L.avi`
- `data/raw/Camera_parameters/cameraParams_PG1.npz` and `data/raw/Camera_parameters/Extrinsics_PG1.npz` from the [MoVi Toolbox](https://github.com/saeed1262/MoVi-Toolbox). Include the corresponding PG2 pair when using PG2.

The MAT reader expects SciPy-readable structures. Inspect any unsupported HDF5 MAT release before converting it. Preserve frame order, native resolution and units. Use one copy per participant and camera. Optional environment variables `MOVI_ROOT` and `MOVI_OUTPUT` override the input and output directories when set before importing the modules.

**Start small.** Supply three to five participants for a technical pilot. Alternatively set `actors` in 01 to a list such as `["S001", "S002", "S003"]` using available IDs. The default includes all eligible people. With fewer than three, stop before partitioning. Inspect reference overlays at multiple movement phases. Stop if the projection drifts, sides swap or the label does not match the movement. A single view cannot establish viewpoint robustness.

For the full analysis, start with a fresh output directory and rerun from 01. Use a separate pilot cohort if pilot findings influence decisions. Do not inspect the final Test predictions until 05 is fixed. Changing files, participants or detector settings invalidates dependent outputs. Resume only the same experiment. Running 05 again replaces the frozen plan.

## 5. Files and Saved Outputs

| Location under the study directory | Contents |
|---|---|
| `code/src/` | File pairing and projection, detectors, kinematics, neural training and evaluation |
| `images/` | Editable SVG teaching figures |
| `output/01_pair_registry.csv` | Actor, role, view, motion and video interval |
| `output/02_metrics.csv`, `output/03_metrics.csv` | Raw and classical development results |
| `output/04_runs/` | Run-specific histories, best weights and resume states |
| `output/05_ranking.csv`, `output/05_selection.json`, `output/05_frozen/` | Validation ranking and fixed Test specification |
| `output/06_participants.csv`, `output/06_paired.csv` | Per-person estimates and paired differences |

Run `python tests/test_pipeline.py` for the offline fixture checks. Model downloads and real video inference require a separate pilot.

## 6. Interpretation and Scope

Distances refer to pixels in one camera plane. A 2D knee angle can change with camera direction even when the underlying 3D motion is identical. The fitted centres and visible landmarks may differ anatomically. This is an offline measurement study. Clinical validity, real-time feasibility and recovery of 3D joint rotations remain outside its scope.
