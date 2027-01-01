# Neurorehabilitation | StrokeRehab

**Can a wearable-sensor model recover the order and number of upper-limb movements for someone it has never seen?** This study compares six classical methods, ten temporal segmentation networks and four sequence models. Start with the private source audit. The package contains no participant data, fitted models or empirical performance claims.

![Study overview](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

Request the IMU release and the person assignments through [SimTK](https://simtk.org/projects/primseq). Read the [data description](https://strokerehabdata.github.io/dataset.html), [original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10530637/) and [authors’ loader](https://github.com/aakashrkaku/seq2seq_hrar/blob/49a9908e2694fb8763c14fae9177e0e857f9a016/imu_data/main_seq2seq_train.py). Keep the sensor recordings, metadata, pseudonyms, trial-level results and models in authorised private storage. Use Colab only if permitted by your data agreement.

Use one file per continuous annotated trial stream at **100 Hz**. The reader requires a time-ordered CSV with numeric signals and five binary class columns. For a recording with two annotated hands, prepare one labelled stream per hand with unique trial IDs and the same person ID. Exclude the other hand’s target columns from predictors. Check sample continuity and units before import. A different release format requires an explicit mapping or conversion. Never estimate the official split from filename order.

## 2. Experimental Programme

| Run | Purpose | Decision before continuing |
|---|---|---|
| [01 · Signals and annotations](code/notebooks/01_dataset_exploration_and_functional_primitive_analysis.ipynb) | Review channels, label runs and person assignments | Confirm both private mappings |
| [02 · Classical recognition](code/notebooks/02_machine_learning_and_frame_recognition.ipynb) | Train six comparators, check window sizes and decoding | Inspect event errors alongside frame scores |
| [03 · Temporal segmentation](code/notebooks/03_deep_learning_for_temporal_action_segmentation.ipynb) | Compare ten networks, loss functions and checkpoint objectives | Keep the TCN for the next stage |
| [04 · Sequence learning](code/notebooks/04_sequence_learning_and_functional_movement_counting.ipynb) | Train four decoders with trial-level sequence reconstruction | Check insertions, deletions and count bias |
| [05 · Explanations and robustness](code/notebooks/05_model_comparison_explainability_and_robustness.ipynb) | Compare the twenty candidates, sensor sets, perturbations and transfer conditions | Freeze one leader per family and the transfer controls |
| [06 · Independent evaluation](code/notebooks/06_participant_independent_evaluation_and_rehabilitation_measurement.ipynb) | Evaluate new participants under the frozen rules | Preserve counts, uncertainty and subgroup denominators |

## 3. Main Results

Real-data performance is pending. Synthetic checks exercise the implementation only. Report the model chosen on Validation, its held-out action error rate (AER), total and active count errors, and paired participant differences. Keep the severe challenge cohort, mild/moderate subset and healthy comparisons identifiable in reporting. See [methods and evidence](NEUROREHABILITATION_RESEARCH_METHODS_AND_EVIDENCE.md).

## 4. Running and Reviewing the Study

**Colab.** Copy the study directory from the repository into MyDrive under the name `neurorehabilitation`. Open notebook 01 under `code/notebooks/`. The first cell mounts Drive and installs requirements. Choose a GPU for the neural stages. Preserve the same root directory between sessions. Allow ample space for per-run model states, especially inner TCN fits. CPU trials and a small private pilot are useful before a full run.

**Local.** Use Python 3.11 or 3.12 and start Jupyter in the study directory. Select the corresponding environment as the kernel.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab
```

In Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. The environment variables `STROKE_INPUT` and `STROKE_OUTPUT` can redirect the two private folders before importing the study modules. Use absolute paths.

**First run of 01.** Extract trial CSVs into `data/raw/trials/`. Keep metadata outside that folder. Run through section 02. It writes templates to `output/` after reading the filenames and first header. Copy them into `data/raw/` with the names below. Complete them from authorised source files. The software cannot verify a clinical label or release-specific split from a filename.

| File | Required columns and values |
|---|---|
| `manifest.csv` | `file` relative to the private input folder, globally unique `trial`, consistent pseudonymous `person`, `task`, `cohort` in healthy, mild, moderate, severe or stroke, and `role` in dev or test |
| `manifest.csv` additional columns | Retain columns `side` (left or right), `fold` (development group) and `fma` (verified FMA-UE). Leave unknown values blank. Use stroke for an unspecified stroke subgroup. Reserve known severe cases for test. Use the same metadata per person. |
| `channels.csv` | Exact source `column`, `kind` in acceleration, quaternion, angle, label or exclude, plus `region` and `label`. For kind label enter one canonical name per column, idle, reach, reposition, stabilise or transport. Check aliases including rest, retract and stabilize. |

For direct signals, use `upper_spine`, `lower_spine`, `pelvis`, `left_upperarm`, `left_forearm`, `left_hand` and the three corresponding `right_` names. For angles use `derived`. Compare the map with the release documentation including left/right axis order. The template infers only a subset of possible names. Explicitly enable verified joint angles. Exclude annotation flags, IDs, timestamps and any labels or clinical metadata from the signal matrix. Check the expected 76 kinematic features against your actual export. When available, side enters a separate analysis.

**Continue from section 03.** All five classes must be represented at training centres in every classical training subset. A small technical pilot can use at least four stroke development people in four distinct folds and separate reserved people. Keep a pilot evaluation separate from the final hold-out. The default Validation group is the first sorted development fold. Without fold IDs, the implementation uses deterministic grouped splitting. Seg2Seq requires at least three distinct inner groups in outer Train. If the official protocol differs, report the departure before claiming comparability.

**Run in stages.** In 02–04, edit `selected` to run specific models, for example `selected = ['tcn', 'ms_tcn']` in 03. Each successful model writes its own validation and ranking files. Collect all members before running family-wide analyses. For a technical pilot change the epochs in 03 and 04 together. A resumed run can extend its epoch budget if early stopping has not fired. Restart the kernel and use a fresh output folder after changing raw files, mappings, partitions or experimental settings. Do not load untrusted checkpoint or joblib files.

## 5. Files and Saved Outputs

| Location | Contents |
|---|---|
| `code/src/` | Reader, classical descriptors, networks, training, measurements, explanations and study experiments |
| `images/` | SVG study, notebook and architecture diagrams |
| `output/01_*` | Input templates, environment, registry, reference intervals, counts and diagnostic figures |
| `output/runs/<tag>/` | Model, training history and resume state where applicable, validation trials and settings for primary runs |
| `output/02_*` through `output/04_*` | Candidate tables, sensitivity results and figures |
| `output/05_selection.json`, `output/05_frozen/` | Participant and channel definitions, chosen model tags and copied model files |
| `output/06_*` | Trial predictions, participant summaries, paired intervals, duration analysis, clinical associations and plots |

Stage summary archives contain private results. Keep them out of Git. To exercise the pipeline locally without participant files, run `python tests/test_study.py`. It generates temporary trials, runs reduced training and removes the fixture when the process exits.

## 6. Interpretation and Scope

A correct count can conceal a wrong sequence. A token decoder may recover order without locating movement times. Neither finding demonstrates recovery or treatment benefit. These offline models can inspect future samples. Timing on one machine cannot establish live performance. Recheck external validity on other people, devices and settings before considering use beyond this research workflow.
