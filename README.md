# Generalization of Multimodal Dementia Classifiers and Their Explanations Across Cohorts and Cognitive Test Conditions

**Yusuf Brima · Marcellin Atemkeng · Lakshmana Rao Namamula · Antoine Vacavant**

[Overview](#overview) · [Results](#main-results) · [Installation](#installation) · [Data](#data-access) · [Experiments](#experiments) · [Citation](#citation)

## Overview

**When does structural MRI improve dementia classification beyond clinical assessments?**
We trained models on ADNI and evaluated them on OASIS-3, MIRIAD and NACC. We also examined how predictions and explanations change when one input is missing or the evaluation cohort changes.

- **Classification.** We compare cognitively normal (CN) participants, participants with mild cognitive impairment (MCI) and participants with dementia. We evaluate the three-class task and each pairwise comparison.
- **Fusion.** We combine 3D T1-weighted MRI and seven clinical features using concatenation, gating, bidirectional cross-attention, residual or bilinear fusion. We also compare five ways of combining classifier scores.
- **Robustness and explainability.** We evaluate modality dropout, compare SHAP and Integrated Gradients, and test whether perturbing highly attributed brain regions changes model predictions.

## Main results

SFCN stacking achieved the highest three-class AUROC on the ADNI test set. DenseNet-121 concatenation led on OASIS-3. **No fusion method consistently outperformed the unimodal models across tasks and cohorts.**

The table reports **macro one-vs-rest AUROC** with 95% confidence intervals from 2,000 participant-level bootstrap replicates. Bold marks the highest observed score in each column.

| Model | ADNI test | OASIS-3 external |
|---|---:|---:|
| Neural clinical classifier | 0.865 (0.803–0.919) | 0.788 (0.740–0.836) |
| XGBoost | 0.865 (0.805–0.919) | 0.744 (0.702–0.786) |
| TabPFN 3.5 | 0.815 (0.738–0.884) | 0.757 (0.702–0.810) |
| DenseNet-121 | 0.780 (0.701–0.857) | 0.696 (0.636–0.757) |
| SFCN | 0.715 (0.631–0.795) | 0.666 (0.616–0.717) |
| Concatenation (C6) | 0.842 (0.774–0.900) | **0.834** (0.792–0.875) |
| Cross-attention (C5) | 0.837 (0.776–0.894) | 0.797 (0.741–0.851) |
| SFCN stacking | **0.883** (0.821–0.935) | 0.815 (0.767–0.860) |
| DenseNet-121 stacking | 0.858 (0.803–0.907) | 0.825 (0.773–0.872) |

C6 and C5 denote training schedules. C6 dropped MRI on 5% of training presentations and clinical inputs on 20%. C5 reversed those rates. MIRIAD supports the binary CN versus dementia comparison only, so it is excluded from this three-class table.

**Explanation consistency.** SHAP and Integrated Gradients ranked the Mini-Mental State Examination (MMSE) as the most influential clinical feature in both cohorts. Their global feature rankings had Spearman correlations of 1.00 on ADNI and 0.96 on OASIS-3. MRI activation maps varied across models and cohorts.

**Five-predictor transfer.** On 5,192 NACC examinations from 4,105 participants, the refitted clinical network, SFCN residual fusion and DenseNet-121 residual fusion reached macro AUROCs of 0.735, 0.757 and 0.772. With fixed MRI encoders, refitting SFCN residual fusion increased dementia recall from 1/403 to 236/403 while MCI recall fell from 0.671 to 0.440. The original seven-input comparisons above use different evaluation samples.

## Installation

The experiments used Python 3.12. Install the CLI and preview a run without downloading data or training a model.

```bash
git clone https://github.com/yusufbrima/mxaiadni.git
cd mxaiadni
conda create -n mxai python=3.12 -y
conda activate mxai
python -m pip install -e .
mxai --help
mxai --dry-run train --fusion cross-attention
```

Install the research dependencies before running experiments.

```bash
python -m pip install -r requirements.txt
```

MRI tuning requires CUDA. For XGBoost and TabPFN, see [benchmark requirements](requirements-benchmark.txt). Image preprocessing requires SimpleITK, TensorFlow and DeepBrain. Pass `--python` to `prepare` or `sweep` to select a separate interpreter.

## Data access

The study uses four cohorts. Follow the linked access instructions and data use agreement for each cohort you need.

| Cohort and access instructions | Role in the study |
|---|---|
| [ADNI](https://adni.loni.usc.edu/) | Model development, selection and internal testing |
| [OASIS-3](https://sites.wustl.edu/oasisbrains/home/oasis-3/) | External validation of three-class and binary classification |
| [MIRIAD](https://www.ucl.ac.uk/brain-sciences/ion/research/research-centres/dementia-research-centre/research-clinical-trials/minimal-interval-resonance-imaging-alzheimers-disease-miriad) | External validation of binary classification between cognitively normal participants and participants with dementia |
| [NACC](https://naccdata.org/) | External three-class validation with five observed clinical predictors |

Obtain scans, clinical records and pretrained weights separately. Study-specific splits, mappings, caches and checkpoints are excluded from Git.

### Data preparation

Set `ADNI_DATA_DIR` to the directory containing clinical exports and `mni152.nii.gz` (default `~/Data/ADNI_Data`). For ADNI and OASIS-3, prepare one CSV per cohort with `subject_id` and `file_path` columns. Relative paths resolve from the CSV directory. Scan filenames must be unique within each cohort.

```bash
mxai prepare adni --mapping results/adni_file_mapping.csv
mxai prepare oasis3 --mapping results/oasis3_file_mapping.csv
```

<details>
<summary>Custom paths, study splits and MIRIAD preparation</summary>

To work outside the default layout, provide the paths directly.

```bash
mxai prepare oasis3 --mapping ./inputs/scans.csv --template ./inputs/mni152.nii.gz \
  --output-dir ./work/oasis3 --output-map ./work/oasis3.csv
```

Set `MXAI_PREPROCESS_PYTHON` or pass `--python` with the path to a Python
interpreter containing SimpleITK, TensorFlow and DeepBrain. Otherwise the
active interpreter is used. The default output folders are `ADNI_PROCESSED`
and `OASIS3_PROCESSED` under the data directory. The processed CSVs are
`results/processed_files_mapping.csv` and `results/processed_oasis3_file_mapping.csv`.
Existing 128 × 128 × 128 outputs are reused by filename. Use fresh output
paths when changing the source scans, template or preprocessing settings.

`mxai prepare foundation` runs diagnosis matching, clinical alignment, MRI
quality checks and split construction. It requires the study's split files,
cohort mappings, clinical exports and existing processed scans. Image
preparation alone does not create those inputs. Custom output CSVs are
not automatically linked into this stage.

`mxai prepare miriad` uses the study's 708-scan MIRIAD layout and foundation
QC references. Set `MIRIAD_ROOT` or pass `--miriad-root` to override
`/mnt/adni/MIRIAD`. The directory must contain `images/`,
`MIRIAD_MR_Sessions_with_Clinical.csv` and `tabular/longitudinal.csv`.
With the three clinical exports in place, generate the table using
`python -m mxai.data.build_miriad_tabular` with the same `MIRIAD_ROOT`.

</details>

## Experiments

Run commands from the repository root. Each example assumes its inputs are available. Use `mxai --dry-run` before a command to inspect the invocation.

### Training

The baseline trainers read combined CSVs in `results/`. MRI and clinical training use `ADNI_Combined_Multimodal_FIXED.csv`. Multimodal training uses `ADNI_Combined_Multimodal_FINAL.csv`.

```bash
mxai train mri
mxai train clinical
mxai train multimodal --task three-class --fusion concat
mxai train multimodal --task cn-ad --fusion cross-attention
```

The supported tasks are `three-class`, `cn-ad`, `cn-mci` and `mci-ad`. The CLI uses `ad` for the dementia class. Binary tasks use positive-class AUROC.

### Hyperparameter sweeps

Choose a model and an explicit task. Use `--task all` to run all four
diagnostic tasks. Each run writes to a new directory under `results/sweeps/`
or a new path supplied with `--output-dir`. Study checkpoints remain in place.
The sweep uses the original model-specific validation objectives and ADNI
development folds. It does not promote a winner to the inference pipeline.

```bash
mxai sweep clinical --task three-class
mxai sweep dense --task cn-ad --trials 9
mxai sweep fusion --task three-class --trials 30
```

<details>
<summary>Search spaces and prerequisites for all seven models</summary>

| Example | Search and prerequisites |
|---|---|
| `mxai sweep clinical --task cn-ad` | Eight neural recipes at three training durations on the foundation tables |
| `mxai sweep xgboost --task three-class` | 24 candidates on the study's tabular splits |
| `mxai sweep tabpfn --task cn-mci` | 24 configurations with locally cached TabPFN 3.5 weights |
| `mxai sweep dense --task cn-ad --trials 9` | Optuna on cached DenseNet inputs, nine trials **per scope** by default |
| `mxai sweep sfcn --task mci-ad` | Frozen and fine-tuned SFCN with cached features and baseline checkpoints |
| `mxai sweep medicalnet --task cn-ad` | Frozen and fine-tuned MedicalNet variants with feature caches and baseline checkpoints |
| `mxai sweep fusion --task three-class --trials 30` | Optuna over five fusion architectures with paired fold embeddings, 30 trials **per task** by default |

DenseNet, SFCN and MedicalNet require CUDA. DenseNet runs five outer folds,
a holdout and a development fit, so nine trials per scope allow 63 trials
per task. Fusion starts with the five architectures in sequence. Fewer than
five trials cannot cover all architectures. Only DenseNet and fusion accept
`--trials`. Use `--python` to choose another interpreter, for example one
with `requirements-benchmark.txt` installed for XGBoost and TabPFN.

</details>

### Evaluation and explainability

The workflows below depend on saved embeddings, trained models or attribution outputs. `mxai fusion search` runs all study tasks and the dropout stage in the study output tree. For an isolated search, use `mxai sweep fusion`.

```bash
mxai fusion search
mxai intermediate train
mxai intermediate evaluate
mxai dropout evaluate
mxai explain analysis --scope full
mxai explain charts --scope full
```

See [fusion statistics](mxai/fusion/fusion_stats.py) for participant-level bootstrapping and [explanation analysis](mxai/explainability/explain_analysis.py) for attribution validation. Reproducing the full study requires intermediate artifacts beyond the baseline training commands.

The individual saliency panels use the fixed pilot order. After excluding previously illustrated cases, the ADNI examples use the second MCI participant and the third dementia participant. All other groups use the first participant. Selection does not use predictions, confidence scores or saliency maps. The same sessions and axial levels are used across the three architectures.

With the pilot manifest, model checkpoints and saved evaluation predictions in place, run `python -m mxai.explainability.explain_panels` to compute the individual maps. For the clinical plots, `python -m mxai.explainability.explain_xgb` verifies XGBoost probabilities and TreeSHAP additivity before rendering. Keep the generated arrays and figures local.

### NACC and matched five-predictor evaluation

The research scripts assume an authorized local September 2026 NACC extract mounted under `/mnt/adni/NACC/202609`, CUDA, and the study's ADNI development checkpoints. The initial processing scripts under `scripts/nacc_*.py` use a locally prepared `manifests/harmonized_labeled.csv`. The manifest, linkage keys and image files are restricted inputs. These scripts do not download them.

The `align_external` and `nacc_primary` modules narrow the initial evaluation to a 180-day window and require age, education, sex, APOE ε4 count and Trail Making B. The same filter applies to MRI-only evaluation. The final evaluation directory is `primary5192`. The `nacc_transfer` module generates prediction files and session indices. The `nacc_xai` and `nacc_report` modules evaluate explanations from the original models.

Run the following from the repository root once the transfer indices, training embeddings and frozen checkpoints are available. Training and scoring write to the study directory. Keep all generated files private.

```bash
umask 077
export NACC_EVALUATION=/mnt/adni/NACC/202609/primary5192
export PYTHONPATH="$PWD:$PWD/scripts"
mkdir -p "$NACC_EVALUATION/five"
python -m mxai.evaluation.five_train train ADNI5 OASIS3
python -m mxai.evaluation.five_cache
python -m mxai.evaluation.five_train NACC
python -m mxai.evaluation.five_scores ADNI5 OASIS3 NACC
python -m mxai.evaluation.five_verify control
python -m mxai.evaluation.five_verify
```

The matched comparison uses 195 ADNI test examinations, 793 OASIS-3 examinations and 5,192 NACC examinations. The masked models set MMSE and Digit Symbol to ADNI training medians. The refits learn from the remaining five predictors. The final verification command recomputes metrics from saved probabilities without retraining.

### NACC error analysis and sensitivity checks

With the archived 365-day evaluation and final five-predictor outputs available, run
`python -m mxai.evaluation.nacc_diagnostics --root /mnt/adni/NACC/202609`.
The command writes the selection summary, nine confusion matrices and class metrics
to `primary5192/diagnostics/`. It prints the archived window comparison and counts
changed predictions after harmonization. Recall intervals use 1,000 participant
bootstrap draws with seed 43. Use `--output` to choose a separate private directory.

## Code structure

| Directory | Contents |
|---|---|
| [Data](mxai/data/) | Cohort alignment, preprocessing and quality control |
| [Models](mxai/models/) and [training](mxai/training/) | Encoders, classifiers and tuning |
| [Fusion](mxai/fusion/), [intermediate fusion](mxai/intermediate/) and [dropout](mxai/dropout/) | Multimodal experiments |
| [Evaluation](mxai/evaluation/) and [explainability](mxai/explainability/) | Benchmarks, attribution and validation |
| [Scripts](scripts/) and [tests](tests/) | Workflow launchers and automated checks |

Run `python -m unittest discover` to execute the tests. Integration checks skip when their required datasets are absent. The full suite requires trained checkpoints and CUDA.

## Citation

If you use this implementation, please cite the accompanying manuscript.

```bibtex
@unpublished{brima_mxai,
  title  = {Generalization of Multimodal Dementia Classifiers and Their Explanations Across Cohorts and Cognitive Test Conditions},
  author = {Brima, Yusuf and Atemkeng, Marcellin and Namamula, Lakshmana Rao and Vacavant, Antoine},
  note   = {Manuscript},
  url    = {https://github.com/yusufbrima/mxaiadni}
}
```

## License

The code is available under the [MIT License](LICENSE). Each cohort's data use agreement applies separately.
