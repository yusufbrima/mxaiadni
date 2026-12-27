# MXAI ADNI

Multimodal deep learning for dementia classification using structural MRI and
clinical assessments. The workflows cover unimodal baselines, feature and
score fusion, missing modalities, external validation and model explanations.

## Repository layout

| Directory | Purpose |
|---|---|
| `mxai/data/` | Cohort preparation, diagnosis mapping, MRI preprocessing and quality checks |
| `mxai/models/` | Clinical and imaging encoders and multimodal networks |
| `mxai/training/` | Training, tuning and feature caching |
| `mxai/fusion/` | Fusion search, adaptation, stacking and comparisons |
| `mxai/intermediate/` | Intermediate fusion training and evaluation |
| `mxai/dropout/` | Modality dropout experiments |
| `mxai/evaluation/` | Metrics, performance audits and benchmark comparisons |
| `mxai/explainability/` | Attribution methods, validation and plotting |
| `scripts/` | Bash entry points for multi-stage runs |
| `tests/` | Unit and integration tests |

## Data access

The study uses three cohorts. Follow the linked access instructions and data use agreement for each cohort you need.

| Cohort and access instructions | Role in the study |
|---|---|
| [ADNI](https://adni.loni.usc.edu/) | Model development, selection and internal testing |
| [OASIS-3](https://sites.wustl.edu/oasisbrains/home/oasis-3/) | External validation of three-class and binary classification |
| [MIRIAD](https://www.ucl.ac.uk/brain-sciences/ion/research/research-centres/dementia-research-centre/research-clinical-trials/minimal-interval-resonance-imaging-alzheimers-disease-miriad) | External validation of binary classification between cognitively normal participants and participants with dementia |

## Requirements

- Python **3.12.13**

## Installation

1. Create and activate a conda environment:

   ```bash
   conda create -n alzdx python=3.12.13
   conda activate alzdx
   ```

2. Install the required dependencies:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install -e .
   ```

## Configuration

Set `ADNI_DATA_DIR` to the data directory containing clinical files and
`mni152.nii.gz`. It defaults to `~/Data/ADNI_Data`. Image preparation reads
raw scan paths from the input CSV. Use `mxai --dry-run prepare adni` to
inspect resolved paths before processing.

For optional ADNI transfers, pass an SSH alias via `--ssh` or set
`ADNI_GCE_TARGET` to `user@instance` and configure the project and zone in gcloud.

## Using the CLI

Install in editable mode from the repository root with `python -m pip install -e .`.
This installs Click and the `mxai` command. The research workflows also need
the dependencies above. Preview a command before starting a GPU job.

```bash
mxai --help
mxai train --help
mxai --dry-run train --fusion cross-attention
```

Use `python -m mxai` if the console command is outside your shell's PATH.
The examples below are independent entry points. Each stage expects the
corresponding inputs or checkpoints to exist.

| Stage | Example command |
|---|---|
| Prepare ADNI images | `mxai prepare adni` |
| Prepare OASIS-3 images | `mxai prepare oasis3` |
| Prepare MIRIAD images | `mxai prepare miriad` |
| Build joint ADNI and OASIS-3 tables | `mxai prepare foundation` |
| Sweep fusion hyperparameters | `mxai sweep fusion --task three-class --trials 30` |
| Train an MRI model | `mxai train mri` |
| Train a clinical model | `mxai train clinical` |
| Train a three-class concatenation model | `mxai train` |
| Train a binary cross-attention model | `mxai train --task cn-ad --fusion cross-attention` |
| Search fusion configurations | `mxai fusion search` |
| Train intermediate fusion models | `mxai intermediate train` |
| Evaluate modality dropout | `mxai dropout evaluate` |
| Analyze saved attributions | `mxai explain analysis --scope full` |
| Plot attribution results | `mxai explain charts --scope pilot` |

Training tasks are `three-class` (default), `cn-ad`, `cn-mci` and `mci-ad`.
The multimodal trainer supports `concat` (default) and `cross-attention`.
Use `--help` after any command to see available stages and options.

### Image preparation

Choose the cohort explicitly. ADNI and OASIS-3 require a CSV with
`subject_id` and `file_path`. Relative image paths resolve from the CSV
directory. Use unique NIfTI basenames. The default files are
`results/adni_file_mapping.csv` and `results/oasis3_file_mapping.csv`.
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

### Hyperparameter sweeps

Choose a model and an explicit task. Use `--task all` to run all four
diagnostic tasks. Each run writes to a new directory under `results/sweeps/`
or a new path supplied with `--output-dir`. Study checkpoints remain in place.
The sweep uses the original model-specific validation objectives and ADNI
development folds. It does not promote a winner to the inference pipeline.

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

```bash
mxai sweep --help
mxai --dry-run sweep fusion --task cn-ad --trials 10
mxai sweep xgboost --task cn-ad --python /path/to/benchmark/bin/python
```

The original `mxai fusion search` workflow runs all study tasks and the
dropout stage in the study output tree. Use `mxai sweep fusion` for isolated
experiments. The Bash launchers remain available in `scripts/`.

Three-class discrimination uses macro one-versus-rest AUROC. Binary tasks
use positive-class AUROC.

Run the tests with `python -m unittest discover`. Integration checks skip
when their input data is absent. Running the full suite requires trained
checkpoints and a CUDA GPU.

## Repository contents

Git tracks Python source under `mxai/` and `tests/`, shell scripts under
`scripts/`, dependency and package configuration, the README and the license. Manuscripts, notebooks, data, weights, caches,
figures and results stay local. Update the allowlist in `.gitignore` before
adding a new source directory. Some plotting scripts use local manuscript
templates for publication bundles.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
