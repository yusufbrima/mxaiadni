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

Set `ADNI_DATA_DIR` and `ADNI_RAW_DIR` to the local clinical and MRI directories.
The defaults are `~/Data/ADNI_Data` and `~/Data/ADNI`. Review cohort-specific
paths and preprocessing requirements before running a pipeline.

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
| Prepare cohort data | `mxai prepare` |
| Prepare MIRIAD images | `mxai prepare miriad` |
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

The Bash launchers remain available in `scripts/`. MIRIAD preprocessing,
external dropout and fusion evaluation use separate environments. Check
their interpreter paths in the corresponding scripts before running them.

The optional tabular benchmarks use `requirements-benchmark.txt`. The legacy
DeepBrain preprocessing script also requires a compatible TensorFlow environment.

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
