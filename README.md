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
   pip install -r requirements.txt
   ```

## Configuration

Set `ADNI_DATA_DIR` and `ADNI_RAW_DIR` to the local clinical and MRI directories.
The defaults are `~/Data/ADNI_Data` and `~/Data/ADNI`. Review cohort-specific
paths and preprocessing requirements before running a pipeline.

For optional ADNI transfers, pass an SSH alias via `--ssh` or set
`ADNI_GCE_TARGET` to `user@instance` and configure the project and zone in gcloud.

## Running the code

From the repository root, use Python module names so imports resolve across
packages. For example, inspect the multimodal trainer options with

```bash
python -m mxai.training.multimodal_trainer --help
```

The examples below are separate entry points. Each assumes its input files
or checkpoints already exist. Check the interpreter paths in `scripts/` for
the Conda and benchmark environments used by the GPU workflows.

| Stage | Example command |
|---|---|
| Cohort preparation | `bash scripts/run_foundation.sh` |
| MRI training | `python -m mxai.training.vision_trainer` |
| Clinical training | `python -m mxai.training.tabular_trainer` |
| Multimodal training | `python -m mxai.training.multimodal_trainer --experiment 0 --fusion concat` |
| Fusion search | `bash scripts/run_fusion_study.sh` |
| Intermediate fusion | `bash scripts/run_intermediate.sh train` |
| Modality dropout | `bash scripts/run_dropout.sh train` |
| Attribution analysis | `bash scripts/run_explain.sh analysis full` |

The optional tabular benchmarks use `requirements-benchmark.txt`. The legacy
DeepBrain preprocessing script also requires a compatible TensorFlow environment.

Three-class discrimination uses macro one-versus-rest AUROC. Binary tasks
use positive-class AUROC.

Run the tests with `python -m unittest discover`. Integration checks skip
when their input data is absent. Running the full suite requires trained
checkpoints and a CUDA GPU.

## Repository contents

Git tracks Python source under `mxai/` and `tests/`, shell scripts under
`scripts/`, dependency lists, the README and the license. Manuscripts, notebooks, data, weights, caches,
figures and results stay local. Update the allowlist in `.gitignore` before
adding a new source directory. Some plotting scripts use local manuscript
templates for publication bundles.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
