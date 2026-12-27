"""Command-line entry points for the research workflows."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[1]
TRAINERS = {"mri": "vision", "clinical": "tabular", "multimodal": "multimodal"}
TASKS = {"three-class": "0", "cn-ad": "1", "cn-mci": "2", "mci-ad": "3"}


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--dry-run", is_flag=True, help="Show the command without running it.")
def cli(dry_run):
    """Prepare cohorts, train models and analyze explanations."""


def launch(*args, env=None):
    if click.get_current_context().find_root().params["dry_run"]:
        overrides = [f"{key}={value}" for key, value in (env or {}).items()]
        click.echo(shlex.join(["env", *overrides, *args] if overrides else args))
        return
    try:
        result = subprocess.run(
            args,
            check=False,
            cwd=ROOT,
            env={**os.environ, "MXAI_PYTHON": sys.executable, **(env or {})},
        )
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    if result.returncode:
        raise click.exceptions.Exit(
            result.returncode if result.returncode > 0 else 128 - result.returncode
        )


def script(name, *args, env=None):
    path = f"scripts/run_{name}.sh"
    if not (ROOT / path).is_file():
        raise click.ClickException(
            "Install from the repository with pip install -e . to use Bash workflows."
        )
    launch("bash", path, *args, env=env)


PATH = click.Path(path_type=Path, resolve_path=True)
PYTHON = click.Path(exists=True, dir_okay=False, executable=True, resolve_path=False)


@cli.command()
@click.argument("cohort", type=click.Choice(["adni", "oasis3", "miriad", "foundation"]))
@click.option(
    "--mapping", type=PATH, help="ADNI or OASIS-3 input CSV with subject_id and file_path."
)
@click.option("--template", type=PATH, help="Registration template for ADNI or OASIS-3.")
@click.option("--output-dir", type=PATH, help="ADNI or OASIS-3 processed image directory.")
@click.option("--output-map", type=PATH, help="ADNI or OASIS-3 processed CSV.")
@click.option(
    "--python",
    "interpreter",
    type=PYTHON,
    help="Image interpreter. Defaults to MXAI_PREPROCESS_PYTHON or the active Python.",
)
@click.option("--miriad-root", type=PATH, help="MIRIAD data root (default /mnt/adni/MIRIAD).")
def prepare(cohort, mapping, template, output_dir, output_map, interpreter, miriad_root):
    """Preprocess one MRI cohort or build the joint ADNI/OASIS-3 foundation."""
    from mxai.config import DATA_DIR, RESULTS_DIR

    if miriad_root and cohort != "miriad":
        raise click.UsageError("--miriad-root is only valid for MIRIAD.")
    if cohort in ("foundation", "miriad") and any((mapping, template, output_dir, output_map)):
        raise click.UsageError("Mapping, template and output options apply to ADNI or OASIS-3.")
    if cohort == "foundation":
        if interpreter:
            raise click.UsageError(
                "--python is for image preprocessing. Run foundation in the active environment."
            )
        return script("foundation")
    interpreter = interpreter or os.environ.get("MXAI_PREPROCESS_PYTHON")
    python = os.path.abspath(interpreter) if interpreter else sys.executable
    if cohort == "miriad":
        env = {"MXAI_PREPROCESS_PYTHON": python}
        if miriad_root:
            env["MIRIAD_ROOT"] = str(miriad_root)
        return script("miriad_images", env=env)
    filename = (
        "processed_files_mapping.csv" if cohort == "adni" else "processed_oasis3_file_mapping.csv"
    )
    launch(
        python,
        "-m",
        "mxai.data.prepare_images",
        cohort,
        "--mapping",
        str(mapping or RESULTS_DIR / f"{cohort}_file_mapping.csv"),
        "--template",
        str(template or DATA_DIR / "mni152.nii.gz"),
        "--output-dir",
        str(output_dir or DATA_DIR / f"{cohort.upper()}_PROCESSED"),
        "--output-map",
        str(output_map or RESULTS_DIR / filename),
    )


@cli.command()
@click.argument(
    "model",
    type=click.Choice(["clinical", "xgboost", "tabpfn", "dense", "sfcn", "medicalnet", "fusion"]),
)
@click.option(
    "--task",
    type=click.Choice(list(TASKS) + ["all"]),
    required=True,
    help="Select a diagnosis comparison or explicitly run all four.",
)
@click.option(
    "--trials",
    type=click.IntRange(min=1),
    help="Optuna trials per study. DenseNet defaults to 9 per scope, fusion to 30 per task.",
)
@click.option(
    "--output-dir",
    type=PATH,
    help="New run directory. Defaults to a unique folder under results/sweeps.",
)
@click.option(
    "--python",
    "interpreter",
    type=PYTHON,
    help="Interpreter with the selected model's dependencies.",
)
def sweep(model, task, trials, output_dir, interpreter):
    """Tune a model on ADNI development folds without replacing study outputs."""
    defaults = {"fusion": 30, "dense": 9}
    if trials is not None and model not in defaults:
        raise click.UsageError(
            "--trials applies only to dense and fusion. Other models use fixed candidate sets."
        )
    if output_dir and output_dir.exists():
        raise click.UsageError(
            "--output-dir must be a new directory to avoid replacing previous results."
        )
    args = []
    if model in defaults:
        args.extend(["--trials", str(trials or defaults[model])])
    if output_dir:
        args.extend(["--output-dir", str(output_dir)])
    python = os.path.abspath(interpreter) if interpreter else sys.executable
    launch(python, "-u", "-m", "mxai.training.sweep", model, task, *args)


@cli.command()
@click.argument("model", type=click.Choice(list(TRAINERS)), default="multimodal")
@click.option("--task", type=click.Choice(list(TASKS)), default="three-class", show_default=True)
@click.option(
    "--fusion",
    type=click.Choice(["concat", "cross-attention"]),
    help="Multimodal only. Defaults to concat.",
)
def train(model, task, fusion):
    """Train a multimodal (default), MRI or clinical model."""
    args = ["--experiment", TASKS[task]]
    if fusion and model != "multimodal":
        raise click.UsageError("--fusion requires the multimodal trainer.")
    if model == "multimodal":
        args.extend(["--fusion", "cross_attn" if fusion == "cross-attention" else "concat"])
    launch(sys.executable, "-m", f"mxai.training.{TRAINERS[model]}_trainer", *args)


@cli.command()
@click.argument("stage", type=click.Choice(["search", "adapt", "evaluate"]))
def fusion(stage):
    """Run fusion search, adaptation or evaluation."""
    script({"search": "fusion_study", "adapt": "fusion_adapt", "evaluate": "fusion_eval"}[stage])


@cli.command()
@click.argument("stage", type=click.Choice(["cache", "train", "evaluate", "external", "plot"]))
def dropout(stage):
    """Run a modality dropout stage."""
    script("dropout", "eval" if stage == "evaluate" else stage)


@cli.command()
@click.argument("stage", type=click.Choice(["starts", "dense", "features", "train", "evaluate"]))
def intermediate(stage):
    """Cache features, train or evaluate intermediate fusion models."""
    if stage in ("starts", "dense"):
        script("intermediate", "cache", stage)
    else:
        script("intermediate", "eval" if stage == "evaluate" else stage)


@cli.command()
@click.argument("stage", type=click.Choice(["analysis", "charts", "panels", "summary"]))
@click.option(
    "--scope",
    type=click.Choice(["pilot", "full", "both"]),
    help="Analysis and charts only. Defaults to both.",
)
def explain(stage, scope):
    """Analyze saved attributions or generate plots."""
    if scope and stage not in ("analysis", "charts"):
        raise click.UsageError("--scope applies only to analysis and charts.")
    script("explain", stage, *([scope] if scope in ("pilot", "full") else []))
