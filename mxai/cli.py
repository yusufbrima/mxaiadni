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


def launch(*args):
    if click.get_current_context().find_root().params["dry_run"]:
        click.echo(shlex.join(args))
        return
    try:
        result = subprocess.run(
            args, check=False, cwd=ROOT, env={**os.environ, "MXAI_PYTHON": sys.executable}
        )
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    if result.returncode:
        raise click.exceptions.Exit(
            result.returncode if result.returncode > 0 else 128 - result.returncode
        )


def script(name, *args):
    path = f"scripts/run_{name}.sh"
    if not (ROOT / path).is_file():
        raise click.ClickException(
            "Install from the repository with pip install -e . to use Bash workflows."
        )
    launch("bash", path, *args)


@cli.command()
@click.argument("cohort", type=click.Choice(["foundation", "miriad"]), default="foundation")
def prepare(cohort):
    """Prepare the foundation dataset (default) or MIRIAD images."""
    script("foundation" if cohort == "foundation" else "miriad_images")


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
