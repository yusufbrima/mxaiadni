"""Run an isolated search using the study's development splits and model recipes."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from mxai.config import RESULTS_DIR

TASK_CLASSES = {
    "three-class": ("CN", "MCI", "Dementia"),
    "cn-ad": ("CN", "Dementia"),
    "cn-mci": ("CN", "MCI"),
    "mci-ad": ("MCI", "Dementia"),
}


def vision_jobs(model, tasks, trials, output):
    import torch
    import numpy as np
    from mxai.training import train_medicalnet as base

    if not torch.cuda.is_available():
        raise RuntimeError(f"{model} tuning requires CUDA.")
    torch.set_num_threads(2 if model == "dense" else 1)
    if model == "dense":
        from mxai.training import tune_dense

        data = base.read_index(tune_dense.OUT)
        for task in tasks:
            for scope in base.SCOPES:
                yield tune_dense.run(data, task, scope, output=output, trials=trials)
        return

    from mxai.training import tune_medicalnet

    if model == "sfcn":
        from mxai.models.sfcn_ukb import OUT, UKBSFCN

        variants = ["sfcn"]
    else:
        OUT = base.OUT
        variants = base.RELEASES
    data = base.read_index(OUT)
    for n in variants:
        if n == "sfcn":
            block = UKBSFCN().feature_extractor[4:].eval()
            path = OUT / "stem.npy"
        else:
            block = base.MedicalNet(n).layer4
            path = OUT / f"r{n}_layer3.npy"
        block = block.to(device="cuda", memory_format=torch.channels_last_3d)
        maps = torch.from_numpy(np.load(path)).cuda()
        for task in tasks:
            for scope in base.SCOPES:
                yield tune_medicalnet.run(n, task, scope, block, maps, data, output=output)
        del block, maps


def run(model, tasks, trials, output):
    if model == "fusion":
        from mxai.fusion import fusion_search

        for classes in tasks:
            fusion_search.main("_".join(classes), "search", trials=trials, output=output)
        return
    if model in ("xgboost", "tabpfn"):
        from mxai.training import tune_tabular

        tune_tabular.main(
            "XGBoost" if model == "xgboost" else "TabPFN3.5", tasks=tasks, output=output
        )
        return
    import pandas as pd

    if model == "clinical":
        from mxai.training import train_clinical

        (output / "recipes.json").write_text(json.dumps(train_clinical.RECIPES, indent=2))
        scopes = [f"fold_{i}" for i in range(5)] + ["holdout", "development"]
        jobs = (
            train_clinical.run((task, scope), output=output) for task in tasks for scope in scopes
        )
    else:
        jobs = vision_jobs(model, tasks, trials, output)
    scores = []
    for row in jobs:
        scores.append(row)
        pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=["dense", "medicalnet", "sfcn", "clinical", "fusion", "tabpfn", "xgboost"]
    )
    parser.add_argument("task", choices=[*TASK_CLASSES, "all"])
    parser.add_argument("--trials", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.model in ("dense", "fusion"):
        if not args.trials or args.trials < 1:
            parser.error("Specify a positive --trials budget.")
    elif args.trials is not None:
        parser.error("This model has a fixed candidate set.")
    os.umask(0o077)
    tasks = list(TASK_CLASSES.values()) if args.task == "all" else [TASK_CLASSES[args.task]]
    foundation = RESULTS_DIR / "revision" / "foundation"
    for file in ("manifest.csv", "schema.json"):
        if not (foundation / file).is_file():
            parser.error(f"Missing {foundation / file}. Prepare the foundation first.")
    output = args.output_dir
    if output is None:
        root = RESULTS_DIR / "sweeps"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{args.model}-{args.task}-", dir=root))
    else:
        output.mkdir(parents=True, exist_ok=False)
    print(f"Sweep outputs: {output}", flush=True)
    (output / "run.json").write_text(
        json.dumps(dict(model=args.model, tasks=tasks, trials=args.trials), indent=2)
    )
    try:
        run(args.model, tasks, args.trials, output)
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
