"""Display development AUROC only, so held-out results cannot steer the search."""

from pathlib import Path
import csv
from collections import defaultdict
import time
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo

base = Path("results/revision/modality_dropout")
names = {
    "baseline": "A1",
    "concat": "A2",
    "gate": "A3",
    "attention": "A4",
    "residual": "A5",
    "bilinear": "A6",
}
tasks = {
    "CN_MCI_Dementia": "3-way",
    "CN_Dementia": "CN-Dem",
    "CN_MCI": "CN-MCI",
    "MCI_Dementia": "MCI-Dem",
}


def render():
    now = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S %Z")
    lines = [
        f"ADNI development    {now}     five-fold mean AUROC     update 10s",
        "C1 = no dropout   Pick = 60% paired + 20% clinical only + 20% MRI only",
        "MRI     Task    Head Pick    Paired C1>Pick   Clinical C1>Pick    MRI C1>Pick",
    ]
    done = sorted(base.glob("*/*/*/done"), key=lambda p: p.stat().st_mtime, reverse=True)
    for flag in done:
        scores = defaultdict(lambda: defaultdict(float))
        with open(flag.parent / "folds.csv") as f:
            for r in csv.DictReader(f):
                scores[r["schedule"]][r["condition"]] += float(r["auroc"]) / 5
        best = max(
            scores,
            key=lambda k: (
                0.6 * scores[k]["both"] + 0.2 * scores[k]["clinical"] + 0.2 * scores[k]["vision"]
            ),
        )
        text = f"{r['backbone']:7} {tasks[r['task']]:8} {names[r['arch']]:4} {best:4} "
        for key in ["both", "clinical", "vision"]:
            text += f"  {scores['C1'][key]:.3f} > {scores[best][key]:.3f}   "
        lines.append(text)
    return lines


if __name__ == "__main__":
    while True:
        w, h = shutil.get_terminal_size()
        print("\033[H\033[J" + "\n".join(r[: w - 1] for r in render()[: h - 1]), flush=True)
        time.sleep(10)
