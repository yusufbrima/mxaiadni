"""Read-only tmux monitor for the modality dropout jobs."""

from pathlib import Path
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import time
import shutil

base = Path("results/revision/modality_dropout")
tasks = ["CN_MCI_Dementia", "CN_Dementia", "CN_MCI", "MCI_Dementia"]
arches = ["baseline", "concat", "gate", "attention", "residual", "bilinear"]


def render():
    now = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S %Z")
    lines = [f"MODALITY DROPOUT   {now}     refresh 3s    Ctrl-b d to detach"]
    rows = []
    searches = 0
    heads = 0
    counts = [0, 0, 0]
    for branch in ["sfcn", "dense"]:
        for task in tasks:
            cells = []
            for arch in arches:
                f = base / branch / task / arch
                n = len(list(f.glob("trial_*.json")))
                k = len(list(f.glob("C*.pt")))
                if arch != "baseline":
                    searches += n
                heads += k
                if (f / "done").exists():
                    cells.append("done")
                    with open(f / "folds.csv") as stream:
                        for r in csv.DictReader(stream):
                            if r["condition"] == "both":
                                for j, key in enumerate(["draws", "masked_mri", "masked_clinical"]):
                                    counts[j] += int(r[key])
                elif k or n == (1 if arch == "baseline" else 30):
                    cells.append("C" + str(k) + "/8")
                else:
                    cells.append(f"{n}/30" if n else "-")
            rows.append(f"{branch:6} {task:16}" + "".join(f"{c:>8}" for c in cells))
    lines.extend(
        [
            f"Frozen DenseNet caches {len(list((base / 'cache').glob('*/*.pt')))}/24  |  HPO {searches}/1200  |  Full heads {heads}/384",
            f"CV training draws {counts[0]:,}   MRI hidden {counts[1]:,}   Clinical hidden {counts[2]:,}",
            "Mask counts cover completed blocks only. C = trained schedules.",
            "Backbone / Task              A1      A2      A3      A4      A5      A6",
            *rows,
            "A1 fixed | A2 concat | A3 gate | A4 cross-attn | A5 residual | A6 bilinear",
            "C1 paired control; C2-C8 randomly hide one input during training.",
            f"Selection lock: {'saved' if (base / 'lock.json').exists() else 'pending'}   Evaluation: {len(list((base / 'metrics').glob('*.csv')))}/120 blocks",
        ]
    )
    for name in ["train", "external", "eval"]:
        log = base / (name + ".log")
        if log.exists():
            items = log.read_text(errors="replace").strip().splitlines()
            lines.append(name + ": " + (items[-1] if items else "starting"))
    return lines


if __name__ == "__main__":
    while True:
        width, height = shutil.get_terminal_size()
        view = "\n".join(line[: width - 1] for line in render()[: height - 1])
        print("\033[H\033[J" + view, flush=True)
        time.sleep(3)
