"""Monitor the cached explanation jobs without loading participant images."""

import shutil
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

p = Path("results/revision/explainability")
while True:
    rows = [
        "EXPLANATION STUDY   "
        + datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S %Z")
        + "   Update 3s    Ctrl-b d detaches",
        f"Exact 8-player decompositions {len(list((p / 'coalitions').glob('*.csv')))}/8 backbone-task sets",
        "Spatial pilot   fixed dementia minus CN margin    64 unique participants",
        "Model          Task                 Scored  Repeat MRI  Regional tests",
    ]
    for task in ["CN_Dementia", "CN_MCI_Dementia"]:
        for b in ["dense", "sfcn"]:
            n = len(list((p / "spatial" / b / task).glob("*.npz")))
            rows.append(
                f"{b:14} {task:20} {n:2}/48   {n if task == 'CN_Dementia' else 0:4}       {28 * n:6}"
            )
    for name in ["spatial", "summary", "validation"]:
        f = p / (name + ".log")
        if f.exists():
            rows.extend(["", name] + f.read_text().strip().splitlines()[-4:])
    w, h = shutil.get_terminal_size()
    print("\033[H\033[J" + "\n".join(line[: w - 1] for line in rows[: h - 1]), flush=True)
    time.sleep(3)
