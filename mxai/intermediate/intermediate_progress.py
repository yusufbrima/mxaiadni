from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import shutil
import time

root = Path("results/revision/intermediate")
while True:
    lines = [
        "INTERMEDIATE FUSION     "
        + datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S %Z")
        + "    Refresh 3s     Ctrl-b d detaches",
        f"Fold starts {len(list(root.glob('starts/*/*/*/*.pt')))}/240    DenseNet trunks {len(list(root.glob('trunk/*/*.pt')))}/24",
        "C1 complete pairs | independent projection / clinical / joint / progressive",
        "Each cell shows completed development folds (5 total).",
        "Backbone  Task              Fixed    Concat    Gate   Cross   Resid   Bilin",
    ]
    for b in ["sfcn", "dense"]:
        for task in ["CN_MCI_Dementia", "CN_Dementia", "CN_MCI", "MCI_Dementia"]:
            counts = [
                len(list((root / "cv" / b / task).glob("fold_*/" + a + ".csv")))
                for a in ["baseline", "concat", "gate", "attention", "residual", "bilinear"]
            ]
            lines.append(f"{b:9} {task:16}" + "".join(f"{c:8}" for c in counts))
    lines.append(
        f"Fit blocks {len(list(root.glob('cv/*/*/*/*.csv')))}/240  Final models {len(list(root.glob('models/*/*/*.pt')))}/48   Lock {'saved' if (root / 'lock.json').exists() else 'pending'}"
    )
    for name in ["starts", "trunk", "train", "eval", "report"]:
        path = root / (name + ".log")
        if path.exists() and path.stat().st_size:
            lines.append(name + ": " + path.read_text(errors="replace").strip().splitlines()[-1])
    w, h = shutil.get_terminal_size()
    print("\033[H\033[J" + "\n".join(t[: w - 1] for t in lines[: h - 1]), flush=True)
    time.sleep(3)
