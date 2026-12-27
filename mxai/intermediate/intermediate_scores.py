from pathlib import Path
import csv
from collections import defaultdict
import shutil
import time

root = Path("results/revision/intermediate/cv")
while True:
    lines = [
        "ADNI development AUROC    five completed folds only    refresh 10s",
        "Model  Task             Head        Frozen   Best    Change   Mode, steps",
    ]
    for b in ["sfcn", "dense"]:
        for t in ["CN_MCI_Dementia", "CN_Dementia", "CN_MCI", "MCI_Dementia"]:
            for a in ["baseline", "concat", "gate", "attention", "residual", "bilinear"]:
                files = sorted((root / b / t).glob("fold_*/" + a + ".csv"))
                if len(files) != 5:
                    continue
                scores = defaultdict(float)
                for f in files:
                    with open(f) as fp:
                        for row in csv.DictReader(fp):
                            scores[row["mode"], row["steps"]] += float(row["auroc"]) / 5
                best = max(scores, key=scores.get)
                base = scores["frozen", "0"]
                lines.append(
                    f"{b:6} {t:16} {a:10} {base:.4f}  {scores[best]:.4f}  {scores[best] - base:+.4f}   {best[0]} {best[1]}"
                )
    w, h = shutil.get_terminal_size()
    print("\033[H\033[J" + "\n".join(x[: w - 1] for x in lines[: h - 1]), flush=True)
    time.sleep(10)
