"""Display progress for the validation analyses."""

import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

p = Path("results/revision/explainability")
while True:
    print(
        "\033[H\033[JXAI VALIDATION    "
        + datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S %Z")
        + "    Ctrl-b d to detach",
        flush=True,
    )
    print("Pilot completed: 192 evaluations | 96 pairs | 5376 regional tests")
    for part, target in [("precision", 192), ("full", 4056)]:
        n = len(list((p / "validation" / part).glob("*/*/*.npz")))
        print(f"{part:12}{n:5} / {target:4}   {100 * n / target:5.1f}%")
    for name in ("precision", "dense", "sfcn", "analysis"):
        file = p / (name + ".log")
        if file.exists():
            print("\n" + name + "\n" + "\n".join(file.read_text().splitlines()[-3:]))
    time.sleep(4)
