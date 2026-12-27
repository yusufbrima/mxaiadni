"""Score candidate zero on the same task-specific transforms as nested tuning."""

import hashlib
import pandas as pd
import numpy as np
from mxai.training.tune_tabular import (
    ROOT,
    OUT,
    TASKS,
    MODELS,
    arrays,
    candidates,
    space,
    score,
    WEIGHTS,
    SHA,
)

FIXED = OUT / "matched_fixed"


def main():
    with WEIGHTS.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    FIXED.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT / "manifest.csv")
    dev = manifest[manifest.fold.ge(0)]
    results = []
    for classes in TASKS:
        task = "_".join(classes)
        d = dev[dev.Group.isin(classes)]
        for fold in range(5):
            va = d[d.fold.eq(fold)]
            x, y, z, t = arrays(d[d.fold.ne(fold)], va, classes)
            for name in MODELS:
                p = next(candidates(name, space(name)[:1], x, y, z))
                pred = va[["subject_id", "session", "fold", "Group"]].copy()
                pred["prediction"] = np.array(classes)[p.argmax(1)]
                for i, c in enumerate(classes):
                    pred["p_" + c] = p[:, i]
                pred.to_csv(FIXED / f"{task}_{name}_{fold}.csv", index=False)
                results.append(dict(task=task, model=name, outer=fold, **score(t, p)))
    result = pd.DataFrame(results)
    result.to_csv(FIXED / "scores.csv", index=False)
    print(result.groupby(["task", "model"]).mean())


if __name__ == "__main__":
    main()
