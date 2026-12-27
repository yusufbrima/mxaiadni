"""Supplement the frozen OASIS-3 comparison without rerunning fusion."""

import os
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from mxai.fusion.fusion_evaluate import Images, ROOT, OUT, TASKS, load_vision
from mxai.models.sfcn_ukb import OUT as MRI


@torch.inference_mode()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    folder = OUT / "OASIS3"
    assert (folder / "complete").read_bytes() == (OUT / "lock.json").read_bytes()
    raw = pd.read_csv(ROOT / "manifest.csv")
    dev = raw[raw.fold.ge(0)]
    d = raw[raw.cohort.eq("OASIS3") & raw.split.eq("external")].reset_index(drop=True)
    assert len(d) == 832 and d.subject_id.nunique() == 453 and d.session.is_unique
    assert set(dev.cohort) == {"ADNI"} and d.fold.lt(0).all()
    for key in ("subject_id", "session", "processed_path"):
        assert set(d[key]).isdisjoint(dev[key])
    nets = {}
    hashes = {}
    for classes in TASKS:
        path = MRI / "dense_tuned" / "_".join(classes) / "development.pt"
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        nets[classes] = (
            load_vision(
                "dense_tuned",
                classes,
                "development",
                training_sessions=dev[dev.Group.isin(classes)].session,
            )
            .cuda()
            .eval()
        )
    pred = {c: [] for c in TASKS}
    for i, x in enumerate(torch.utils.data.DataLoader(Images(d), batch_size=4, num_workers=3)):
        x = x.cuda()
        for c, m in nets.items():
            pred[c].append(m(x).softmax(1).cpu().numpy())
        if i % 25 == 0:
            print(i * 4, flush=True)
    updates = {}
    for c in TASKS:
        path = folder / ("_".join(c) + ".csv")
        tab = pd.read_csv(path, float_precision="round_trip")
        frame = d[d.Group.isin(c)]
        for k in ("session", "subject_id", "Group"):
            assert np.array_equal(tab[k], frame[k])
        p = np.concatenate(pred[c])[frame.index]
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
        for j, k in enumerate(c):
            tab["dense__" + k] = p[:, j]
        updates[path] = tab
    for path, tab in updates.items():
        tmp = path.with_suffix(".tmp")
        tab.to_csv(tmp, index=False)
        os.replace(tmp, path)
    (folder / "dense_hashes.json").write_text(json.dumps(hashes, indent=2))
    print("done")


if __name__ == "__main__":
    main()
