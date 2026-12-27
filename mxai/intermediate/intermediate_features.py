"""Cache evaluation inputs to the final vision blocks, without fitting or scoring."""

import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import SimpleITK as sitk
from mxai.intermediate.intermediate_train import (
    OUT,
    PRIOR,
    TASKS,
    ROOT,
    FEATURES,
    load_vision,
    load,
    save,
    trunk_of,
    describe,
)

MIRIAD = Path("/mnt/adni/MIRIAD/imaging_audit")


class Scans(torch.utils.data.Dataset):
    def __init__(self, frame):
        self.paths = frame.processed_path.tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = sitk.GetArrayFromImage(sitk.ReadImage(self.paths[i], sitk.sitkFloat32))
        assert x.shape == (128, 128, 128) and np.isfinite(x).all()
        return torch.from_numpy(x)[None]


@torch.no_grad()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    raw = pd.read_csv(ROOT / "manifest.csv")
    tr = raw[raw.fold.ge(0)]
    for cohort in ("ADNI", "OASIS3", "MIRIAD"):
        folder = OUT / "features" / cohort
        if cohort == "MIRIAD":
            d = pd.read_csv(MIRIAD / "multimodal_visits.csv")
            tasks = [("CN", "Dementia")]
        else:
            d = raw[raw.fold.lt(0) & raw.cohort.eq(cohort)].reset_index(drop=True)
            tasks = TASKS
        assert set(d.subject_id).isdisjoint(tr.subject_id) and d.session.is_unique
        assert len(d) == dict(ADNI=199, OASIS3=832, MIRIAD=234)[cohort]
        models = {}
        chunks = {}
        for classes in tasks:
            task = "_".join(classes)
            sessions = tr[tr.Group.isin(classes)].session
            for b in ("sfcn", "dense"):
                models[b, task] = (
                    load_vision(b + "_tuned", classes, "development", training_sessions=sessions)
                    .cuda()
                    .eval()
                )
                chunks[b, task] = []
        first = next(iter(models.values()))
        for i, image in enumerate(
            torch.utils.data.DataLoader(Scans(d), batch_size=4, num_workers=2)
        ):
            image = image.cuda()
            sfcn = trunk_of(first, "sfcn", image).cpu()
            for (b, t), net in models.items():
                chunks[b, t].append(sfcn if b == "sfcn" else trunk_of(net, b, image).cpu())
            if i % 25 == 0:
                print(cohort, i * 4, len(d), flush=True)
        for classes in tasks:
            t = "_".join(classes)
            ref = load(PRIOR / "evaluation_cache" / cohort / (t + ".pt"))
            keep = d.Group.isin(classes)
            sub = d[keep]
            assert sub.session.tolist() == ref["session"] and sub.subject_id.tolist() == ref["ids"]
            assert np.array_equal(pd.Index(classes).get_indexer(sub.Group), ref["y"].numpy())
            result = dict(
                session=ref["session"],
                x=torch.tensor(sub.reindex(columns=FEATURES).values, dtype=torch.float32),
            )
            for b, j in [("sfcn", 2), ("dense", 5)]:
                net = models[b, t]
                maps = torch.cat(chunks[b, t])[keep.to_numpy()]
                logits = torch.cat(
                    [
                        net.head(net.encoder.projection(describe(net, b, z.cuda())))
                        for z in maps.split(32)
                    ]
                )
                delta = (logits.cpu().softmax(1) - ref["xs"][j].softmax(1)).abs().max().item()
                assert delta < 0.003, (cohort, b, t, delta)
                result[b] = maps
                print(cohort, b, t, "max branch discrepancy", delta, flush=True)
            save(result, folder / (t + ".pt"))
    (OUT / "features.ok").write_text("checked\n")
    print("Verified 9 cohort-task caches", flush=True)


if __name__ == "__main__":
    main()
