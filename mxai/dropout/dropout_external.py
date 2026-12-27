"""Cache only the original frozen branches. Fusion inference requires the training lock."""

import os
import numpy as np
import pandas as pd
import torch
from mxai.dropout.dropout_cache import OUT
from mxai.fusion.fusion_evaluate import Images, MIRIAD, ROOT, TASKS, load_vision
from mxai.fusion.fusion_late import OUT as STUDY
from mxai.fusion.paired_fusion import load_paired
from mxai.models.clinical_encoder import FEATURES
from mxai.models.sfcn_ukb import prepare
from mxai.fusion.fusion_adapt import features


@torch.no_grad()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    raw = pd.read_csv(ROOT / "manifest.csv")
    dev = raw[raw.fold.ge(0)]
    for cohort in ["ADNI", "OASIS3", "MIRIAD"]:
        folder = OUT / "evaluation_cache" / cohort
        folder.mkdir(exist_ok=True, parents=True)
        if cohort == "MIRIAD":
            d = pd.read_csv(MIRIAD / "multimodal_visits.csv")
            classes_list = [("CN", "Dementia")]
        else:
            d = raw[raw.cohort.eq(cohort) & raw.fold.lt(0)].reset_index(drop=True)
            classes_list = TASKS
        assert len(d) == dict(ADNI=199, OASIS3=832, MIRIAD=234)[cohort]
        assert set(d.subject_id).isdisjoint(dev.subject_id) and d.session.is_unique
        if all((folder / ("_".join(c) + ".pt")).exists() for c in classes_list):
            continue
        paired = {}
        dense = {}
        for cls in classes_list:
            paired[cls] = load_paired(cls).cuda().eval()
            dense[cls] = (
                load_vision(
                    "dense_tuned",
                    cls,
                    "development",
                    training_sessions=dev[dev.Group.isin(cls)].session,
                )
                .cuda()
                .eval()
            )
        stem = paired[classes_list[0]].vision.encoder.backbone.feature_extractor[:4]
        xs = torch.tensor(d.reindex(columns=FEATURES).values, dtype=torch.float32, device="cuda")
        chunks = {c: [] for c in classes_list}
        for j, image in enumerate(
            torch.utils.data.DataLoader(Images(d), batch_size=4, num_workers=2)
        ):
            image = image.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                maps = stem(prepare(image).contiguous(memory_format=torch.channels_last_3d))
            for c in classes_list:
                v, t, vl, tl = features(paired[c], maps, xs[4 * j : 4 * j + len(image)])
                dv = dense[c].encoder(image)
                chunks[c].append(tuple(x.cpu() for x in [v, t, vl, tl, dv, dense[c].head(dv)]))
            if j % 25 == 0:
                print(cohort, j * 4, len(d), "frozen branch embeddings", flush=True)
        for c in classes_list:
            task = "_".join(c)
            ix = d.Group.isin(c)
            selected = d[ix]
            x = [torch.cat(items)[ix.to_numpy()] for items in zip(*chunks[c])]
            refpath = STUDY / cohort / f"{task}.csv"
            if cohort == "MIRIAD":
                refpath = STUDY / "dense_late" / cohort / "longitudinal" / f"{task}.csv"
            ref = pd.read_csv(refpath).set_index("session").loc[selected.session]
            assert np.array_equal(ref.Group, selected.Group) and np.array_equal(
                ref.subject_id, selected.subject_id
            )
            for k, key in [(2, "vision"), (3, "clinical"), (5, "dense")]:
                p = ref[[key + "__" + label for label in c]].values
                diff = np.abs(p - x[k].softmax(1).numpy()).max()
                print(cohort, task, key, "max difference", diff, flush=True)
                assert diff < 0.003
            baseline = (
                selected.visit.eq(1) if cohort == "MIRIAD" else selected.Group.notna()
            ).tolist()
            torch.save(
                dict(
                    xs=x,
                    session=selected.session.tolist(),
                    ids=selected.subject_id.tolist(),
                    y=torch.tensor(pd.Index(c).get_indexer(selected.Group)),
                    baseline=baseline,
                ),
                folder / f"{task}.pt",
            )
    print("Frozen evaluation features verified", flush=True)


if __name__ == "__main__":
    main()
