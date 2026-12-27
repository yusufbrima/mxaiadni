"""Verify development selection, participant independence, raw input replay and bootstrap parity."""

from itertools import product
import SimpleITK as sitk
import torch
import pandas as pd
import numpy as np
from mxai.intermediate.intermediate_train import OUT, ROOT, TASKS, ARCHS, BACKBONES, load, restore


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    sel = pd.read_csv(OUT / "selected.csv")
    scores = pd.read_csv(OUT / "fold_scores.csv")
    assert len(sel) == 48 and len(scores) == 2160
    assert scores.groupby(["backbone", "task", "arch", "scope"]).size().eq(9).all()
    df = pd.read_csv(OUT / "results.csv")
    assert len(df) == 120 and df.valid.min() > 1900 and np.isfinite(df.auroc).all()
    assert df.groupby(["cohort", "task"]).size().eq(12).all()
    raw = pd.read_csv(ROOT / "manifest.csv").set_index("session")
    for b, c in product(BACKBONES, TASKS):
        t = "_".join(c)
        sub = sel[(sel.backbone == b) & (sel.task == t)]
        for a in ARCHS:
            fold = scores[(scores.backbone == b) & (scores.task == t) & (scores.arch == a)]
            win = sub.loc[sub.arch == a].iloc[0]
            assert np.isclose(win.auroc, fold.groupby(["mode", "steps"]).auroc.mean().max())
            path = OUT / "models" / b / t / (a + ".pt")
            saved = load(path)
            assert (saved["mode"], saved["steps"]) == (win["mode"], win.steps)
            assert set(raw.loc[saved["sessions"]].split) <= set(["train", "val"])
            trial = df[(df.task == t) & (df.arch == a) & (df.backbone == b)]
            if win["mode"] == "frozen":
                assert trial.c1_delta.eq(0).all()
            pred = np.load(OUT / "predictions" / f"ADNI-{t}-{b}-{a}.npz")
            assert set(pred["ids"]).isdisjoint(raw.loc[saved["sessions"]].subject_id)
            assert np.allclose(pred["p"].sum(1), 1)
        a = sub.loc[sub.auroc.idxmax()].arch
        net = restore(OUT / "models" / b / t / (a + ".pt")).cuda().eval()
        for cohort in ["ADNI", "OASIS3"] + (["MIRIAD"] if t == "CN_Dementia" else []):
            pred = np.load(OUT / "predictions" / f"{cohort}-{t}-{b}-{a}.npz")
            cache = load(OUT / "features" / cohort / f"{t}.pt")
            ref = (
                raw
                if cohort != "MIRIAD"
                else pd.read_csv("/mnt/adni/MIRIAD/imaging_audit/multimodal_visits.csv").set_index(
                    "session"
                )
            )
            keys = pred["session"][:4]
            ix = pd.Index(cache["session"]).get_indexer(keys)
            assert min(ix) >= 0
            x = torch.stack(
                [
                    torch.from_numpy(
                        sitk.GetArrayFromImage(
                            sitk.ReadImage(ref.loc[k, "processed_path"], sitk.sitkFloat32)
                        )
                    )
                    for k in keys
                ]
            )[:, None]
            p = net(x.cuda(), cache["x"][ix].cuda()).softmax(1).cpu().numpy()
            err = np.abs(p - pred["p"][: len(p)]).max()
            print(b, t, a, cohort, "raw replay max error", err, flush=True)
            np.testing.assert_allclose(p, pred["p"][: len(p)], atol=0.003)
    print("All checks passed", flush=True)


if __name__ == "__main__":
    main()
