"""Three-class external XAI extension. Store compact region summaries, no raw maps."""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from mxai.explainability.explain_coalitions import FEATURES, MODELS, design, leader, restore, sha
from mxai.explainability.explain_full import bank, grid, load_volume, regional, spatial
from mxai.explainability.explain_setup import OUT, REV, read
from mxai.explainability.explain_spatial import reset

EVAL = Path(os.environ.get("NACC_EVALUATION", "/mnt/adni/NACC/202609/evaluation"))
DEST = EVAL / "explanations"
TASK = "CN_MCI_Dementia"
FIVE = ["AGE", "Female", "APOE4", "PTEDUCAT", "TRABSCOR"]
COND = {"five": [4, 5], "seven": [], "no_MMSE": [4], "no_Digit": [5]}


def manifest(co):
    if co == "NACC":
        d = pd.read_csv(EVAL / "multimodal_cohort.csv")
    else:
        d = pd.read_csv(REV / "foundation/manifest.csv")
        d = d[d.cohort.eq(co) & d.fold.lt(0)].copy()
    d = d.dropna(subset=FIVE)
    assert d.session.is_unique and len(d)
    return d.sort_values("session")


def label(s):
    return hashlib.sha256(str(s).encode()).hexdigest()[:24]


def run(b, co):
    assert Path("/mnt/adni").is_mount()
    os.umask(0o077)
    torch.set_num_threads(1)
    batch = int(os.getenv("XAI_BATCH", "4"))
    folder = DEST / b / co
    folder.mkdir(parents=True, exist_ok=True)
    d = manifest(co)
    path = MODELS / "models" / b / TASK / (leader(b, TASK) + ".pt")
    digest = sha(path)
    assert digest == json.loads((MODELS / "lock.json").read_text())[str(path)]
    net = restore(path).cuda().eval().requires_grad_(False)
    rnd = reset(net, b)
    ref = grid(read(OUT / "reference.nii.gz"))
    base = pd.read_csv(REV / "foundation/manifest.csv").set_index("session")
    refs = pd.read_csv(OUT / "reference_sessions.csv").session.iloc[:8]
    assert base.loc[refs].fold.ge(0).all()
    with torch.no_grad():
        vref = torch.cat(
            [
                net.vision.encoder(x)
                for x in [ref] + [grid(read(p)) for p in base.loc[refs].processed_path]
            ]
        )
    bits, mat = design()
    atlas = read(OUT / "atlas.nii.gz")
    labels = grid(atlas).long().flatten()
    masks = torch.cat(
        [grid(gaussian_filter((atlas == i).astype("float32"), 1.0)) for i in range(1, 15)]
    )
    coords, offsets = bank(atlas, read(OUT / "template_mask.nii.gz") > 0)
    coord = torch.tensor(coords, device="cuda")
    med = net.clinical.encoder.median
    started = time.monotonic()
    count = 0
    for j, (_, row) in enumerate(d.iterrows(), 1):
        file = folder / (label(row.session) + ".npz")
        if file.exists():
            continue
        if shutil.disk_usage(DEST).free < 15 * 2**30:
            raise RuntimeError("disk reserve")
        raw, bl = load_volume(row.processed_path)
        x, blur = grid(raw), grid(bl)
        with torch.no_grad():
            energy = (blur - x).abs().flatten()[coord].mean(1)
            pick = torch.argsort(abs(energy[1:] - energy[0]))[:8].cpu().tolist()
            controls = torch.cat([masks[:1].roll(offsets[k + 1], dims=(2, 3, 4)) for k in pick])
            delta = torch.cat([(blur - x) * masks, (ref - x) * masks, (blur - x) * controls])
            v = torch.cat([net.vision.encoder(z) for z in torch.cat([x, x + delta]).split(batch)])
            data = dict(
                session=row.session,
                subject=row.subject_id,
                group=row.Group,
                sha=digest,
                energy=delta.abs().flatten(1).sum(1).cpu().numpy(),
            )
            del controls, delta
        orig = torch.tensor(row[FEATURES].to_numpy("float32"), device="cuda")[None]
        conditions = COND if co == "ADNI" and torch.isfinite(orig).all() else ["five"]
        for condition in conditions:
            c = orig.clone()
            c[:, COND[condition]] = torch.nan
            y, dx, cam, _ = spatial(net, b, x, c)
            metrics = {}
            with torch.no_grad():
                for key, val in [("input", dx * (x - ref)), ("cam", cam), ("anatomy", x - ref)]:
                    metrics[key] = regional(val, labels)[1]
                cc = c.repeat(9, 1)
                ids = torch.arange(7, device="cuda")
                cc[ids + 1, ids] = med
                cc[-1] = med
                tab = net.clinical.encoder(cc)
                z = net.fused(v.repeat_interleave(9, 0), tab.repeat(len(v), 1))
                scores = (z[:, -1] - z[:, 0]).reshape(len(v), 9)
                metrics["effects"] = (scores[:1] - scores[1:]).cpu().numpy()
                metrics["drift"] = abs(scores[0, 0].item() - y.item())
                metrics["margin"] = y.item()
                metrics["prob"] = z[0].softmax(0).cpu().numpy()
                if co == "NACC":
                    metrics["prob"] = net(x, c).softmax(1)[0].cpu().numpy()
                fields = torch.where(bits, c, med)
                combos = net.clinical.encoder(fields)
                vis = torch.cat([vref, v[:1]])
                logits = net.fused(vis.repeat_interleave(128, 0), combos.repeat(len(vis), 1))
                values = (logits[:, -1] - logits[:, 0]).reshape(-1, 128).double().cpu().numpy()
                vals = np.concatenate([values[:-1], np.tile(values[-1], (9, 1))], axis=1)
                phi = vals @ mat.T
                np.testing.assert_allclose(phi.sum(1), vals[:, -1] - vals[:, 0], atol=1e-6)
                metrics["phi"] = phi
                metrics["group_mri"] = 0.5 * (
                    (vals[:, 128] - vals[:, 0]) + (vals[:, -1] - vals[:, 127])
                )
                metrics["group_clinical"] = vals[:, -1] - vals[:, 0] - metrics["group_mri"]
                if condition == "five":
                    assert abs(phi[:, [5, 6]]).max() < 1e-4
            if condition == "five":
                _, _, randcam, _ = spatial(rnd, b, x, c)
                metrics["reset_cam"] = regional(randcam, labels)[1]
            for key, val in metrics.items():
                if not np.isfinite(val).all():
                    raise ValueError((j, condition, key))
                data[condition + "_" + key] = val
        with file.with_suffix(".tmp").open("wb") as fp:
            np.savez_compressed(fp, **data)
        file.with_suffix(".tmp").replace(file)
        count += 1
        if count == 1 or count % 25 == 0:
            print(
                time.strftime("%F %T"),
                b,
                co,
                j,
                len(d),
                round((time.monotonic() - started) / count, 3),
                "s/scan",
                flush=True,
            )
        if os.getenv("XAI_TEST") and count == 2:
            return
    print("Finished", b, co, len(d), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
