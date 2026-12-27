"""Optuna nested participant-grouped optimization for the revised MRI tasks."""

from mxai.training.train_medicalnet import (
    read_index,
    partition,
    inner,
    labels,
    score,
    TASKS,
    METRICS,
    SCOPES,
)
from mxai.models.dense_optimized import classifier, OUT
from torch.nn import functional as F
import torch
import pandas as pd
import numpy as np
import optuna
import json
import time
from functools import lru_cache

ROOT = OUT / "dense_tuned"
TRIALS = 9


@lru_cache(maxsize=1)
def images(size):
    name = "dense_inputs" if size == 64 else str(size)
    return torch.from_numpy(np.load(OUT / f"{name}.npy", mmap_mode="c"))


def augment(x, level):
    if level == "none":
        return x
    # Limited rotation about the superior axis, translation and isotropic zoom.
    r = 0.05 if level == "mild" else 0.10
    a = (torch.rand(len(x), 5, device=x.device) * 2 - 1) * r
    theta = torch.eye(3, 4, device=x.device).repeat(len(x), 1, 1)
    theta[:, 0, 0] = theta[:, 1, 1] = a[:, 0].cos()
    theta[:, 0, 1] = -a[:, 0].sin()
    theta[:, 1, 0] = a[:, 0].sin()
    theta[:, :, :3] *= 1 + a[:, 1, None, None] * 0.5
    theta[:, :, 3] = a[:, 2:] * 0.4
    return F.grid_sample(
        x,
        F.affine_grid(theta, x.shape, align_corners=False),
        padding_mode="border",
        align_corners=False,
    )


class Fit:
    def __init__(self, tr, va, classes, p):
        assert set(tr.subject_id).isdisjoint(va.subject_id)
        torch.manual_seed(42)
        self.tr, self.va, self.classes, self.p = tr, va, classes, p
        self.model = classifier(p, len(classes)).to(
            device="cuda", memory_format=torch.channels_last_3d
        )
        args = dict(lr=p["lr"], weight_decay=p["decay"], fused=True)
        self.opt = (
            torch.optim.AdamW(self.model.parameters(), **args)
            if p["optimizer"] == "AdamW"
            else torch.optim.SGD(self.model.parameters(), momentum=0.9, nesterov=True, **args)
        )
        self.weight = labels(tr, classes).bincount().float().reciprocal().cuda()
        self.y = torch.full((len(images(p["resolution"])),), -1, dtype=torch.long)
        self.y[tr.index.values] = labels(tr, classes)
        self.y = self.y.cuda()

    def batch(self, idx):
        return images(self.p["resolution"])[idx].cuda().float()

    def epoch(self, epoch):
        torch.manual_seed(42 + epoch)
        self.model.train()
        ids = (
            self.tr.sample(frac=1, random_state=42 + epoch)
            .drop_duplicates("subject_id")
            .index.values
        )
        for idx in torch.from_numpy(ids).split(self.p["batch"]):
            x = augment(self.batch(idx), self.p["augmentation"])
            y = self.y[idx]
            self.opt.zero_grad(set_to_none=True)
            logits = self.model(x)
            kind = self.p["loss"]
            ce = F.cross_entropy(
                logits,
                y,
                weight=self.weight if kind == "weighted" else None,
                reduction="none" if kind == "focal" else "mean",
            )
            loss = (ce * (1 - ce.neg().exp()).square()).mean() if kind == "focal" else ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.opt.step()

    @torch.no_grad()
    def predict(self):
        self.model.eval()
        p = (
            torch.cat(
                [
                    self.model(self.batch(ix))
                    for ix in torch.from_numpy(self.va.index.values).split(16)
                ]
            )
            .softmax(1)
            .cpu()
            .numpy()
        )
        if not np.isfinite(p).all():
            raise FloatingPointError("Nonfinite DenseNet probabilities")
        return p, score(labels(self.va, self.classes), p)


def objective(trial, tr, classes, scope):
    cat = trial.suggest_categorical
    p = dict(
        resolution=cat("resolution", [64, 96, 128]),
        batch=cat("batch", [4, 8, 16]),
        lr=trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        decay=trial.suggest_float("decay", 1e-6, 1e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.1, 0.5),
        optimizer=cat("optimizer", ["AdamW", "SGD"]),
        loss=cat("loss", ["ce", "weighted", "focal"]),
        augmentation=cat("augmentation", ["none", "mild", "moderate"]),
        pool=cat("pool", ["global", "multiscale"]),
    )
    fits = [Fit(a, b, classes, p) for a, b in inner(tr, scope)]
    best = (-1, -1)
    print(scope, trial.number, p, flush=True)
    for epoch in range(1, 101):
        scores = []
        for fit in fits:
            fit.epoch(epoch)
            scores.append(fit.predict()[1])
        avg = pd.DataFrame(scores).mean()
        value = float(avg[METRICS[:3]].mean())
        rank = (value, float(avg.auroc))
        if rank > best:
            best = rank
            chosen = epoch
            trial.set_user_attr("epoch", epoch)
            trial.set_user_attr("auc", rank[1])
            trial.set_user_attr("folds", scores)
        print(scope, trial.number, epoch, round(value, 5), time.strftime("%T"), flush=True)
        trial.report(value, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
        if epoch - chosen >= 5:
            break
    return best[0]


def run(d, classes, scope, *, output=ROOT, trials=TRIALS):
    task = "_".join(classes)
    out = output / task
    out.mkdir(parents=True, exist_ok=True)
    tr, va = partition(d[d.Group.isin(classes)], scope)
    meta = out / f"{scope}.json"
    if meta.exists() and meta.with_suffix(".pt").exists():
        return json.loads(meta.read_text())
    study = optuna.create_study(
        study_name=f"{task}_{scope}",
        direction="maximize",
        storage=f"sqlite:///{output.resolve()}/study.sqlite",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=2),
    )
    for size, batch, loss, aug, opt, pool in [
        (64, 16, "weighted", "mild", "AdamW", "multiscale"),
        (96, 8, "ce", "none", "AdamW", "global"),
        (128, 4, "focal", "moderate", "SGD", "multiscale"),
    ]:
        study.enqueue_trial(
            dict(
                resolution=size,
                batch=batch,
                loss=loss,
                augmentation=aug,
                optimizer=opt,
                pool=pool,
                lr=0.001 if opt == "SGD" else 0.0001,
                decay=0.0001,
                dropout=0.2,
            ),
            skip_if_exists=True,
        )
    state = optuna.trial.TrialState
    for trial in study.get_trials(states=(state.RUNNING,)):
        study.tell(trial.number, state=state.FAIL)
        study.enqueue_trial(trial.params)
    done = len(study.get_trials(states=(state.COMPLETE, state.PRUNED)))
    study.optimize(
        lambda t: objective(t, tr, classes, scope),
        n_trials=max(0, trials - done),
        gc_after_trial=True,
    )
    study.trials_dataframe().to_csv(out / f"{scope}_search.csv", index=False)
    winner = max(
        study.get_trials(states=(state.COMPLETE,)), key=lambda t: (t.value, t.user_attrs["auc"])
    )
    epochs = winner.user_attrs["epoch"]
    fit = Fit(tr, va, classes, winner.params)
    for epoch in range(1, epochs + 1):
        fit.epoch(epoch)
    result = dict(
        task=task,
        scope=scope,
        trial=winner.number,
        epochs=epochs,
        inner_score=winner.value,
        inner_auc=winner.user_attrs["auc"],
        **winner.params,
    )
    if len(va):
        p, metrics = fit.predict()
        result.update(metrics)
        pred = va[["subject_id", "session", "Group", "fold"]].copy()
        pred["prediction"] = np.array(classes)[p.argmax(1)]
        for k, c in enumerate(classes):
            pred["p_" + c] = p[:, k]
        pred.to_csv(out / f"{scope}_predictions.csv", index=False)
    torch.save(
        dict(
            classes=list(classes),
            scope=scope,
            sessions=sorted(tr.session),
            params=winner.params,
            state=fit.model.cpu().state_dict(),
        ),
        out / f"{scope}.pt",
    )
    meta.write_text(json.dumps(result))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    d = read_index(OUT)
    rows = []
    for classes in TASKS:
        for scope in SCOPES:
            rows.append(run(d, classes, scope))
            frame = pd.DataFrame(rows)
            frame.to_csv(ROOT / "scores.csv", index=False)
            folds = frame[frame.scope.str.startswith("fold_")].groupby("task")
            folds[METRICS].mean().loc[folds.size() == 5].to_csv(ROOT / "means.csv")
