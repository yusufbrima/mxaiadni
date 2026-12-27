"""Supplementary A4 study on the same development folds and trial settings."""

import os
import torch
import pandas as pd
from torch import nn
import mxai.fusion.fusion_search as search


class CrossAttention(search.Joint):
    def __init__(self, n, cfg):
        super().__init__(n, cfg)
        del self.attn
        dim = cfg["width"] // 4
        self.read_clinical = nn.MultiheadAttention(dim, cfg["heads"], batch_first=True)
        self.read_mri = nn.MultiheadAttention(dim, cfg["heads"], batch_first=True)

    def forward(self, v, c, vc, cc, missing=(0.0, 0.0), condition="both"):
        if condition != "both" or any(missing):
            raise ValueError("A4 is a complete-pair development comparison")
        # Four learned latent tokens per branch avoid single-key softmax.
        x = self.v(nn.functional.layer_norm(v, (128,))).reshape(len(v), 4, -1)
        y = self.c(nn.functional.layer_norm(c, (64,))).reshape(len(c), 4, -1)
        a = self.read_clinical(x, y, y, need_weights=False)[0]
        b = self.read_mri(y, x, x, need_weights=False)[0]
        return self.head(
            torch.cat([(x + a).flatten(1), (y + b).flatten(1), v.new_ones(len(v), 2)], 1)
        )


def main():
    torch.set_num_threads(1)
    os.umask(0o077)
    rows = []
    for classes in search.TASKS:
        task = "_".join(classes)
        folder = search.OUT / task
        trials = pd.read_csv(folder / "search.csv")
        folds = [search.data(task, f"fold_{i}") for i in range(5)]
        for _, r in trials[trials.params_kind.eq("attention")].iterrows():
            cfg = {k[7:]: v for k, v in r.items() if k.startswith("params_")}
            scores = []
            for f, b in enumerate(folds):
                net = search.train(b, cfg, model_factory=CrossAttention)
                metrics = search.evaluate(net, b)
                scores.append(metrics["auroc"])
                rows.append(dict(task=task, trial=r.number, fold=f, **metrics))
            print(task, r.number, sum(scores) / 5, flush=True)
        pd.DataFrame(rows).to_csv(search.OUT / "cross_attention_folds.csv", index=False)
    summary = []
    for task, g in pd.DataFrame(rows).groupby("task"):
        old = pd.read_csv(search.OUT / task / "search.csv")
        for k, sub in old.groupby("params_kind"):
            summary.append(
                dict(task=task, architecture=k, trials=len(sub), best_cv_auc=sub.value.max())
            )
        means = g.groupby("trial").auroc.mean()
        summary.append(
            dict(
                task=task,
                architecture="bidirectional_cross_attention",
                trials=len(means),
                best_cv_auc=means.max(),
            )
        )
    pd.DataFrame(summary).to_csv(search.OUT / "architecture_comparison.csv", index=False)


if __name__ == "__main__":
    main()
