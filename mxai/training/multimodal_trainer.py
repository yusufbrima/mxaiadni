from mxai.evaluation.evaluation import evaluate_scans
from copy import deepcopy
import time
from pathlib import Path
import numpy as np
import pandas as pd
from mxai.util import compute_class_weights_effective_num
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score,
)
import monai.transforms as mt
from tqdm import tqdm
import argparse
from mxai.data.adni_data import ADNIMultiDataset
from mxai.models.model import MultimodalADNI
from mxai.util import preprocess_adni, create_or_load_splits
from mxai.config import RESULTS_DIR, EXPERIMENTS

# =============================================================================
# Device
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, optimizer=None, desc="train", criterion=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    total_loss, preds, labels = 0, [], []

    pbar = tqdm(loader, desc=desc, leave=False)
    for img, tab, y in pbar:
        img, tab, y = img.to(DEVICE), tab.to(DEVICE), y.to(DEVICE)

        logits = model(img, tab)

        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits during {desc}")

        loss = loss_fn(logits, y)

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader.dataset), preds, labels


@torch.no_grad()
def evaluate(model, loader, desc="val"):
    loss, preds, labels = run_epoch(model, loader, optimizer=None, desc=desc)
    labels = np.array(labels)
    preds = np.array(preds)
    f1_micro = f1_score(labels, preds, average="micro")
    return loss, f1_micro, labels, preds


# =============================================================================
# Checkpointing
# =============================================================================
def save_checkpoint(path, epoch, model, optimizer, best_metric, best_state, best_epoch):
    """Save everything needed to exactly resume training later."""
    torch.save(
        {
            "epoch": epoch,  # last epoch completed
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_epoch": best_epoch,
            "best_metric": best_metric,  # best val F1 (micro) seen so far
            "best_state_dict": best_state,  # weights corresponding to best_metric
        },
        path,
    )


def load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


# =============================================================================
# Training
# =============================================================================
def train(
    model, train_loader, val_loader, epochs=20, lr=1e-4, checkpoint_path=None, criterion=None
):
    model.to(DEVICE)
    # opt = torch.optim.Adam(model.parameters(), lr=lr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_metric = -float("inf")
    best_epoch = None
    best_state = None

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = load_checkpoint(checkpoint_path, model, opt, DEVICE)
        start_epoch = ckpt["epoch"] + 1
        best_epoch = ckpt["best_epoch"]
        best_metric = ckpt["best_metric"]
        best_state = ckpt["best_state_dict"]
    else:
        print("No checkpoint found. Starting training from scratch.")
        start_epoch = 1

    epoch_bar = tqdm(range(start_epoch, epochs + 1), desc="epochs")
    for ep in epoch_bar:
        t0 = time.time()

        train_loss, _, _ = run_epoch(
            model, train_loader, opt, desc=f"train ep{ep}", criterion=criterion
        )
        val_loss, val_f1_micro, _, _ = evaluate(model, val_loader, desc=f"val ep{ep}")

        if not np.isfinite(val_f1_micro):
            raise ValueError("Nonfinite validation score")
        if val_f1_micro > best_metric:
            best_epoch = ep
            best_metric = float(val_f1_micro)
            best_state = deepcopy(model.state_dict())

        epoch_bar.set_postfix(train_loss=f"{train_loss:.4f}", val_f1=f"{val_f1_micro:.4f}")
        tqdm.write(
            f"Epoch {ep}: train_loss={train_loss:.4f}, val_f1_micro={val_f1_micro:.4f}, time={time.time() - t0:.1f}s"
        )

        if checkpoint_path is not None:
            save_checkpoint(checkpoint_path, ep, model, opt, best_metric, best_state, best_epoch)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def test_evaluation(model, test_loader, class_names, test_df, fusion_methods, suffix):
    model.eval()

    all_labels, all_preds, all_probs = [], [], []

    for img, tab, y in tqdm(test_loader, desc="Evaluating on Test Set"):
        img, tab, y = img.to(DEVICE), tab.to(DEVICE), y.to(DEVICE)

        logits = model(img, tab)

        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite evaluation logits")

        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_labels.extend(y.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    return evaluate_scans(
        test_df,
        "PTID",
        class_names,
        all_labels,
        all_preds,
        all_probs,
        f"Multimodal_{fusion_methods}",
        RESULTS_DIR / "revision" / f"multimodal_test_results_{fusion_methods}{suffix}.csv",
    )


def main():
    parser = argparse.ArgumentParser(description="Train ADNI multimodal classifier")

    parser.add_argument(
        "--experiment",
        "-e",
        type=int,
        default=0,
        choices=EXPERIMENTS.keys(),
        help="""
    0 = CN/MCI/AD (default)
    1 = CN vs AD
    2 = CN vs MCI
    3 = MCI vs AD
    """,
    )

    parser.add_argument("--fusion", choices=["concat", "cross_attn"], default="concat")
    args = parser.parse_args()
    fusion_methods = args.fusion

    selected_classes = EXPERIMENTS[args.experiment]

    print(f"Running experiment {args.experiment}")
    print(f"Selected classes: {selected_classes or 'All classes'}")

    df_processed = pd.read_csv(Path(RESULTS_DIR, "ADNI_Combined_Multimodal_FINAL.csv"))
    train_df, val_df, test_df, suffix = create_or_load_splits(
        df_processed,
        RESULTS_DIR,
        selected_classes=selected_classes,
    )

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    CLASSES = train_df["Group"].unique().tolist()

    if suffix != "":
        suffix = f"_{suffix}"

    data = preprocess_adni(train_df, val_df, test_df, keep_paths=True)
    classes = data["label_encoder"].classes_

    batch_size = 16

    # --- TRAINING TRANSFORMS (Purely Geometric & Safe for Z-Score) ---
    train_transform = mt.Compose(
        [
            # Combats orientation and viewpoint memorization
            mt.RandFlip(prob=0.5, spatial_axis=0),  # Left/Right flip
            mt.RandFlip(prob=0.5, spatial_axis=1),  # Anterior/Posterior flip
            # Combats positioning and size memorization
            mt.RandAffine(
                prob=0.5,
                rotate_range=(0.26, 0.26, 0.26),  # Up to ~15 degrees
                scale_range=(0.1, 0.1, 0.1),  # Scale change +/- 10%
                mode="bilinear",
            ),
            # Combats brain shape memorization via local warping
            # mt.Rand3DElastic(
            #     prob=0.2,
            #     sigma_range=(5, 7),
            #     magnitude_range=(50, 150),
            #     mode="bilinear"
            # )
        ]
    )

    # --- VALIDATION TRANSFORMS ---
    val_transform = None

    train_dataset = ADNIMultiDataset(
        dataframe=train_df,
        tabular_features=data["X_train"],
        classes=classes,
        paths=data["train_paths"],
        transform=train_transform,
    )
    val_dataset = ADNIMultiDataset(
        dataframe=val_df,
        tabular_features=data["X_val"],
        classes=classes,
        paths=data["val_paths"],
        transform=val_transform,
    )
    test_dataset = ADNIMultiDataset(
        dataframe=test_df,
        tabular_features=data["X_test"],
        classes=classes,
        paths=data["test_paths"],
        transform=val_transform,
    )

    # train_ds = ADNIMultiDataset(
    #     train_df, train_tabular, CLASSES, data["train_paths"],
    #     transform=get_train_transforms(),
    # )
    # val_ds = ADNIMultiDataset(
    #     val_df, val_tabular, CLASSES, data["val_paths"],
    #     transform=None,
    # )
    # test_ds = ADNIMultiDataset(
    #     test_df, test_tabular, CLASSES, data["test_paths"],
    #     transform=None,
    # )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=2,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, pin_memory=True, num_workers=2, persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, pin_memory=True, num_workers=2, persistent_workers=True
    )

    n_features = data["X_train"].shape[1]
    # tab_embed_dim = data["X_test"].shape[-1]
    img_embed_dim = 128
    tab_embed_dim = 64
    fusion_dropout = 0.2

    model = MultimodalADNI(
        n_tabular_features=n_features,
        fusion=f"{fusion_methods}",
        num_classes=len(CLASSES),
        img_embed_dim=img_embed_dim,
        tab_embed_dim=tab_embed_dim,
        fusion_dropout=fusion_dropout,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # ── Loss — weighted for class imbalance ───────────────────────────────────
    weights = compute_class_weights_effective_num(train_df["Group"], beta=0.99)
    class_weights = torch.tensor([weights[c] for c in classes], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ── Checkpoint / resume config ─────────────────────────────────────────────
    CHECKPOINT_PATH = Path(RESULTS_DIR, "revision", f"checkpoint_{fusion_methods}{suffix}.pt")
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    model = train(
        model,
        train_loader,
        val_loader,
        epochs=30,
        checkpoint_path=CHECKPOINT_PATH,
        criterion=criterion,
    )

    # # ================= FINAL TEST =================
    test_evaluation(model, test_loader, classes, test_df, fusion_methods, suffix)


if __name__ == "__main__":
    main()
