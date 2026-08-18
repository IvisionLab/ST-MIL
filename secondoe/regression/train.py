"""Training loop for the gene regressor (one LOOCV fold)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from secondoe.config import (
    EARLY_STOPPING_PATIENCE,
    REGRESSION_CKPT_DIR,
    REGRESSION_EPOCHS,
    REGRESSION_LR,
    REGRESSION_WD,
)
from secondoe.regression.losses import RegressionLoss, pearson_correlation
from secondoe.regression.model import GeneRegressorMLP
from secondoe.seed import set_seed


def train_fold(
    fold_idx: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str = "cuda",
    ckpt_dir: Path = REGRESSION_CKPT_DIR,
    base_seed: int = 42,
) -> GeneRegressorMLP:
    """
    Train the regressor for one fold, keeping the checkpoint with the highest
    validation Pearson correlation. Returns the best model.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"fold_{fold_idx:04d}_best.pt"

    set_seed(base_seed + fold_idx)

    model = GeneRegressorMLP().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=REGRESSION_LR, weight_decay=REGRESSION_WD
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=REGRESSION_EPOCHS
    )
    criterion = RegressionLoss()

    best_pearson = -np.inf
    patience_count = 0

    for epoch in range(1, REGRESSION_EPOCHS + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        val_pearson = _val_epoch(model, val_loader, device)
        scheduler.step()

        if val_pearson > best_pearson:
            best_pearson = val_pearson
            patience_count = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_count += 1

        if epoch % 10 == 0 or patience_count == 0:
            print(
                f"  Fold {fold_idx:04d} | Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} | val_pearson={val_pearson:.4f} | "
                f"best={best_pearson:.4f}"
            )

        if patience_count >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def _train_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0

    for features, targets, _ in loader:
        features = features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        loss = criterion(model(features), targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(features)

    return total_loss / len(loader.dataset)


@torch.inference_mode()
def _val_epoch(model, loader, device) -> float:
    model.eval()
    preds, targets = [], []

    for features, target, _ in loader:
        preds.append(model(features.to(device)).cpu())
        targets.append(target)

    return pearson_correlation(torch.cat(preds), torch.cat(targets)).item()
