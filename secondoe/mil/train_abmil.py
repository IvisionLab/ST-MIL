"""Training loop for ABMIL (one LOOCV fold)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from secondoe.config import (
    ABMIL_EPOCHS,
    ABMIL_LR,
    ABMIL_WD,
    EARLY_STOPPING_PATIENCE,
)
from secondoe.mil.abmil import ABMIL, build_abmil
from secondoe.seed import set_seed


def train_abmil_fold(
    fold_idx: int,
    input_mode: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    ckpt_dir: Path,
    device: str = "cuda",
    base_seed: int = 42,
) -> ABMIL:
    """Train one fold, keeping the checkpoint with the lowest validation loss."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"fold_{fold_idx:04d}_best.pt"

    set_seed(base_seed + fold_idx)

    model = build_abmil(input_mode).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ABMIL_LR, weight_decay=ABMIL_WD
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=ABMIL_EPOCHS
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = np.inf
    patience_count = 0

    for epoch in range(1, ABMIL_EPOCHS + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = _val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_count += 1

        if epoch % 10 == 0 or patience_count == 0:
            print(
                f"  Fold {fold_idx:04d} | Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.3f} | best={best_val_loss:.4f}"
            )

        if patience_count >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def _train_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0

    for bags, labels, _ in loader:
        labels = labels.to(device)
        batch_loss = torch.tensor(0.0, device=device)

        for bag, label in zip(bags, labels):
            logits, _ = model(bag.to(device))
            batch_loss = batch_loss + criterion(
                logits.unsqueeze(0), label.unsqueeze(0)
            )

        batch_loss = batch_loss / len(bags)
        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

        total_loss += batch_loss.item() * len(bags)

    return total_loss / len(loader.dataset)


@torch.inference_mode()
def _val_epoch(model, loader, criterion, device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = total = 0

    for bags, labels, _ in loader:
        labels = labels.to(device)
        for bag, label in zip(bags, labels):
            logits, _ = model(bag.to(device))
            total_loss += criterion(logits.unsqueeze(0), label.unsqueeze(0)).item()
            correct += (logits.argmax() == label).item()
            total += 1

    return total_loss / total, correct / total
