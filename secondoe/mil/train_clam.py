"""
Training loop for CLAM-SB / CLAM-MB (one LOOCV fold).

The model architecture is the official implementation of Lu et al. (2021),
imported from a local clone of mahmoodlab/CLAM. Only the LOOCV loop, the early
stopping rule and the instance-space definition are ours.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from secondoe.clam import load_clam_models, load_instance_loss
from secondoe.config import (
    CLAM_EPOCHS,
    CLAM_LR,
    CLAM_WD,
    EARLY_STOPPING_PATIENCE,
    FEATURE_DIM,
    INSTANCE_LOSS_WEIGHT,
    K_SAMPLE,
    NUM_GENES,
)
from secondoe.seed import set_seed

# Instance dimensionality per input mode — the only difference between the
# 2ndOE and the morphology-only configurations.
EMBED_DIMS = {"genes": NUM_GENES, "visual": FEATURE_DIM}


def build_clam(
    variant: Literal["sb", "mb"],
    input_mode: str,
    embed_dim: Optional[int] = None,
):
    """Instantiate official CLAM-SB or CLAM-MB with the SmoothTop1SVM loss."""
    clam_sb, clam_mb = load_clam_models()
    smooth_top1_svm = load_instance_loss()

    instance_loss_fn = smooth_top1_svm(n_classes=2)
    if torch.cuda.is_available():
        instance_loss_fn = instance_loss_fn.cuda()

    if embed_dim is None:
        if input_mode not in EMBED_DIMS:
            raise ValueError(f"Unknown input mode: {input_mode!r}")
        embed_dim = EMBED_DIMS[input_mode]

    kwargs = dict(
        gate=True,
        size_arg="small",
        # Must be a float: nn.Dropout(p=True) would zero every activation.
        dropout=0.25,
        k_sample=K_SAMPLE,
        n_classes=2,
        instance_loss_fn=instance_loss_fn,
        embed_dim=embed_dim,
    )
    return clam_sb(**kwargs) if variant == "sb" else clam_mb(**kwargs)


def forward_clam(
    model,
    bag: torch.Tensor,
    label: torch.Tensor,
    instance_eval: bool,
    device: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    One bag through CLAM.

    Official CLAM returns ``logits, Y_prob, Y_hat, A, instance_dict``; the
    instance dictionary carries ``instance_loss`` only when ``instance_eval``.
    """
    logits, _, _, _, instance_dict = model(
        bag.to(device), label=label.unsqueeze(0), instance_eval=instance_eval
    )
    instance_loss = instance_dict.get("instance_loss") if instance_eval else None
    return logits.squeeze(0), instance_loss


def train_clam_fold(
    fold_idx: int,
    variant: Literal["sb", "mb"],
    input_mode: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    ckpt_dir: Path,
    device: str = "cuda",
    base_seed: int = 42,
    embed_dim: Optional[int] = None,
):
    """
    Train one fold, keeping the checkpoint with the lowest validation loss.

    ``embed_dim`` overrides the instance dimensionality implied by
    ``input_mode``; the panel ablation uses it to train on a subset of markers.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"fold_{fold_idx:04d}_best.pt"

    set_seed(base_seed + fold_idx)

    model = build_clam(variant, input_mode, embed_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CLAM_LR, weight_decay=CLAM_WD
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CLAM_EPOCHS
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = np.inf
    patience_count = 0

    for epoch in range(1, CLAM_EPOCHS + 1):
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
            logits, instance_loss = forward_clam(
                model, bag, label, instance_eval=True, device=device
            )
            loss = criterion(logits.unsqueeze(0), label.unsqueeze(0))
            if instance_loss is not None:
                loss = loss + INSTANCE_LOSS_WEIGHT * instance_loss
            batch_loss = batch_loss + loss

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
            logits, _ = forward_clam(
                model, bag, label, instance_eval=False, device=device
            )
            total_loss += criterion(logits.unsqueeze(0), label.unsqueeze(0)).item()
            correct += (logits.argmax() == label).item()
            total += 1

    return total_loss / total, correct / total
