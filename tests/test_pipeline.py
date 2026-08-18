"""End-to-end smoke tests over a synthetic cohort (no KPMP data required)."""
from __future__ import annotations

import importlib

import pytest
import torch
from torch.utils.data import DataLoader


@pytest.fixture(scope="module")
def prepared(cohort):
    """Folds, scalers and a single-fold regressor trained for a few epochs."""
    from secondoe import config
    from secondoe.data import (
        compute_and_save_scaler,
        filter_slides_with_labels,
        gene_columns,
        generate_loocv_folds,
        load_slide_labels,
        load_spot_table,
    )

    slide_labels = load_slide_labels()
    spot_df = filter_slides_with_labels(
        load_spot_table(verbose=False), slide_labels, verbose=False
    )

    folds = generate_loocv_folds(slide_labels, folds_dir=config.FOLDS_DIR)
    for fold in folds:
        compute_and_save_scaler(
            spot_df,
            fold.train_slides,
            fold.fold_idx,
            gene_columns(),
            scaler_dir=config.SCALER_DIR,
        )
    return {"labels": slide_labels, "spots": spot_df, "folds": folds}


def test_folds_cover_every_slide_exactly_once(prepared):
    folds = prepared["folds"]
    assert len(folds) == len(prepared["labels"])
    assert {fold.test_slide for fold in folds} == set(prepared["labels"])


def test_splits_are_disjoint_and_stratified(prepared):
    for fold in prepared["folds"]:
        splits = [set(fold.train_slides), set(fold.val_slides), {fold.test_slide}]
        assert not splits[0] & splits[1]
        assert fold.test_slide not in splits[0] | splits[1]
        assert len(fold.train_slides) + len(fold.val_slides) == len(
            prepared["labels"]
        ) - 1
        # both classes are represented in the validation split
        assert len({fold.label_map[s] for s in fold.val_slides}) == 2


def test_scaler_uses_training_slides_only(prepared):
    """The held-out slide must not influence the standardisation statistics."""
    from secondoe.data import compute_and_save_scaler, gene_columns

    fold = prepared["folds"][0]
    spot_df = prepared["spots"]
    column = gene_columns()[0]

    scaler = compute_and_save_scaler(
        spot_df, fold.train_slides, fold.fold_idx, gene_columns()
    )
    train_only = spot_df[spot_df["slide_id"].isin(fold.train_slides)][column]

    assert scaler[column]["mean"] == pytest.approx(float(train_only.mean()))
    assert scaler[column]["std"] == pytest.approx(float(train_only.std()))


def test_regression_loss_rewards_correlation():
    from secondoe.regression import RegressionLoss

    target = torch.randn(64, 20)
    perfect = RegressionLoss()(target.clone(), target)
    wrong = RegressionLoss()(-target, target)

    assert perfect.item() < wrong.item()
    assert perfect.item() == pytest.approx(0.0, abs=1e-5)


def _train_one_fold_regressor(config, prepared, epochs: int = 3):
    from secondoe.data import apply_scaler, load_scaler
    from secondoe.regression import SpotRegressionDataset, train
    from secondoe.regression.inference import write_fold_vectors

    fold = prepared["folds"][0]
    scaled = apply_scaler(prepared["spots"], load_scaler(fold.fold_idx))

    def loader(slide_ids, shuffle):
        dataset = SpotRegressionDataset(slide_ids, scaled)
        return DataLoader(dataset, batch_size=128, shuffle=shuffle)

    train.REGRESSION_EPOCHS = epochs   # keep the test fast
    model = train.train_fold(
        fold.fold_idx,
        loader(fold.train_slides, True),
        loader(fold.val_slides, False),
        device="cpu",
        ckpt_dir=config.REGRESSION_CKPT_DIR,
    )
    write_fold_vectors(
        model,
        sorted(prepared["labels"]),
        config.GENE_VECTORS_DIR / f"fold_{fold.fold_idx:04d}.h5",
        fold.fold_idx,
        device="cpu",
    )
    return fold, model


def test_regressor_produces_one_marker_vector_per_patch(cohort, prepared):
    from secondoe import config
    from secondoe.config import NUM_GENES
    from secondoe.mil import WSIGeneDataset

    fold, _ = _train_one_fold_regressor(config, prepared)

    dataset = WSIGeneDataset(
        [fold.test_slide], prepared["labels"], fold.fold_idx, config.GENE_VECTORS_DIR
    )
    bag, label, slide_id = dataset[0]

    assert slide_id == fold.test_slide
    assert bag.shape[1] == NUM_GENES
    assert bag.shape[0] == 40          # every patch, quality control not applied
    assert label == prepared["labels"][fold.test_slide]


def test_gene_subset_selects_marker_channels(cohort, prepared):
    from secondoe import config
    from secondoe.config import ATN_GENES
    from secondoe.mil import WSIGeneDataset

    fold, _ = _train_one_fold_regressor(config, prepared)
    full = WSIGeneDataset(
        [fold.test_slide], prepared["labels"], fold.fold_idx, config.GENE_VECTORS_DIR
    )[0][0]
    subset = WSIGeneDataset(
        [fold.test_slide],
        prepared["labels"],
        fold.fold_idx,
        config.GENE_VECTORS_DIR,
        gene_subset=ATN_GENES,
    )[0][0]

    assert subset.shape[1] == len(ATN_GENES)
    assert torch.allclose(subset, full[:, : len(ATN_GENES)])


@pytest.mark.parametrize("input_mode", ["genes", "visual"])
def test_abmil_trains_and_predicts(cohort, prepared, input_mode):
    from secondoe import config
    from secondoe.mil import (
        build_mil_datasets,
        collate_bags,
        evaluate_abmil_fold,
        train_abmil,
    )

    fold, _ = _train_one_fold_regressor(config, prepared)
    train_ds, val_ds, test_ds = build_mil_datasets(
        fold, prepared["labels"], input_mode
    )

    def loader(dataset, shuffle):
        return DataLoader(
            dataset, batch_size=1, shuffle=shuffle, collate_fn=collate_bags
        )

    train_abmil.ABMIL_EPOCHS = 3       # keep the test fast
    model = train_abmil.train_abmil_fold(
        fold.fold_idx,
        input_mode,
        loader(train_ds, True),
        loader(val_ds, False),
        ckpt_dir=config.CHECKPOINT_DIR / "test" / input_mode,
        device="cpu",
    )
    result = evaluate_abmil_fold(model, loader(test_ds, False), device="cpu")

    assert result["wsi_ids"] == [fold.test_slide]
    assert result["preds"][0] in (0, 1)
    assert 0.0 <= result["probs"][0] <= 1.0


def test_loocv_aggregation_matches_manual_metrics():
    from secondoe.mil import aggregate_loocv_results

    fold_results = [
        {"preds": [p], "probs": [q], "labels": [y], "wsi_ids": [f"S{i}"]}
        for i, (p, q, y) in enumerate(
            [(0, 0.1, 0), (1, 0.9, 1), (1, 0.6, 0), (1, 0.8, 1)]
        )
    ]
    metrics, preds, probs, labels = aggregate_loocv_results(fold_results)

    assert preds == [0, 1, 1, 1]
    assert labels == [0, 1, 0, 1]
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["auroc"] == pytest.approx(1.0)


def test_clam_requires_the_official_repository(cohort):
    """Without a CLAM clone the failure must be explicit and actionable."""
    from secondoe import clam

    pytest.importorskip("torch")
    try:
        clam.load_clam_models()
    except RuntimeError as error:
        assert "mahmoodlab/CLAM" in str(error)
    except ImportError:
        pytest.skip("CLAM present but smooth-topk is not installed")
