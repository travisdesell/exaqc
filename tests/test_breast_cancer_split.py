"""Breast cancer uses a reserved stratified 70/15/15 split."""

from __future__ import annotations

import math

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.datasets.classification_loaders import (
    BREAST_CANCER_TEST_FRACTION,
    BREAST_CANCER_TRAIN_FRACTION,
    BREAST_CANCER_VALIDATION_FRACTION,
    breast_cancer_split_indices,
    get_uci_dataloaders,
    get_uci_dataset,
    get_uci_test_dataloader,
)


def test_breast_cancer_split_is_stratified_and_complete() -> None:
    """Train, validation, and test rows partition the table by class."""

    _features, labels = get_uci_dataset("breast_cancer")
    train_indices, validation_indices, test_indices = breast_cancer_split_indices(0)
    n_samples = len(labels)

    combined = np.concatenate([train_indices, validation_indices, test_indices])
    assert len(combined) == n_samples
    assert len(np.unique(combined)) == n_samples
    assert abs(len(train_indices) / n_samples - BREAST_CANCER_TRAIN_FRACTION) < 0.02
    assert (
        abs(len(validation_indices) / n_samples - BREAST_CANCER_VALIDATION_FRACTION)
        < 0.02
    )
    assert abs(len(test_indices) / n_samples - BREAST_CANCER_TEST_FRACTION) < 0.02
    assert 80 <= len(test_indices) <= 90

    for split in (train_indices, validation_indices, test_indices):
        assert set(labels[split]) == set(labels)


def test_breast_cancer_minmax_is_fit_on_training_rows() -> None:
    """Validation and test features use the training min and max."""

    features, _labels = get_uci_dataset("breast_cancer")
    train_indices, validation_indices, test_indices = breast_cancer_split_indices(0)
    scaler = MinMaxScaler()
    scaler.fit(features[train_indices])

    training_loader, validation_loader = get_uci_dataloaders(
        "breast_cancer", normalize="minmax", batch_size=8, seed=0
    )
    test_loader = get_uci_test_dataloader(
        "breast_cancer", normalize="minmax", batch_size=8, seed=0
    )

    expected_train = scaler.transform(features[train_indices]) * math.pi
    expected_validation = scaler.transform(features[validation_indices]) * math.pi
    expected_test = scaler.transform(features[test_indices]) * math.pi

    np.testing.assert_allclose(
        training_loader.dataset.x.numpy(), expected_train.astype(np.float32), rtol=1e-5
    )
    np.testing.assert_allclose(
        validation_loader.dataset.x.numpy(),
        expected_validation.astype(np.float32),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        test_loader.dataset.x.numpy(), expected_test.astype(np.float32), rtol=1e-5
    )

    leaked = MinMaxScaler().fit_transform(features) * math.pi
    assert not np.allclose(
        training_loader.dataset.x.numpy(),
        leaked[train_indices].astype(np.float32),
    )


def test_breast_cancer_search_loaders_omit_test_rows() -> None:
    """The search loaders hold only the training and validation rows."""

    train_indices, validation_indices, test_indices = breast_cancer_split_indices(0)
    training_loader, validation_loader = get_uci_dataloaders(
        "breast_cancer", batch_size=4, seed=0
    )
    test_loader = get_uci_test_dataloader("breast_cancer", batch_size=4, seed=0)

    assert len(training_loader.dataset) == len(train_indices)
    assert len(validation_loader.dataset) == len(validation_indices)
    assert len(test_loader.dataset) == len(test_indices)


def test_iris_split_is_unchanged() -> None:
    """Other tabular datasets keep the previous 80/20 split."""

    features, _labels = get_uci_dataset("iris")
    training_loader, validation_loader = get_uci_dataloaders(
        "iris", batch_size=4, seed=0
    )
    assert len(training_loader.dataset) + len(validation_loader.dataset) == len(
        features
    )
    assert len(training_loader.dataset) == int(0.8 * len(features))
