"""A non-finite classification state must not become the kept weights."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from src.circuits.circuit import CircuitGenome
from src.metrics.mean_class_accuracy import MeanClassAccuracy
from src.trainer.supervised_trainer import SupervisedTrainer
from tests.supervised_trainer_test_utils import (
    build_classification_genome,
    make_balanced_binary_dataloaders,
    snapshot_gate_parameters,
)


def _trainer() -> tuple[SupervisedTrainer, CircuitGenome]:
    """Builds a one-epoch trainer and a small classification genome.

    Returns:
        The trainer and the genome it will train.
    """

    genome, n_features = build_classification_genome(
        genome_number=1,
        target="pennylane",
        complexity="minimal",
        encoder_name="linear",
        decoder_name="linear",
        include_parametric=True,
        epochs=1,
    )
    train_loader, val_loader = make_balanced_binary_dataloaders(n_features=n_features)
    trainer = SupervisedTrainer(
        training_dataloader=train_loader,
        validation_dataloader=val_loader,
        training_loss_function=torch.nn.CrossEntropyLoss(),
        validation_loss_function=torch.nn.CrossEntropyLoss(),
        metrics={"mean_class_accuracy": MeanClassAccuracy(2)},
    )
    return trainer, genome


def _patch_metrics(
    monkeypatch: pytest.MonkeyPatch,
    *,
    later_loss: float,
    fill: float | None,
) -> None:
    """Patches metric collection so later epochs can report a chosen loss.

    Epoch 0 reports loss 1.0. Later calls report ``later_loss``. When ``fill``
    is set, those later calls also write that value into every trainable
    parameter.

    Args:
        monkeypatch: Pytest fixture that replaces ``get_metrics``.
        later_loss: Loss reported after epoch 0.
        fill: Value written into the parameters, or ``None`` to leave them.
    """

    def get_metrics(
        self: SupervisedTrainer,
        genome: CircuitGenome,
        dataloader: object,
        loss_function: object,
        optimizer: object | None = None,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        del self, dataloader, loss_function, optimizer
        if epoch not in (None, 0) and fill is not None:
            genome.initialize_model()
            for parameter in genome.parameters():
                parameter.data.fill_(fill)
        loss = 1.0 if epoch in (None, 0) else later_loss
        return {
            "loss": loss,
            "mean_class_accuracy": {"mean": 0.5},
            "epoch": epoch,
        }

    monkeypatch.setattr(SupervisedTrainer, "get_metrics", get_metrics)


@pytest.mark.parametrize("fill", [float("nan"), float("inf")])
def test_nonfinite_weights_do_not_replace_a_valid_best(
    monkeypatch: pytest.MonkeyPatch, fill: float
) -> None:
    """A lower loss does not keep NaN or infinite weights.

    Args:
        monkeypatch: Pytest fixture that replaces metric collection.
        fill: ``nan`` or ``inf``.
    """

    trainer, genome = _trainer()
    genome.initialize_model()
    inherited = snapshot_gate_parameters(genome)
    _patch_metrics(monkeypatch, later_loss=0.1, fill=fill)
    trainer.train(genome)

    assert genome.metadata["best_epoch"] == 0
    restored = snapshot_gate_parameters(genome)
    assert restored.keys() == inherited.keys()
    for innovation, parameters in inherited.items():
        for name, value in parameters.items():
            assert restored[innovation][name] == pytest.approx(value)
    assert all(math.isfinite(value) for value in genome.get_parameters_as_list())


@pytest.mark.parametrize("later_loss", [float("nan"), float("inf")])
def test_nonfinite_loss_does_not_replace_a_valid_best(
    monkeypatch: pytest.MonkeyPatch, later_loss: float
) -> None:
    """A non-finite loss does not become the kept epoch.

    Args:
        monkeypatch: Pytest fixture that replaces metric collection.
        later_loss: ``nan`` or ``inf``.
    """

    trainer, genome = _trainer()
    genome.initialize_model()
    inherited = snapshot_gate_parameters(genome)
    _patch_metrics(monkeypatch, later_loss=later_loss, fill=None)
    trainer.train(genome)

    assert genome.metadata["best_epoch"] == 0
    restored = snapshot_gate_parameters(genome)
    assert restored.keys() == inherited.keys()
    for innovation, parameters in inherited.items():
        for name, value in parameters.items():
            assert restored[innovation][name] == pytest.approx(value)


def test_finite_improved_loss_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finite lower loss becomes the restored weights.

    Args:
        monkeypatch: Pytest fixture that replaces metric collection.
    """

    trainer, genome = _trainer()
    _patch_metrics(monkeypatch, later_loss=0.1, fill=0.7)
    trainer.train(genome)

    assert genome.metadata["best_epoch"] == 1
    assert genome.metadata["best_validation_metrics"]["loss"] == pytest.approx(0.1)
    assert all(math.isfinite(value) for value in genome.get_parameters_as_list())
