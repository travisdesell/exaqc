from __future__ import annotations

import os
import platform
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from typing import Any

from src.circuits.circuit import CircuitGenome
from src.evolution.checkpoint_snapshots import (
    OPTIMIZER_STATE_KEY,
    attach_checkpoint_sidecars,
    copy_sidecars,
    stamp_child_scores,
)
from src.evolution.learning_inheritance import (
    BALDWINIAN,
    DARWINIAN,
    LAMARCKIAN,
    TRAINING_BUDGET_KEYS,
    clone_complete_genome,
    learned_checkpoint_dict,
    require_inheritance_mode,
    transfer_evaluation_results,
)
from src.evolution.optimizer_inheritance import serialize_optimizer_checkpoint


class Objective(ABC):

    @abstractmethod
    def __call__(self, genome: CircuitGenome):
        """
        Uses this objective function to evaluatate the provided genome. When completed this method
        should set the `fitness` attribute of the genome to a dictionary with key value pairs
        where the key is the name of the loss, and the value is the loss value.  This allows genomes
        to have multiple loss functions for multiple objectives.
        """
        pass


def _run_objective(
    objective: Objective | Callable[[CircuitGenome], None],
    genome: CircuitGenome,
    rank: int,
) -> None:
    """Runs ``objective`` on ``genome`` and stamps timing and placement.

    Args:
        objective: The objective that trains and evaluates the genome.
        genome: The genome passed to ``objective``.
        rank: The MPI rank evaluating it (0 for a serial run).

    Returns:
        None. The objective sets fitness; this adds ``evaluation_started_at``,
        ``evaluation_finished_at`` and ``evaluation_seconds`` to ``timing``, and
        sets ``evaluated_by``.
    """

    started_at = time.time()
    started = time.perf_counter()
    objective(genome)
    seconds = time.perf_counter() - started

    # written after the objective runs, so an objective that replaces the
    # metadata cannot lose them
    timing = genome.metadata.setdefault("timing", {})
    timing["evaluation_started_at"] = started_at
    timing["evaluation_finished_at"] = time.time()
    timing["evaluation_seconds"] = seconds
    genome.metadata["evaluated_by"] = {
        "rank": int(rank),
        "host": platform.node(),
        "pid": os.getpid(),
    }


def _suspend_training_budget(genome: CircuitGenome) -> Callable[[], None]:
    """Forces a genome's training budget to zero for one evaluation.

    Trainers already stop after the pre-training evaluation when ``episodes``
    or ``epochs`` is 0. Setting those keys here is how Darwinian evaluation
    skips the inner loop without a trainer having to know the inheritance mode.
    The returned callable puts the genome's hyperparameters back, including
    removing a key this added, so a child is not born with a zero budget.

    Args:
        genome: The genome about to be evaluated.

    Returns:
        A callable that restores ``genome.hyperparameters``. It returns None.
    """

    original = getattr(genome, "hyperparameters", None)
    if not isinstance(original, dict):
        genome.hyperparameters = {key: 0 for key in TRAINING_BUDGET_KEYS}

        def restore_replaced() -> None:
            """Puts back the hyperparameters object this call replaced."""

            genome.hyperparameters = original

        return restore_replaced

    saved = {key: original[key] for key in TRAINING_BUDGET_KEYS if key in original}
    missing = [key for key in TRAINING_BUDGET_KEYS if key not in original]
    for key in TRAINING_BUDGET_KEYS:
        original[key] = 0

    def restore() -> None:
        """Restores the training-budget keys this call overwrote."""

        for key, value in saved.items():
            original[key] = value
        for key in missing:
            original.pop(key, None)

    return restore


def evaluate_genome(
    objective: Objective | Callable[[CircuitGenome], None],
    genome: CircuitGenome,
    rank: int = 0,
    inheritance_mode: str = LAMARCKIAN,
) -> dict[str, Any] | None:
    """Evaluates a genome and records how long it took and where it ran.

    This is the one place a search evaluates genomes -- the serial run and every
    MPI worker call it -- so every task records the same timing and placement
    without its objective or trainer having to. Timestamps are wall-clock seconds
    on the evaluating host, so they compare reliably only with other timestamps
    from the same host; ``evaluation_seconds`` is measured with a monotonic clock
    and is reliable everywhere.

    ``lamarckian`` (the default) trains ``genome`` itself. ``baldwinian`` trains
    an independent clone, copies the learned fitness and evaluation records onto
    ``genome``, and leaves ``genome``'s parameters at their birth values.
    ``darwinian`` does not train: the trainers' episode or epoch budget is forced
    to zero for this call and then restored, so fitness is the birth-weight
    evaluation and the archived hyperparameters stay the run's budget.

    Args:
        objective: The objective that trains and evaluates the genome.
        genome: The genome to evaluate. Under Baldwinian and Darwinian mode this
            object keeps its birth parameters.
        rank: The MPI rank evaluating it (0 for a serial run).
        inheritance_mode: ``lamarckian``, ``baldwinian`` or ``darwinian``.

    Returns:
        ``None`` for Lamarckian and Darwinian evaluation. For Baldwinian
        evaluation, the serialized trained phenotype (a learned checkpoint).
        Either way the objective's fitness ends up on ``genome``,
        ``metadata["inheritance_mode"]`` names the mode, and ``timing`` /
        ``evaluated_by`` are recorded on ``genome``.

    Raises:
        ValueError: If ``inheritance_mode`` is not a known mode.
    """

    require_inheritance_mode(inheritance_mode)
    if inheritance_mode == BALDWINIAN:
        phenotype = clone_complete_genome(genome)
        _run_objective(objective, phenotype, rank)
        transfer_evaluation_results(phenotype, genome)
        _store_evaluation_sidecars(phenotype)
        copy_sidecars(phenotype, genome)
        stamp_child_scores(genome)
        return learned_checkpoint_dict(phenotype)

    if inheritance_mode == DARWINIAN:
        restore = _suspend_training_budget(genome)
        try:
            _run_objective(objective, genome, rank)
        finally:
            restore()
        genome.metadata["inheritance_mode"] = DARWINIAN
        _store_evaluation_sidecars(genome)
        stamp_child_scores(genome)
        return None

    _run_objective(objective, genome, rank)
    genome.metadata["inheritance_mode"] = LAMARCKIAN
    _store_evaluation_sidecars(genome)
    stamp_child_scores(genome)
    return None


def _store_evaluation_sidecars(genome: CircuitGenome) -> None:
    """Serializes RL checkpoint snapshots and optional Adam state onto ``genome``.

    Args:
        genome: The genome the trainer updated.

    Returns:
        None. Sets ``genome.sidecars`` when the trainer recorded snapshots.
    """

    attach_checkpoint_sidecars(genome)
    optimizer_state = getattr(genome, "optimizer_checkpoint", None)
    if isinstance(optimizer_state, dict):
        genome.sidecars[OPTIMIZER_STATE_KEY] = serialize_optimizer_checkpoint(
            genome, optimizer_state
        )
