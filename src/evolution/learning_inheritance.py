"""Baldwinian versus Lamarckian inheritance of trained parameters.

Lamarckian evaluation trains the genome the search will keep, so offspring copy
learned weights. Baldwinian evaluation trains an independent copy, copies the
learned fitness and evaluation records back, and leaves the original at the
parameters it had when it was generated (its birth parameters). The trained copy
is returned as a checkpoint and is not part of the heritable genome.

Speciation distance reads whatever parameters the population retained, so
Lamarckian assignment sees learned weights and Baldwinian assignment sees birth
weights. That convention is :data:`SPECIES_DISTANCE_CONVENTION`.
"""

from __future__ import annotations

import copy
from typing import Any

from src.circuits.circuit import CircuitGenome

#: Offspring inherit the weights training wrote onto the genome.
LAMARCKIAN: str = "lamarckian"
#: Offspring inherit the weights the genome had before training.
BALDWINIAN: str = "baldwinian"
#: Accepted values of ``--inheritance_mode``.
INHERITANCE_MODES: tuple[str, ...] = (LAMARCKIAN, BALDWINIAN)

#: Compatibility distance uses the parameters stored on the retained genome.
SPECIES_DISTANCE_CONVENTION: str = "retained_genome"

#: Metadata written by training and evaluation. Provenance (parents, operators,
#: island and species ids) is intentionally absent so a phenotype cannot
#: overwrite the genotype's origin.
EVALUATION_METADATA_KEYS: tuple[str, ...] = (
    "initial_fitness",
    "training_epoch_metrics",
    "validation_epoch_metrics",
    "training_episode_metrics",
    "evaluation_episode_metrics",
    "n_trainable_parameters",
    "initial_training_metrics",
    "initial_validation_metrics",
    "best_training_metrics",
    "best_validation_metrics",
    "best_epoch",
    "best_episode",
    "training_seed",
    "evaluation_seed",
    "eval_policy",
    "testing_metrics",
    "timing",
)

#: Metadata key marking a serialized genome as the trained phenotype.
CHECKPOINT_ROLE_KEY: str = "checkpoint_role"
#: Value of :data:`CHECKPOINT_ROLE_KEY` on a learned checkpoint.
LEARNED_CHECKPOINT_ROLE: str = "learned"


def require_inheritance_mode(mode: str) -> str:
    """Returns ``mode`` when it is a known inheritance mode.

    Args:
        mode: The requested mode.

    Returns:
        ``mode``, unchanged.

    Raises:
        ValueError: If ``mode`` is not in :data:`INHERITANCE_MODES`.
    """

    if mode not in INHERITANCE_MODES:
        raise ValueError(
            f"inheritance_mode must be one of {', '.join(INHERITANCE_MODES)}, "
            f"but found {mode!r}"
        )
    return mode


def recorded_inheritance_mode(arguments: dict[str, Any]) -> str:
    """Returns the inheritance mode an archive's arguments imply.

    Archives written before the flag existed have no ``inheritance_mode`` key
    and are Lamarckian: that is the behavior they were run with.

    Args:
        arguments: The arguments recorded for a run.

    Returns:
        ``arguments["inheritance_mode"]`` when present, otherwise
        :data:`LAMARCKIAN`.
    """

    mode = arguments.get("inheritance_mode", LAMARCKIAN)
    if not isinstance(mode, str):
        return LAMARCKIAN
    return mode


def clone_complete_genome(genome: CircuitGenome) -> CircuitGenome:
    """Returns an independent copy of ``genome``, including classical stages.

    :meth:`CircuitGenome.copy` omits the encoder and decoder and shares nested
    metadata containers. This rebuilds through ``to_dict`` / ``from_dict`` and
    deep-copies that dict first, so gates, encoder and decoder parameters,
    buffers, hyperparameters, fitness and metadata are all distinct objects.

    Args:
        genome: The genome to clone. Its parameters are the birth parameters
            when this is called before training.

    Returns:
        A genome with the same structure and parameters and no shared mutable
        parameter storage.
    """

    return CircuitGenome.from_dict(copy.deepcopy(genome.to_dict()))


def transfer_evaluation_results(
    phenotype: CircuitGenome, genotype: CircuitGenome
) -> None:
    """Copies learned scores from ``phenotype`` onto ``genotype``.

    Fitness and the training records in :data:`EVALUATION_METADATA_KEYS` are
    copied. Parent identifiers, generating operators, island targets and
    ``species_id`` stay as they are on ``genotype``. Gate and classical
    parameters are not copied.

    Args:
        phenotype: The genome that was trained.
        genotype: The genome the population will retain.

    Returns:
        None. Sets ``genotype.fitness`` and the transferred metadata keys, and
        sets ``genotype.metadata["inheritance_mode"]`` to :data:`BALDWINIAN`.
    """

    genotype.fitness = copy.deepcopy(phenotype.fitness)
    for key in EVALUATION_METADATA_KEYS:
        if key in phenotype.metadata:
            genotype.metadata[key] = copy.deepcopy(phenotype.metadata[key])
    genotype.metadata["inheritance_mode"] = BALDWINIAN


def learned_checkpoint_dict(phenotype: CircuitGenome) -> dict[str, Any]:
    """Serializes a trained phenotype as a learned checkpoint.

    Args:
        phenotype: The genome training updated.

    Returns:
        A deep copy of ``phenotype.to_dict()`` whose metadata records
        ``inheritance_mode`` and :data:`CHECKPOINT_ROLE_KEY`. The phenotype's
        own metadata is stamped before the copy, so the returned dict shares
        no containers with ``phenotype``.
    """

    phenotype.metadata["inheritance_mode"] = BALDWINIAN
    phenotype.metadata[CHECKPOINT_ROLE_KEY] = LEARNED_CHECKPOINT_ROLE
    return copy.deepcopy(phenotype.to_dict())


def pack_worker_response(
    genome: CircuitGenome, learned_checkpoint: dict[str, Any] | None
) -> dict[str, Any]:
    """Builds the dict a worker sends back to the master.

    Lamarckian evaluation sends the genome dict alone, which is what workers
    sent before inheritance modes existed. Baldwinian evaluation sends the
    heritable genome and the learned checkpoint as separate entries.

    Args:
        genome: The genome to insert. Under Baldwinian mode its parameters are
            still the birth parameters.
        learned_checkpoint: The trained phenotype, or ``None`` for Lamarckian
            evaluation.

    Returns:
        ``genome.to_dict()`` when ``learned_checkpoint`` is ``None``, otherwise
        a dict with ``inheritance_mode``, ``genome`` and ``learned_checkpoint``.
    """

    if learned_checkpoint is None:
        return genome.to_dict()
    return {
        "inheritance_mode": BALDWINIAN,
        "genome": genome.to_dict(),
        "learned_checkpoint": learned_checkpoint,
    }


def unpack_worker_response(
    data: dict[str, Any],
) -> tuple[CircuitGenome, dict[str, Any] | None]:
    """Splits a worker response into a genome and an optional checkpoint.

    Args:
        data: The dict the worker sent. A bare genome dict is Lamarckian. A
            Baldwinian response has ``inheritance_mode``, ``genome`` and
            ``learned_checkpoint``.

    Returns:
        The genome to insert, and the learned checkpoint or ``None``.

    Raises:
        ValueError: If a Baldwinian response is missing either payload.
    """

    if data.get("inheritance_mode") != BALDWINIAN:
        return CircuitGenome.from_dict(data), None
    genome_payload = data.get("genome")
    checkpoint = data.get("learned_checkpoint")
    if not isinstance(genome_payload, dict) or not isinstance(checkpoint, dict):
        raise ValueError(
            "a baldwinian worker response must carry 'genome' and "
            "'learned_checkpoint' dicts"
        )
    return CircuitGenome.from_dict(genome_payload), checkpoint
